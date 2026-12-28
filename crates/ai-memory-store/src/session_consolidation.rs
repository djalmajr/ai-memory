//! Durable queue state for SessionEnd and open-session checkpoint LLM work.

use std::time::Duration;

use ai_memory_core::{NewObservation, ObservationId, PageId, ProjectId, SessionId, WorkspaceId};
use jiff::Timestamp;
use rusqlite::{Connection, OptionalExtension, Transaction, TransactionBehavior, params};
use uuid::Uuid;

use crate::error::{StoreError, StoreResult};

/// Maximum provider attempts for one immutable observation generation under
/// standard (non-outage) failures.
pub const SESSION_CONSOLIDATION_MAX_ATTEMPTS: u32 = 5;

/// Hard attempt cap for transport-unreachable consolidation failures (5 fast
/// attempts plus 7 slow outage retries).
pub const TRANSPORT_RECOVERY_MAX_ATTEMPTS: u32 = 12;

/// Redacted queue error string recorded when the LLM provider could not be
/// reached at the HTTP transport layer (`LlmError::Http` with no HTTP status).
pub const TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR: &str =
    "consolidation failed: class=http status=none";

const FALLBACK_TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR: &str =
    "consolidation failed: class=fallback-transport-unreachable status=none";

/// Opt-in minimum interval between two LLM summaries of the same long session.
///
/// A resumed session is summarized from its first observation again, so each
/// round replaces the one before. With an interval set, the job queued after a
/// completed round that covered at least `min_observations` waits until that
/// round's completion plus the interval. The default is off: every job is due
/// when it is requested.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResummaryPolicy {
    interval_micros: i64,
    min_observations: i64,
}

impl ResummaryPolicy {
    /// Build the policy; a zero `interval` turns it off.
    #[must_use]
    pub fn new(interval: Duration, min_observations: u64) -> Self {
        Self {
            interval_micros: i64::try_from(interval.as_micros()).unwrap_or(i64::MAX),
            min_observations: i64::try_from(min_observations).unwrap_or(i64::MAX),
        }
    }

    /// Whether the interval applies at all.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.interval_micros > 0
    }

    /// Earliest due time after a round of `generation` observations completed
    /// at `completed_at`, or `None` when that round does not delay the next.
    fn earliest_after(&self, generation: i64, completed_at: i64) -> Option<i64> {
        (self.is_enabled() && generation >= self.min_observations)
            .then(|| completed_at.saturating_add(self.interval_micros))
    }
}

/// When a job requested at `now` becomes due. The answer depends on the
/// session's last completed round, never on a job already waiting, so ending a
/// session over and over cannot move its summary further away.
///
/// A round reopened for a late reply is pending again but keeps the time it
/// completed (see [`reopen_completed`]), so it still counts here.
fn due_at(
    conn: &Connection,
    session_id: SessionId,
    policy: ResummaryPolicy,
    now: i64,
) -> StoreResult<i64> {
    if !policy.is_enabled() {
        return Ok(now);
    }
    let last = conn
        .query_row(
            "SELECT generation, completed_at FROM session_consolidation_jobs \
             WHERE session_id = ?1 AND state IN ('completed', 'pending') \
               AND completed_at IS NOT NULL \
             ORDER BY completed_at DESC, generation DESC LIMIT 1",
            params![session_id.as_bytes()],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)),
        )
        .optional()?;
    Ok(last
        .and_then(|(generation, completed_at)| policy.earliest_after(generation, completed_at))
        .map_or(now, |earliest| earliest.max(now)))
}

/// Whether the session's next LLM summary is held back by `policy`.
///
/// `queues_job` says the caller is about to queue one: it will wait when the
/// last completed round is recent enough, or when a running round that meets
/// the threshold will hold it back on completion (see [`complete`]). Without
/// it, only a job already waiting for its due time counts.
pub(crate) fn resummary_waits(
    conn: &Connection,
    session_id: SessionId,
    policy: ResummaryPolicy,
    now: i64,
    queues_job: bool,
) -> StoreResult<bool> {
    if !policy.is_enabled() {
        return Ok(false);
    }
    if !queues_job {
        // A row with an error waits for a retry, not for this policy.
        return Ok(conn.query_row(
            "SELECT EXISTS (SELECT 1 FROM session_consolidation_jobs \
             WHERE session_id = ?1 AND state = 'pending' \
               AND last_error IS NULL AND next_attempt_at > ?2)",
            params![session_id.as_bytes(), now],
            |row| row.get(0),
        )?);
    }
    let running = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM session_consolidation_jobs \
         WHERE session_id = ?1 AND state = 'running' AND generation >= ?2)",
        params![session_id.as_bytes(), policy.min_observations],
        |row| row.get::<_, bool>(0),
    )?;
    Ok(running || due_at(conn, session_id, policy, now)? > now)
}

/// What a session held just before a page was built from it outside the queue
/// ([`crate::ReaderPool::session_read_mark`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionReadMark {
    /// Observations of the whole session, as job generations count them.
    observations: i64,
    /// When the mark was taken, in microseconds.
    taken_at: i64,
}

/// Take a [`SessionReadMark`] now.
pub(crate) fn read_mark(conn: &Connection, session_id: SessionId) -> StoreResult<SessionReadMark> {
    let taken_at = Timestamp::now().as_microsecond();
    let observations = conn.query_row(
        "SELECT COUNT(*) FROM observations WHERE session_id = ?1",
        params![session_id.as_bytes()],
        |row| row.get(0),
    )?;
    Ok(SessionReadMark {
        observations,
        taken_at,
    })
}

/// Whether the page version `page_id` was compiled from the newest work that
/// `session_id` has in the page's project, going by its recorded sources
/// (`page_sources`): no prompt, tool use or other content arrived after the
/// newest of them. Arrival is `rowid` order, because `created_at` can come from
/// the client. Session boundaries and empty stops hold no work. A version
/// without a recorded source covers no work.
///
/// `false` does not prove that the round missed work: a map-reduce page records
/// only the observations it cites. Use it to decide whether a page may be
/// replaced, never to decide whether a session needs another summary.
///
/// The version's own time would not do: work captured while the page was being
/// written is older than the page and not in it.
pub(crate) fn page_covers_session(
    conn: &Connection,
    page_id: PageId,
    session_id: SessionId,
) -> StoreResult<bool> {
    let newest_source: Option<i64> = conn.query_row(
        "SELECT MAX(o.rowid) FROM page_sources ps \
         JOIN observations o ON o.id = ps.observation_id \
         WHERE ps.page_id = ?1 AND o.session_id = ?2",
        params![page_id.as_bytes(), session_id.as_bytes()],
        |row| row.get(0),
    )?;
    Ok(conn.query_row(
        "SELECT NOT EXISTS ( \
             SELECT 1 FROM pages p \
             JOIN observations o ON o.workspace_id = p.workspace_id \
                                AND o.project_id = p.project_id \
             WHERE p.id = ?1 AND o.session_id = ?2 AND (?3 IS NULL OR o.rowid > ?3) \
               AND o.kind NOT IN ('session-start', 'session-end') \
               AND NOT (o.kind = 'stop' AND trim(o.body) = ''))",
        params![page_id.as_bytes(), session_id.as_bytes(), newest_source],
        |row| row.get(0),
    )?)
}

/// One atomically claimed session-consolidation job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SessionConsolidationJob {
    session_id: SessionId,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    generation: u64,
    attempts: u32,
    pub(crate) claim_id: Uuid,
    attempt_spent: bool,
    /// Request covered by the worker's observation read, not its earlier claim.
    pub(crate) snapshot_request: Option<i64>,
}

impl SessionConsolidationJob {
    /// Session whose observations must be consolidated.
    #[must_use]
    pub const fn session_id(&self) -> SessionId {
        self.session_id
    }

    /// Owning workspace.
    #[must_use]
    pub const fn workspace_id(&self) -> WorkspaceId {
        self.workspace_id
    }

    /// Owning project.
    #[must_use]
    pub const fn project_id(&self) -> ProjectId {
        self.project_id
    }

    /// Observation count covered by this immutable job.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// One-based provider attempt number.
    #[must_use]
    pub const fn attempts(&self) -> u32 {
        self.attempts
    }

    /// Whether claiming this job charged a new attempt instead of recovering
    /// an attempt already spent by an expired lease.
    #[must_use]
    pub const fn attempt_spent(&self) -> bool {
        self.attempt_spent
    }

    /// Whether [`fail`] with these arguments ends the job as `failed` instead
    /// of scheduling a retry. The worker asks before settling, because the
    /// session page has to hold the work before the row stops protecting the
    /// raw observations from pruning.
    #[must_use]
    pub fn failure_is_final(&self, error: &str, retry_at: Option<i64>) -> bool {
        let max_attempts = if matches!(
            truncate_error(error).as_str(),
            TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR
                | FALLBACK_TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR
        ) {
            TRANSPORT_RECOVERY_MAX_ATTEMPTS
        } else {
            SESSION_CONSOLIDATION_MAX_ATTEMPTS
        };
        self.attempts >= max_attempts || retry_at.is_none()
    }

    /// Whether [`defer`] ends the job as `failed`: the claim has no attempt to
    /// return and the row is already at the hard cap.
    #[must_use]
    pub const fn deferral_is_final(&self) -> bool {
        !self.attempt_spent && self.attempts >= TRANSPORT_RECOVERY_MAX_ATTEMPTS
    }
}

/// Whether the session must already have ended, or may be in any state.
enum EnqueueEligibility {
    EndedSession,
    AnySession,
}

/// Enqueue the current observation generation for an ended session.
///
/// Returns `true` only when a new generation was inserted. A duplicate end,
/// missing session, mismatched scope, open session, or observation-less session
/// returns `false` without creating work.
pub fn enqueue(
    conn: &mut Connection,
    policy: ResummaryPolicy,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    session_id: SessionId,
) -> StoreResult<bool> {
    enqueue_eligible(
        conn,
        policy,
        workspace_id,
        project_id,
        session_id,
        EnqueueEligibility::EndedSession,
    )
}

/// Enqueue the current observation generation for a session checkpoint
/// (PreCompact / PostCompaction).
///
/// Returns `true` only when a new generation was inserted. A duplicate of the
/// same generation, a missing or mismatched scope, or an observation-less
/// session returns `false` without creating work. The session may already have
/// ended: a resumed session keeps its `ended_at` while it captures again, and a
/// checkpoint there has just replaced the page with the rule-based one, so the
/// rewrite must still be queued. Generations order it against SessionEnd's
/// job: the later one covers more observations and supersedes a pending
/// older one.
pub fn enqueue_checkpoint(
    conn: &mut Connection,
    policy: ResummaryPolicy,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    session_id: SessionId,
) -> StoreResult<bool> {
    enqueue_eligible(
        conn,
        policy,
        workspace_id,
        project_id,
        session_id,
        EnqueueEligibility::AnySession,
    )
}

fn enqueue_eligible(
    conn: &mut Connection,
    policy: ResummaryPolicy,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    session_id: SessionId,
    eligibility: EnqueueEligibility,
) -> StoreResult<bool> {
    let tx = conn.transaction()?;
    let inserted = enqueue_eligible_in_tx(
        &tx,
        policy,
        workspace_id,
        project_id,
        session_id,
        eligibility,
    )?;
    tx.commit()?;
    Ok(inserted)
}

/// [`enqueue`] inside a caller-owned transaction: the job insert commits or
/// rolls back WITH the caller's effect, so a failed enqueue can never leave
/// an ended session behind without its consolidation job.
///
/// Returns `true` only when a new generation was inserted. A duplicate
/// generation, missing session, mismatched scope, open session, or
/// observation-less session returns `false` without creating work.
///
/// The job is due at once: this form never applies a [`ResummaryPolicy`]. The
/// writer uses [`enqueue_in_tx_with_policy`].
///
/// # Errors
/// Propagates SQL errors; the caller rolls back its own transaction.
pub fn enqueue_in_tx(
    tx: &Transaction<'_>,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    session_id: SessionId,
) -> StoreResult<bool> {
    enqueue_in_tx_with_policy(
        tx,
        ResummaryPolicy::default(),
        workspace_id,
        project_id,
        session_id,
    )
}

/// [`enqueue_in_tx`] with the server's minimum interval between summaries.
///
/// # Errors
/// As [`enqueue_in_tx`].
pub(crate) fn enqueue_in_tx_with_policy(
    tx: &Transaction<'_>,
    policy: ResummaryPolicy,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    session_id: SessionId,
) -> StoreResult<bool> {
    enqueue_eligible_in_tx(
        tx,
        policy,
        workspace_id,
        project_id,
        session_id,
        EnqueueEligibility::EndedSession,
    )
}

fn enqueue_eligible_in_tx(
    tx: &Transaction<'_>,
    policy: ResummaryPolicy,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    session_id: SessionId,
    eligibility: EnqueueEligibility,
) -> StoreResult<bool> {
    let now = Timestamp::now().as_microsecond();
    let next_attempt_at = due_at(tx, session_id, policy, now)?;
    let (inserted, supersede_bound_sql) = match eligibility {
        EnqueueEligibility::EndedSession => {
            // Use the persisted end watermark (`ended_observation_count`) as
            // the job generation rather than live `COUNT(o.id)` (#2504). An
            // empty resume appends `SessionStart` without re-ending the
            // session; using live count would cause `AlreadyEnded` crash
            // recovery to enqueue a duplicate consolidation job and supersede
            // a still-pending job for the real end.
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO session_consolidation_jobs \
                 (session_id, workspace_id, project_id, generation, state, requested_at, \
                  next_attempt_at, started_at, completed_at, attempts, claim_id, last_error) \
                 SELECT s.id, s.workspace_id, s.project_id, s.ended_observation_count, \
                        'pending', ?4, ?5, NULL, NULL, 0, NULL, NULL \
                 FROM sessions s \
                 WHERE s.id = ?1 AND s.workspace_id = ?2 AND s.project_id = ?3 \
                   AND s.ended_at IS NOT NULL \
                   AND s.ended_observation_count > 0",
                params![
                    session_id.as_bytes(),
                    workspace_id.as_bytes(),
                    project_id.as_bytes(),
                    now,
                    next_attempt_at,
                ],
            )?;
            (
                inserted,
                "(SELECT ended_observation_count FROM sessions WHERE id = ?2)",
            )
        }
        EnqueueEligibility::AnySession => {
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO session_consolidation_jobs \
                 (session_id, workspace_id, project_id, generation, state, requested_at, \
                  next_attempt_at, started_at, completed_at, attempts, claim_id, last_error) \
                 SELECT s.id, s.workspace_id, s.project_id, COUNT(o.id), 'pending', ?4, \
                        ?5, NULL, NULL, 0, NULL, NULL \
                 FROM sessions s \
                 JOIN observations o ON o.session_id = s.id \
                 WHERE s.id = ?1 AND s.workspace_id = ?2 AND s.project_id = ?3 \
                 GROUP BY s.id, s.workspace_id, s.project_id \
                 HAVING COUNT(o.id) > 0",
                params![
                    session_id.as_bytes(),
                    workspace_id.as_bytes(),
                    project_id.as_bytes(),
                    now,
                    next_attempt_at,
                ],
            )?;
            (
                inserted,
                "(SELECT COUNT(*) FROM observations WHERE session_id = ?2)",
            )
        }
    };
    // A newer pending generation subsumes an older one because consolidation
    // reads the session's current observations. Running work keeps its lease:
    // it may already have read the older snapshot, so the new generation must
    // still run afterward. A round reopened for a late reply did complete: it
    // goes back to that, with its time, for the next end to count from.
    let supersede_sql = format!(
        "UPDATE session_consolidation_jobs \
         SET state = iif(completed_at IS NULL, 'superseded', 'completed'), \
             completed_at = coalesce(completed_at, ?1), claim_id = NULL, \
             last_error = iif(completed_at IS NULL, \
                 'superseded by a newer observation generation', NULL) \
         WHERE session_id = ?2 AND state = 'pending' \
           AND generation < {supersede_bound_sql}"
    );
    tx.execute(&supersede_sql, params![now, session_id.as_bytes()])?;
    Ok(inserted == 1)
}

/// A late answer changes the input to an existing end job, not the end
/// itself. Pending work (including backoff) will read it anyway. A running
/// lease must settle on its own, and a failure stays terminal.
pub(crate) fn refresh_late_reply(
    tx: &Transaction<'_>,
    obs: &NewObservation,
    id: ObservationId,
    ended_count: u64,
    policy: ResummaryPolicy,
    now: i64,
) -> StoreResult<()> {
    if crate::reader::session_has_substantive_work_after_watermark(tx, obs.session_id, ended_count)?
    {
        return Ok(());
    }
    // A retry can carry a fresh ingest key. Compare only stored, sanitized
    // replies from this turn, in insertion order even for backdated events.
    // Advance strictly even when two deliveries share a clock tick.
    let changed = tx.execute(
        &format!(
            "UPDATE session_consolidation_jobs AS job \
             SET requested_at = MAX(?4, requested_at + 1) \
             WHERE session_id = ?1 AND workspace_id = ?2 AND project_id = ?3 \
               AND generation = ?5 AND state IN ('running', 'completed') \
               AND NOT EXISTS (SELECT 1 FROM session_consolidation_jobs newer \
                   WHERE newer.session_id = ?1 AND newer.generation > job.generation) \
               AND NOT EXISTS (SELECT 1 FROM observations INDEXED BY idx_observations_session \
                   WHERE session_id = ?1 AND workspace_id = ?2 AND project_id = ?3 \
                     AND kind = 'stop' AND id <> ?6 AND body = ?7 \
                     AND rowid > COALESCE((SELECT MAX(rowid) FROM observations \
                         WHERE session_id = ?1 AND {}), 0))",
            crate::reader::SUBSTANTIVE_OBSERVATION_KIND_SQL
        ),
        params![
            obs.session_id.as_bytes(),
            obs.workspace_id.as_bytes(),
            obs.project_id.as_bytes(),
            now,
            ended_count,
            id.as_bytes(),
            obs.body
        ],
    )?;
    if changed == 1 {
        let due = due_at(tx, obs.session_id, policy, now)?;
        reopen_completed(tx, obs.session_id, ended_count, due)?;
    }
    Ok(())
}

/// Queue a completed round again, due at `due`: the caller applies the minimum
/// interval between summaries, which a late reply does not bypass.
///
/// Only a successful pass can hand a missed request a fresh retry budget.
/// A newer end or checkpoint owns its own queue entry and covers the reply.
///
/// `completed_at` stays: it is when the session was last summarized, which
/// [`due_at`] counts from. Claiming the row clears it.
fn reopen_completed(
    tx: &Transaction<'_>,
    session_id: SessionId,
    generation: u64,
    due: i64,
) -> StoreResult<()> {
    tx.execute(
        &format!(
            "UPDATE session_consolidation_jobs AS job \
             SET state = 'pending', next_attempt_at = ?3, started_at = NULL, \
                 attempts = 0, last_error = NULL \
             WHERE session_id = ?1 AND generation = ?2 AND state = 'completed' \
               AND EXISTS (SELECT 1 FROM sessions \
                   WHERE id = ?1 AND ended_at IS NOT NULL AND ended_observation_count = ?2 \
                     AND workspace_id = job.workspace_id AND project_id = job.project_id) \
               AND NOT EXISTS (SELECT 1 FROM session_consolidation_jobs newer \
                   WHERE newer.session_id = ?1 AND newer.generation > ?2) \
               AND (job.workspace_id, job.project_id) = ({}) \
               AND NOT EXISTS (SELECT 1 FROM pages \
                   WHERE workspace_id = job.workspace_id AND project_id = job.project_id \
                     AND path = ?4 AND is_latest = 1 \
                     AND json_extract(frontmatter_json, '$.consolidated_by') = 'agent')",
            crate::reader::SESSION_SCOPE_FROM_OBSERVATIONS_SQL,
        ),
        params![
            session_id.as_bytes(),
            generation,
            due,
            format!("sessions/{session_id}.md")
        ],
    )?;
    Ok(())
}

/// Claim the next due job in fair per-`(workspace_id, project_id)` round-robin
/// order, including a running job whose lease expired. A job is due from the
/// moment it is requested, or later when a [`ResummaryPolicy`] holds it back or
/// a failure set its retry time; before that it is never returned.
pub fn claim_next(
    conn: &mut Connection,
    now: i64,
    stale_before: i64,
) -> StoreResult<Option<SessionConsolidationJob>> {
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    // Failure at the cap is terminal and records an error. A pending job at
    // the cap without an error is a released final attempt and can resume.
    // Ordering alternates across projects by each project's latest `started_at`
    // (0 when never started), breaking same-microsecond ties by per-project
    // started count. Inside a project the job due the longest goes first: a new
    // job is due when it is requested, so that is FIFO, and a failed one waits
    // from its retry time, behind the jobs not tried yet.
    // Materialize the ordering keys for each eligible project so the writer
    // scans that project's history once even when it has many due jobs.
    let row = tx
        .query_row(
            "WITH due_jobs AS MATERIALIZED ( \
                 SELECT session_id, workspace_id, project_id, generation, attempts, state, requested_at, next_attempt_at \
                 FROM session_consolidation_jobs \
                 WHERE (state = 'pending' AND next_attempt_at <= ?2 \
                        AND (attempts < ?1 OR (attempts = ?1 AND last_error IS NULL))) \
                    OR (state = 'running' AND attempts <= ?1 AND started_at <= ?3) \
             ), project_history AS MATERIALIZED ( \
                 SELECT job.workspace_id, job.project_id, \
                        COALESCE(( \
                            SELECT MAX(prior.started_at) \
                            FROM session_consolidation_jobs AS prior \
                            WHERE prior.workspace_id = job.workspace_id \
                              AND prior.project_id = job.project_id \
                              AND prior.started_at IS NOT NULL \
                        ), 0) AS last_started, \
                        ( \
                            SELECT COUNT(*) \
                            FROM session_consolidation_jobs AS prior \
                            WHERE prior.workspace_id = job.workspace_id \
                              AND prior.project_id = job.project_id \
                              AND prior.started_at IS NOT NULL \
                        ) AS started_count \
                 FROM due_jobs AS job \
                 GROUP BY job.workspace_id, job.project_id \
             ) \
             SELECT job.session_id, job.workspace_id, job.project_id, job.generation, job.attempts, job.state \
             FROM due_jobs AS job \
             JOIN project_history AS history USING (workspace_id, project_id) \
             ORDER BY history.last_started ASC, history.started_count ASC, job.next_attempt_at ASC, \
                      job.requested_at ASC, job.generation ASC \
             LIMIT 1",
            params![
                i64::from(TRANSPORT_RECOVERY_MAX_ATTEMPTS),
                now,
                stale_before
            ],
            |row| {
                Ok((
                    row.get::<_, Vec<u8>>(0)?,
                    row.get::<_, Vec<u8>>(1)?,
                    row.get::<_, Vec<u8>>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, i64>(4)?,
                    row.get::<_, String>(5)?,
                ))
            },
        )
        .optional()?;
    let Some((session, workspace, project, generation, attempts, state)) = row else {
        tx.commit()?;
        return Ok(None);
    };

    let session_id = parse_session_id(&session)?;
    let workspace_id = parse_workspace_id(&workspace)?;
    let project_id = parse_project_id(&project)?;
    let generation = u64::try_from(generation).map_err(|_| {
        StoreError::MalformedRecord("negative session consolidation generation".into())
    })?;
    let attempts = u32::try_from(attempts).map_err(|_| {
        StoreError::MalformedRecord("invalid session consolidation attempt count".into())
    })?;
    let attempt_spent = match state.as_str() {
        "pending" => attempts < TRANSPORT_RECOVERY_MAX_ATTEMPTS,
        "running" => false,
        other => {
            return Err(StoreError::MalformedRecord(format!(
                "invalid claimable session consolidation state: {other}"
            )));
        }
    };
    let claimed_attempts = attempts.saturating_add(u32::from(attempt_spent));
    let claim_id = Uuid::new_v4();
    let changed = tx.execute(
        "UPDATE session_consolidation_jobs \
         SET state = 'running', started_at = ?1, completed_at = NULL, \
             attempts = ?7, \
             claim_id = ?2, last_error = NULL \
         WHERE session_id = ?3 AND generation = ?4 \
           AND attempts = ?5 \
           AND ((state = 'pending' AND next_attempt_at <= ?1) \
             OR (state = 'running' AND started_at <= ?6))",
        params![
            now,
            claim_id.as_bytes(),
            session_id.as_bytes(),
            i64::try_from(generation).unwrap_or(i64::MAX),
            i64::from(attempts),
            stale_before,
            i64::from(claimed_attempts),
        ],
    )?;
    if changed != 1 {
        return Err(StoreError::InvalidState(
            "session consolidation job changed while being claimed".into(),
        ));
    }
    tx.commit()?;
    Ok(Some(SessionConsolidationJob {
        session_id,
        workspace_id,
        project_id,
        generation,
        attempts: claimed_attempts,
        claim_id,
        attempt_spent,
        snapshot_request: None,
    }))
}

/// Mark a claimed job complete. A stale claim cannot complete a newer lease.
///
/// A newer generation queued while this round ran could not see its completion
/// time, so the interval of `policy` is applied to it here, in the same
/// transaction (`delay_newer_jobs`).
pub fn complete(
    conn: &mut Connection,
    policy: ResummaryPolicy,
    job: &SessionConsolidationJob,
) -> StoreResult<()> {
    let now = Timestamp::now().as_microsecond();
    let tx = conn.transaction()?;
    let requested = tx
        .query_row(
            "UPDATE session_consolidation_jobs \
             SET state = 'completed', completed_at = ?1, claim_id = NULL, last_error = NULL \
             WHERE session_id = ?2 AND generation = ?3 \
               AND state = 'running' AND claim_id = ?4 RETURNING requested_at",
            params![
                now,
                job.session_id.as_bytes(),
                generation_i64(job),
                job.claim_id.as_bytes(),
            ],
            |row| row.get::<_, i64>(0),
        )
        .optional()?
        .ok_or_else(stale_claim)?;
    // A new turn can also start between the late reply and this commit.
    // Let its checkpoint or end cover both rather than running mid-turn.
    if job.snapshot_request.is_some_and(|seen| requested > seen)
        && !crate::reader::session_has_substantive_work_after_watermark(
            &tx,
            job.session_id,
            job.generation,
        )?
    {
        let due = policy
            .earliest_after(generation_i64(job), now)
            .unwrap_or(now);
        reopen_completed(&tx, job.session_id, job.generation, due)?;
    }
    delay_newer_jobs(&tx, policy, job.session_id, generation_i64(job), now)?;
    tx.commit()?;
    Ok(())
}

/// Apply the interval of `policy`, counted from a round of `generation`
/// observations completed at `now`, to the newer jobs already queued. A row
/// that spent an attempt or recorded an error keeps its retry time.
fn delay_newer_jobs(
    tx: &Transaction<'_>,
    policy: ResummaryPolicy,
    session_id: SessionId,
    generation: i64,
    now: i64,
) -> StoreResult<()> {
    if let Some(earliest) = policy.earliest_after(generation, now) {
        tx.execute(
            "UPDATE session_consolidation_jobs SET next_attempt_at = ?1 \
             WHERE session_id = ?2 AND generation > ?3 AND state = 'pending' \
               AND attempts = 0 AND last_error IS NULL",
            params![earliest, session_id.as_bytes(), generation],
        )?;
    }
    Ok(())
}

/// Record a provider failure and either schedule another attempt or terminate.
/// Returns `true` when the job ended as `failed`.
pub fn fail(
    conn: &mut Connection,
    job: &SessionConsolidationJob,
    error: &str,
    retry_at: Option<i64>,
) -> StoreResult<bool> {
    let now = Timestamp::now().as_microsecond();
    let error = truncate_error(error);
    if job.failure_is_final(&error, retry_at) {
        end_failed(conn, job, &error)?;
        Ok(true)
    } else {
        let retry_at = retry_at.unwrap_or(now);
        let changed = conn.execute(
            "UPDATE session_consolidation_jobs \
             SET state = 'pending', next_attempt_at = ?1, started_at = NULL, \
                 claim_id = NULL, last_error = ?2 \
             WHERE session_id = ?3 AND generation = ?4 \
               AND state = 'running' AND claim_id = ?5",
            params![
                retry_at,
                error,
                job.session_id.as_bytes(),
                generation_i64(job),
                job.claim_id.as_bytes(),
            ],
        )?;
        require_claim_update(changed)?;
        Ok(false)
    }
}

/// End a claimed job as `failed`. The claim id guard makes a stale claim a
/// no-op.
fn end_failed(
    conn: &mut Connection,
    job: &SessionConsolidationJob,
    error: &str,
) -> StoreResult<()> {
    let now = Timestamp::now().as_microsecond();
    let changed = conn.execute(
        "UPDATE session_consolidation_jobs \
         SET state = 'failed', completed_at = ?1, claim_id = NULL, last_error = ?2 \
         WHERE session_id = ?3 AND generation = ?4 \
           AND state = 'running' AND claim_id = ?5",
        params![
            now,
            error,
            job.session_id.as_bytes(),
            generation_i64(job),
            job.claim_id.as_bytes(),
        ],
    )?;
    require_claim_update(changed)
}

/// Release an in-flight claim during graceful shutdown without spending an
/// attempt. The job keeps its due time, which had already passed when it was
/// claimed, so the next server process can claim it at once and ahead of newer
/// jobs.
pub fn release(conn: &mut Connection, job: &SessionConsolidationJob) -> StoreResult<()> {
    let changed = conn.execute(
        "UPDATE session_consolidation_jobs \
         SET state = 'pending', started_at = NULL, \
             attempts = CASE WHEN ?1 = 1 AND attempts > 0 THEN attempts - 1 ELSE attempts END, \
             claim_id = NULL \
         WHERE session_id = ?2 AND generation = ?3 \
           AND state = 'running' AND claim_id = ?4",
        params![
            i64::from(job.attempt_spent),
            job.session_id.as_bytes(),
            generation_i64(job),
            job.claim_id.as_bytes(),
        ],
    )?;
    require_claim_update(changed)
}

/// Defer a claimed job after a later outage in the same provider-outage
/// streak. Like [`release`], this returns a claim-spent attempt to the row;
/// unlike [`release`], it also records the redacted error and the deferred
/// due time. The claim id guard makes a stale claim a no-op.
///
/// A claim with no attempt to return (a recovered lease, or a released final
/// attempt) that is already at [`TRANSPORT_RECOVERY_MAX_ATTEMPTS`] ends as
/// `failed` instead: a pending row at that cap with an error can never be
/// claimed again. Returns `true` when the job ended that way.
pub fn defer(
    conn: &mut Connection,
    job: &SessionConsolidationJob,
    error: &str,
    retry_at: i64,
) -> StoreResult<bool> {
    let error = truncate_error(error);
    if job.deferral_is_final() {
        end_failed(conn, job, &error)?;
        return Ok(true);
    }
    let changed = conn.execute(
        "UPDATE session_consolidation_jobs \
         SET state = 'pending', next_attempt_at = ?1, started_at = NULL, \
             attempts = CASE WHEN ?2 = 1 AND attempts > 0 THEN attempts - 1 ELSE attempts END, \
             claim_id = NULL, last_error = ?3 \
         WHERE session_id = ?4 AND generation = ?5 \
           AND state = 'running' AND claim_id = ?6",
        params![
            retry_at,
            i64::from(job.attempt_spent),
            error,
            job.session_id.as_bytes(),
            generation_i64(job),
            job.claim_id.as_bytes(),
        ],
    )?;
    require_claim_update(changed)?;
    Ok(false)
}

/// Reconcile the durable job row after a manual `memory_consolidate` produced
/// the page out-of-band from the automatic SessionEnd worker.
///
/// A manual consolidate writes the page directly through the consolidator and
/// never touches this queue, so the session's job row can sit in a terminal
/// `failed` (or `pending`/`superseded`) state for a session that is, in fact,
/// consolidated — a two-sources-of-truth inconsistency the operator sees. This
/// flips those rows to `completed`.
///
/// `written` are the page versions that round stored. Nothing is settled
/// unless one of them is the session page, `sessions/<id>.md`: a round may skip
/// that page (pinned, or left out by the model) and still write others, which
/// do not stand in for the session's observations.
///
/// `mark` was taken before the page was built. Only jobs requested by then, for
/// generations up to its count, are settled. A later one holds work the page
/// does not and stays in the queue, even when pruning during the round gave it
/// a lower number; when it is still waiting for its first attempt, `policy`
/// counts its interval from this round, as [`complete`] does for the worker's
/// own. A `failed` row above the count is settled only when it is also above
/// the session's current count: pruning removed part of what it counted, so no
/// later run can reach it.
///
/// It deliberately never touches a `running` row: that state is an active
/// worker lease, and stomping it would violate the single-writer/collaboration
/// invariants (a live automatic attempt must finish and settle its own row
/// through the claim-guarded `complete`/`fail`). `completed` rows are already
/// consistent and left untouched. A settled `failed` row keeps its error, the
/// only trace that it had failed: the notices tell from it that a failure was
/// solved, not that another one began. Unlike `complete`/`fail`, this is not
/// claim-guarded: it is a session-scoped reconcile, not a lease transition.
///
/// Returns the number of job rows updated (0 when there was no job, or the only
/// row was already `completed` or `running`).
pub fn reconcile_session_consolidation_completed(
    conn: &mut Connection,
    policy: ResummaryPolicy,
    session_id: SessionId,
    mark: SessionReadMark,
    written: &[PageId],
) -> StoreResult<usize> {
    let now = Timestamp::now().as_microsecond();
    let tx = conn.transaction()?;
    let path = format!("sessions/{session_id}.md");
    let mut wrote_session_page = false;
    for page_id in written {
        wrote_session_page |= tx.query_row(
            "SELECT EXISTS (SELECT 1 FROM pages WHERE id = ?1 AND path = ?2)",
            params![page_id.as_bytes(), path],
            |row| row.get::<_, bool>(0),
        )?;
    }
    if !wrote_session_page {
        return Ok(0);
    }
    let changed = tx.execute(
        "UPDATE session_consolidation_jobs \
         SET state = 'completed', completed_at = ?1, claim_id = NULL, \
             last_error = iif(state = 'failed', last_error, NULL) \
         WHERE session_id = ?2 AND requested_at <= ?4 \
           AND ((state IN ('failed', 'pending', 'superseded') AND generation <= ?3) \
             OR (state = 'failed' AND generation > ( \
                   SELECT COUNT(*) FROM observations WHERE session_id = ?2)))",
        params![now, session_id.as_bytes(), mark.observations, mark.taken_at],
    )?;
    delay_newer_jobs(&tx, policy, session_id, mark.observations, now)?;
    tx.commit()?;
    Ok(changed)
}

/// Passively requeue a bounded batch of transport-unreachable consolidation
/// jobs once a real provider call succeeds.
///
/// Resets `state = 'pending'` and `next_attempt_at = now` for up to `limit`
/// jobs whose `last_error` records a direct provider or fallback chain
/// transport outage,
/// whose `attempts < TRANSPORT_RECOVERY_MAX_ATTEMPTS`, and that are either
/// `failed` (e.g. from an earlier attempt cap) or `pending` in slow outage
/// backoff (`next_attempt_at > now`). Jobs superseded by a newer generation,
/// jobs at the hard attempt cap, non-transport failures, and live `running`
/// leases are never touched.
pub fn requeue_transport_failed(
    conn: &mut Connection,
    now: i64,
    limit: usize,
) -> StoreResult<usize> {
    if limit == 0 {
        return Ok(0);
    }
    let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
    let candidates: Vec<(Vec<u8>, i64)> = {
        let mut stmt = tx.prepare(
            "SELECT job.session_id, job.generation \
             FROM session_consolidation_jobs job \
             WHERE job.last_error IN (?1, ?2) \
               AND job.attempts < ?3 \
               AND (job.state = 'failed' OR (job.state = 'pending' AND job.next_attempt_at > ?4)) \
               AND NOT EXISTS ( \
                   SELECT 1 FROM session_consolidation_jobs newer \
                   WHERE newer.session_id = job.session_id \
                     AND newer.generation > job.generation \
               ) \
             ORDER BY job.requested_at ASC, job.generation ASC \
             LIMIT ?5",
        )?;
        stmt.query_map(
            params![
                TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR,
                FALLBACK_TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR,
                i64::from(TRANSPORT_RECOVERY_MAX_ATTEMPTS),
                now,
                i64::try_from(limit).unwrap_or(i64::MAX),
            ],
            |row| Ok((row.get::<_, Vec<u8>>(0)?, row.get::<_, i64>(1)?)),
        )?
        .collect::<Result<Vec<_>, _>>()?
    };

    let mut requeued = 0usize;
    for (session_id, generation) in candidates {
        let changed = tx.execute(
            "UPDATE session_consolidation_jobs \
             SET state = 'pending', \
                 next_attempt_at = ?1, \
                 started_at = NULL, \
                 completed_at = NULL, \
                 claim_id = NULL \
             WHERE session_id = ?2 AND generation = ?3 \
               AND last_error IN (?4, ?5) \
               AND attempts < ?6 \
               AND (state = 'failed' OR (state = 'pending' AND next_attempt_at > ?1))",
            params![
                now,
                session_id,
                generation,
                TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR,
                FALLBACK_TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR,
                i64::from(TRANSPORT_RECOVERY_MAX_ATTEMPTS),
            ],
        )?;
        requeued = requeued.saturating_add(changed);
    }
    tx.commit()?;
    Ok(requeued)
}

fn stale_claim() -> StoreError {
    StoreError::InvalidState("session consolidation claim is no longer active".into())
}

fn require_claim_update(changed: usize) -> StoreResult<()> {
    if changed == 1 {
        Ok(())
    } else {
        Err(stale_claim())
    }
}

fn generation_i64(job: &SessionConsolidationJob) -> i64 {
    i64::try_from(job.generation).unwrap_or(i64::MAX)
}

fn truncate_error(error: &str) -> String {
    error.chars().take(1_024).collect()
}

fn parse_session_id(bytes: &[u8]) -> StoreResult<SessionId> {
    SessionId::from_slice(bytes).map_err(|error| StoreError::MalformedRecord(error.to_string()))
}

fn parse_workspace_id(bytes: &[u8]) -> StoreResult<WorkspaceId> {
    WorkspaceId::from_slice(bytes).map_err(|error| StoreError::MalformedRecord(error.to_string()))
}

fn parse_project_id(bytes: &[u8]) -> StoreResult<ProjectId> {
    ProjectId::from_slice(bytes).map_err(|error| StoreError::MalformedRecord(error.to_string()))
}

#[cfg(test)]
mod tests {
    use ai_memory_core::{
        AgentKind, NewObservation, NewPage, NewSession, ObservationId, ObservationKind,
        PageEvidence, PageEvidenceKind, PagePath, Sanitized, Sanitizer, SourceObservations, Tier,
    };

    use super::*;
    use crate::Store;

    async fn open_session() -> (tempfile::TempDir, Store, WorkspaceId, ProjectId, SessionId) {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = Store::open(tmp.path()).unwrap();
        let workspace_id = store
            .writer
            .get_or_create_workspace("default")
            .await
            .unwrap();
        let project_id = store
            .writer
            .get_or_create_project(workspace_id, "project", None)
            .await
            .unwrap();
        let session_id = SessionId::new();
        store
            .writer
            .begin_session(NewSession {
                occurred_at: None,
                id: session_id,
                workspace_id,
                project_id,
                agent_kind: AgentKind::Codex,
                cwd: None,
                actor_user: None,
                origin: None,
                lineage: None,
            })
            .await
            .unwrap();
        insert_observation(&store, workspace_id, project_id, session_id).await;
        (tmp, store, workspace_id, project_id, session_id)
    }

    async fn ended_session() -> (tempfile::TempDir, Store, WorkspaceId, ProjectId, SessionId) {
        let (tmp, store, workspace_id, project_id, session_id) = open_session().await;
        store.writer.end_session(session_id, None).await.unwrap();
        (tmp, store, workspace_id, project_id, session_id)
    }

    async fn insert_observation(
        store: &Store,
        workspace_id: WorkspaceId,
        project_id: ProjectId,
        session_id: SessionId,
    ) {
        store
            .writer
            .insert_observation(Sanitized::new(
                NewObservation {
                    occurred_at: None,
                    session_id,
                    workspace_id,
                    project_id,
                    kind: ObservationKind::UserPrompt,
                    extension: None,
                    source_event: None,
                    title: "prompt".into(),
                    body: "continue".into(),
                    importance: 8,
                    file_path: None,
                    trust_class: None,
                },
                &Sanitizer::default(),
            ))
            .await
            .unwrap();
    }

    /// One queue row as the operator would read it.
    #[derive(Debug, PartialEq, Eq)]
    struct Row {
        generation: i64,
        state: String,
        requested_at: i64,
        next_attempt_at: i64,
        completed_at: Option<i64>,
    }

    fn raw(tmp: &tempfile::TempDir) -> Connection {
        let db = Connection::open(tmp.path().join("db").join("memory.sqlite")).unwrap();
        db.busy_timeout(Duration::from_secs(5)).unwrap();
        db
    }

    fn rows(tmp: &tempfile::TempDir) -> Vec<Row> {
        raw(tmp)
            .prepare(
                "SELECT generation, state, requested_at, next_attempt_at, completed_at \
                 FROM session_consolidation_jobs ORDER BY generation",
            )
            .unwrap()
            .query_map([], |row| {
                Ok(Row {
                    generation: row.get(0)?,
                    state: row.get(1)?,
                    requested_at: row.get(2)?,
                    next_attempt_at: row.get(3)?,
                    completed_at: row.get(4)?,
                })
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    const HOUR: Duration = Duration::from_secs(3600);
    const HOUR_MICROS: i64 = 3_600_000_000;

    /// A long session whose first round completed: two observations, one
    /// completed job, `policy` set on the writer.
    async fn summarized_session(
        policy: ResummaryPolicy,
    ) -> (tempfile::TempDir, Store, WorkspaceId, ProjectId, SessionId) {
        let (tmp, mut store, ws, proj, session) = open_session().await;
        store.writer.set_resummary_policy(policy);
        insert_observation(&store, ws, proj, session).await;
        store.writer.end_session(session, None).await.unwrap();
        assert!(
            store
                .writer
                .enqueue_session_consolidation(ws, proj, session)
                .await
                .unwrap()
        );
        assert_eq!(
            rows(&tmp)[0].next_attempt_at,
            rows(&tmp)[0].requested_at,
            "a session with no completed round is due at once"
        );
        let now = Timestamp::now().as_microsecond();
        let job = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        store
            .writer
            .complete_session_consolidation(job)
            .await
            .unwrap();
        (tmp, store, ws, proj, session)
    }

    /// The duplicate-reply probe runs on hook ingest. Left to the planner it
    /// walks the project index from the session's last prompt or tool call,
    /// which is every newer row of the project when the reply comes late.
    #[tokio::test]
    async fn late_reply_probe_names_the_session_index() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        let mut conn = Connection::open(store.db_path()).unwrap();
        conn.execute_batch("DROP INDEX idx_observations_session;")
            .unwrap();
        let tx = conn.transaction().unwrap();
        let reply = NewObservation {
            occurred_at: None,
            session_id,
            workspace_id,
            project_id,
            kind: ObservationKind::Stop,
            extension: None,
            source_event: None,
            title: "stop".into(),
            body: "late answer".into(),
            importance: 5,
            file_path: None,
            trust_class: None,
        };
        let error = refresh_late_reply(
            &tx,
            &reply,
            ObservationId::new(),
            1,
            ResummaryPolicy::default(),
            0,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("no such index: idx_observations_session"),
            "{error}"
        );
    }

    /// Resume, capture one more observation, end and queue again.
    async fn resume_and_end(store: &Store, ws: WorkspaceId, proj: ProjectId, session: SessionId) {
        insert_observation(store, ws, proj, session).await;
        store.writer.end_session(session, None).await.unwrap();
        assert!(
            store
                .writer
                .enqueue_session_consolidation(ws, proj, session)
                .await
                .unwrap()
        );
    }

    /// The interval applies from the threshold on, and only when it is on. The
    /// completed round covered two observations.
    #[tokio::test]
    async fn resummary_interval_applies_only_when_on_and_from_the_threshold() {
        for (name, policy, delayed) in [
            ("off", ResummaryPolicy::default(), false),
            (
                "zero interval keeps the threshold inert",
                ResummaryPolicy::new(Duration::ZERO, 1),
                false,
            ),
            ("below the threshold", ResummaryPolicy::new(HOUR, 3), false),
            ("at the threshold", ResummaryPolicy::new(HOUR, 2), true),
            ("above the threshold", ResummaryPolicy::new(HOUR, 1), true),
        ] {
            let (tmp, store, ws, proj, session) = summarized_session(policy).await;
            resume_and_end(&store, ws, proj, session).await;
            let rows = rows(&tmp);
            assert_eq!(rows.len(), 2, "{name}");
            let expected = if delayed {
                rows[0].completed_at.unwrap() + HOUR_MICROS
            } else {
                rows[1].requested_at
            };
            assert_eq!(rows[1].next_attempt_at, expected, "{name}: {rows:?}");
            assert!(
                (Timestamp::now().as_microsecond() - rows[1].requested_at).abs() < HOUR_MICROS / 60,
                "{name}: requested_at stays the real request time"
            );
        }
    }

    /// The checkpoint and the idle end reach the same rule.
    #[tokio::test]
    async fn checkpoint_and_idle_end_follow_the_resummary_interval() {
        let policy = ResummaryPolicy::new(HOUR, 2);
        let (tmp, store, ws, proj, session) = summarized_session(policy).await;
        insert_observation(&store, ws, proj, session).await;
        assert!(
            store
                .writer
                .enqueue_session_checkpoint(ws, proj, session)
                .await
                .unwrap()
        );
        let checkpoint = rows(&tmp);
        let due = checkpoint[0].completed_at.unwrap() + HOUR_MICROS;
        assert_eq!(checkpoint[1].next_attempt_at, due);

        insert_observation(&store, ws, proj, session).await;
        store.writer.end_session(session, None).await.unwrap();
        let mut conn = raw(&tmp);
        let tx = conn.transaction().unwrap();
        assert!(enqueue_in_tx_with_policy(&tx, policy, ws, proj, session).unwrap());
        tx.commit().unwrap();
        let idle = rows(&tmp);
        assert_eq!(idle[2].generation, 4);
        assert_eq!(idle[2].next_attempt_at, due);
    }

    #[tokio::test]
    async fn a_completion_older_than_the_interval_leaves_the_job_due_now() {
        let (tmp, store, ws, proj, session) =
            summarized_session(ResummaryPolicy::new(HOUR, 2)).await;
        raw(&tmp)
            .execute(
                "UPDATE session_consolidation_jobs SET completed_at = completed_at - ?1",
                [2 * HOUR_MICROS],
            )
            .unwrap();
        resume_and_end(&store, ws, proj, session).await;
        let rows = rows(&tmp);
        assert_eq!(rows[1].next_attempt_at, rows[1].requested_at);
    }

    /// The rule reads the latest completed round, not an older long one or a
    /// superseded row, whose `completed_at` is only when it was dropped.
    #[tokio::test]
    async fn only_the_latest_completed_round_sets_the_due_time() {
        let (tmp, store, ws, proj, session) =
            summarized_session(ResummaryPolicy::new(HOUR, 2)).await;
        let completed = rows(&tmp)[0].completed_at.unwrap();
        raw(&tmp)
            .execute(
                "INSERT INTO session_consolidation_jobs \
                 (session_id, workspace_id, project_id, generation, state, requested_at, \
                  next_attempt_at, started_at, completed_at, attempts, claim_id, last_error) \
                 SELECT session_id, workspace_id, project_id, 1, 'superseded', requested_at, \
                        next_attempt_at, NULL, completed_at + ?1, 0, NULL, 'superseded' \
                 FROM session_consolidation_jobs",
                [HOUR_MICROS],
            )
            .unwrap();
        resume_and_end(&store, ws, proj, session).await;
        assert_eq!(rows(&tmp)[2].next_attempt_at, completed + HOUR_MICROS);

        // The same row as a completed short round: it is now the latest one,
        // below the threshold, so nothing waits.
        raw(&tmp)
            .execute(
                "UPDATE session_consolidation_jobs SET state = 'completed' WHERE generation = 1",
                [],
            )
            .unwrap();
        resume_and_end(&store, ws, proj, session).await;
        let rows = rows(&tmp);
        assert_eq!(rows[3].next_attempt_at, rows[3].requested_at);
    }

    /// Ending a session again while its summary waits replaces the pending job
    /// and keeps the due time, so the summary cannot be postponed forever.
    #[tokio::test]
    async fn newer_generations_keep_one_pending_job_and_its_due_time() {
        let (tmp, store, ws, proj, session) =
            summarized_session(ResummaryPolicy::new(HOUR, 2)).await;
        resume_and_end(&store, ws, proj, session).await;
        let first_due = rows(&tmp)[1].next_attempt_at;
        for _ in 0..2 {
            resume_and_end(&store, ws, proj, session).await;
        }
        let rows = rows(&tmp);
        let pending: Vec<_> = rows.iter().filter(|row| row.state == "pending").collect();
        assert_eq!(pending.len(), 1, "{rows:?}");
        assert_eq!(pending[0].generation, 5);
        assert_eq!(pending[0].next_attempt_at, first_due);
        assert_eq!(rows[1].state, "superseded");
        assert_eq!(rows[2].state, "superseded");
        // Crash recovery queues the same generation again: nothing is added.
        assert!(
            !store
                .writer
                .enqueue_session_consolidation(ws, proj, session)
                .await
                .unwrap()
        );
        assert_eq!(self::rows(&tmp), rows);
    }

    /// A generation queued while a round runs waits from that round's
    /// completion, when the round covered enough observations.
    #[tokio::test]
    async fn a_job_queued_during_a_running_round_waits_from_its_completion() {
        for (min_observations, delayed) in [(2, true), (3, false)] {
            let (tmp, mut store, ws, proj, session) = open_session().await;
            store
                .writer
                .set_resummary_policy(ResummaryPolicy::new(HOUR, min_observations));
            insert_observation(&store, ws, proj, session).await;
            store.writer.end_session(session, None).await.unwrap();
            store
                .writer
                .enqueue_session_consolidation(ws, proj, session)
                .await
                .unwrap();
            let now = Timestamp::now().as_microsecond();
            let running = store
                .writer
                .claim_session_consolidation(now, now - 1)
                .await
                .unwrap()
                .unwrap();
            resume_and_end(&store, ws, proj, session).await;
            let queued = rows(&tmp);
            assert_eq!(queued[1].next_attempt_at, queued[1].requested_at);

            store
                .writer
                .complete_session_consolidation(running)
                .await
                .unwrap();
            let settled = rows(&tmp);
            let expected = if delayed {
                settled[0].completed_at.unwrap() + HOUR_MICROS
            } else {
                queued[1].next_attempt_at
            };
            assert_eq!(settled[1].next_attempt_at, expected, "{min_observations}");
            assert_eq!(settled[1].state, "pending");
            assert_eq!(settled[1].requested_at, queued[1].requested_at);
        }
    }

    /// Completion holds back only fresh jobs of its own session: a row waiting
    /// for a retry keeps its time, and so does another session's job.
    #[tokio::test]
    async fn completion_leaves_retries_and_other_sessions_alone() {
        let (tmp, mut store, ws, proj, session) = open_session().await;
        store
            .writer
            .set_resummary_policy(ResummaryPolicy::new(HOUR, 1));
        store.writer.end_session(session, None).await.unwrap();
        store
            .writer
            .enqueue_session_consolidation(ws, proj, session)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        let running = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        resume_and_end(&store, ws, proj, session).await;
        raw(&tmp)
            .execute(
                "UPDATE session_consolidation_jobs SET attempts = 1, last_error = 'x', \
                 next_attempt_at = 7 WHERE generation = 2",
                [],
            )
            .unwrap();
        let other = SessionId::new();
        store
            .writer
            .begin_session(NewSession {
                occurred_at: None,
                id: other,
                workspace_id: ws,
                project_id: proj,
                agent_kind: AgentKind::Codex,
                cwd: None,
                actor_user: None,
                origin: None,
                lineage: None,
            })
            .await
            .unwrap();
        for _ in 0..3 {
            insert_observation(&store, ws, proj, other).await;
        }
        store
            .writer
            .enqueue_session_checkpoint(ws, proj, other)
            .await
            .unwrap();
        store
            .writer
            .complete_session_consolidation(running)
            .await
            .unwrap();
        let rows = rows(&tmp);
        assert_eq!(rows[1].next_attempt_at, 7, "a retry keeps its time");
        assert_eq!(rows[2].next_attempt_at, rows[2].requested_at);
    }

    /// The waiting job is a plain row: a restart keeps it, it cannot be claimed
    /// a microsecond early, and it can at its due time.
    #[tokio::test]
    async fn a_waiting_job_survives_a_restart_and_is_claimed_when_due() {
        let (tmp, store, ws, proj, session) =
            summarized_session(ResummaryPolicy::new(HOUR, 2)).await;
        resume_and_end(&store, ws, proj, session).await;
        let due = rows(&tmp)[1].next_attempt_at;
        store.close().await;
        drop(store);

        let store = Store::open(tmp.path()).unwrap();
        assert!(
            store
                .writer
                .claim_session_consolidation(due - 1, 0)
                .await
                .unwrap()
                .is_none()
        );
        let job = store
            .writer
            .claim_session_consolidation(due, 0)
            .await
            .unwrap()
            .expect("the job is due");
        assert_eq!(job.generation(), 3, "it covers the whole session");
    }

    /// A manual round settles the generations it read and nothing newer. The
    /// newer job waits from that round's completion when the interval is on.
    #[tokio::test]
    async fn a_manual_round_settles_only_the_generations_it_covered() {
        for (policy, delayed) in [
            (ResummaryPolicy::default(), false),
            (ResummaryPolicy::new(HOUR, 2), true),
            (ResummaryPolicy::new(HOUR, 3), false),
        ] {
            let (tmp, store, ws, proj, session) = summarized_session(policy).await;
            let page = write_llm_page(
                &store,
                (ws, proj, session),
                &format!("sessions/{session}.md"),
            )
            .await;
            let mark = store.reader.session_read_mark(session).await.unwrap();
            // The long-ago worker round no longer holds anything back.
            raw(&tmp)
                .execute("UPDATE session_consolidation_jobs SET completed_at = 1", [])
                .unwrap();
            resume_and_end(&store, ws, proj, session).await;
            let before = rows(&tmp);
            assert_eq!(before[1].next_attempt_at, before[1].requested_at);
            let settled = store
                .writer
                .reconcile_session_consolidation_completed(session, mark, vec![page])
                .await
                .unwrap();
            assert_eq!(settled, 0, "generation 3 was not covered");
            let after = rows(&tmp);
            assert_eq!(after[1].state, "pending");
            if delayed {
                let waited = after[1].next_attempt_at - before[1].requested_at;
                assert!((HOUR_MICROS..HOUR_MICROS + 60_000_000).contains(&waited));
            } else {
                assert_eq!(after[1].next_attempt_at, before[1].next_attempt_at);
            }

            // Control: a round that read all three observations settles it.
            let settled = store
                .writer
                .reconcile_session_consolidation_completed(
                    session,
                    store.reader.session_read_mark(session).await.unwrap(),
                    vec![page],
                )
                .await
                .unwrap();
            assert_eq!(settled, 1);
            assert_eq!(rows(&tmp)[1].state, "completed");
        }
    }

    /// A failed generation the manual round did not read stays failed. Once
    /// pruning removed part of what it counted, no later round can reach its
    /// number, and the operator's rerun still clears it.
    #[tokio::test]
    async fn a_manual_round_clears_an_uncovered_failure_only_after_pruning() {
        for (pruned, expected) in [(false, "failed"), (true, "completed")] {
            let (tmp, store, ws, proj, session) =
                summarized_session(ResummaryPolicy::default()).await;
            let read = observation_ids(&tmp);
            let before = store.reader.session_read_mark(session).await.unwrap();
            resume_and_end(&store, ws, proj, session).await;
            // Requested in time, so only the number tells it apart.
            let mark = SessionReadMark {
                taken_at: Timestamp::now().as_microsecond(),
                ..before
            };
            let sources = SourceObservations::Listed(read);
            let path = format!("sessions/{session}.md");
            let page = write_page(&store, (ws, proj, session), &path, llm(), sources).await;
            raw(&tmp)
                .execute(
                    "UPDATE session_consolidation_jobs SET state = 'failed', last_error = 'x' \
                     WHERE generation = 3",
                    [],
                )
                .unwrap();
            if pruned {
                raw(&tmp)
                    .execute(
                        "DELETE FROM observations WHERE id = (SELECT MIN(id) FROM observations)",
                        [],
                    )
                    .unwrap();
            }
            store
                .writer
                .reconcile_session_consolidation_completed(session, mark, vec![page])
                .await
                .unwrap();
            assert_eq!(rows(&tmp)[1].state, expected, "{pruned}");
        }
    }

    async fn write_page(
        store: &Store,
        (ws, proj, session): (WorkspaceId, ProjectId, SessionId),
        path: &str,
        frontmatter: serde_json::Value,
        observations: SourceObservations,
    ) -> PageId {
        store
            .writer
            .upsert_page(NewPage {
                workspace_id: ws,
                project_id: proj,
                path: PagePath::new(path).unwrap(),
                title: "t".into(),
                // Every version differs.
                body: Uuid::new_v4().to_string(),
                tier: Tier::Episodic,
                frontmatter_json: frontmatter,
                pinned: false,
                links: Vec::new(),
                author_id: None,
                expires_at: None,
                entities: Vec::new(),
                evidence: vec![PageEvidence {
                    kind: PageEvidenceKind::Session,
                    source_id: session.to_string(),
                    observations,
                }],
                trust_class: None,
            })
            .await
            .unwrap()
    }

    fn llm() -> serde_json::Value {
        serde_json::json!({ "consolidated": true })
    }

    /// An LLM page compiled from everything the session holds now.
    async fn write_llm_page(
        store: &Store,
        ids: (WorkspaceId, ProjectId, SessionId),
        path: &str,
    ) -> PageId {
        write_page(store, ids, path, llm(), SourceObservations::WholeSession).await
    }

    fn observation_ids(tmp: &tempfile::TempDir) -> Vec<ObservationId> {
        raw(tmp)
            .prepare("SELECT id FROM observations ORDER BY rowid")
            .unwrap()
            .query_map([], |row| row.get::<_, Vec<u8>>(0))
            .unwrap()
            .map(|id| ObservationId::from_slice(&id.unwrap()).unwrap())
            .collect()
    }

    fn states(tmp: &tempfile::TempDir) -> Vec<(i64, String)> {
        rows(tmp)
            .into_iter()
            .map(|row| (row.generation, row.state))
            .collect()
    }

    async fn claim(store: &Store) -> SessionConsolidationJob {
        let due = Timestamp::now().as_microsecond() + 2 * HOUR_MICROS;
        store
            .writer
            .claim_session_consolidation(due, 0)
            .await
            .unwrap()
            .expect("a job is due")
    }

    /// Whatever else a manual round wrote, its job stays until the session's
    /// own page is stored: no page at all, another page, another session's.
    #[tokio::test]
    async fn a_round_without_the_session_page_settles_nothing() {
        let (tmp, store, ws, proj, session) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(ws, proj, session)
            .await
            .unwrap();
        let ids = (ws, proj, session);
        let concept = write_llm_page(&store, ids, "concepts/only.md").await;
        let foreign =
            write_llm_page(&store, ids, &format!("sessions/{}.md", SessionId::new())).await;
        let mark = store.reader.session_read_mark(session).await.unwrap();
        for written in [vec![], vec![concept], vec![foreign], vec![PageId::new()]] {
            let settled = store
                .writer
                .reconcile_session_consolidation_completed(session, mark, written)
                .await
                .unwrap();
            assert_eq!(settled, 0);
            assert_eq!(states(&tmp), [(1, "pending".to_owned())]);
        }
        let own = write_llm_page(&store, ids, &format!("sessions/{session}.md")).await;
        let settled = store
            .writer
            .reconcile_session_consolidation_completed(session, mark, vec![concept, own])
            .await
            .unwrap();
        assert_eq!(settled, 1);
        assert_eq!(states(&tmp), [(1, "completed".to_owned())]);
    }

    /// A job counts the whole session, so a manual round of a session that
    /// crossed projects settles it.
    #[tokio::test]
    async fn a_manual_round_settles_the_job_of_a_session_that_crossed_projects() {
        let (tmp, store, ws, proj, session) = open_session().await;
        let other = store
            .writer
            .get_or_create_project(ws, "other", None)
            .await
            .unwrap();
        insert_observation(&store, ws, other, session).await;
        store.writer.end_session(session, None).await.unwrap();
        store
            .writer
            .enqueue_session_consolidation(ws, proj, session)
            .await
            .unwrap();
        let page = write_llm_page(
            &store,
            (ws, proj, session),
            &format!("sessions/{session}.md"),
        )
        .await;
        let mark = store.reader.session_read_mark(session).await.unwrap();
        store
            .writer
            .reconcile_session_consolidation_completed(session, mark, vec![page])
            .await
            .unwrap();
        assert_eq!(states(&tmp), [(2, "completed".to_owned())]);
    }

    /// Retention prunes the session, it is resumed and it ends again, all while
    /// a manual round waits for its provider. The new end has a lower number
    /// than the round read, and its job must stay. So must the job of a
    /// checkpoint that comes instead.
    #[tokio::test]
    async fn an_end_after_pruning_during_a_manual_round_keeps_its_job() {
        for ends in [true, false] {
            let (tmp, store, ws, proj, session) =
                summarized_session(ResummaryPolicy::default()).await;
            let ids = (ws, proj, session);
            let path = format!("sessions/{session}.md");
            let page = write_llm_page(&store, ids, &path).await;
            store.writer.end_session(session, Some(page)).await.unwrap();
            let read = observation_ids(&tmp);

            let mark = store.reader.session_read_mark(session).await.unwrap();
            let later = Timestamp::now().as_microsecond() + HOUR_MICROS;
            let pruned = store
                .writer
                .prune_consolidated_observations(ws, proj, later, 100)
                .await
                .unwrap();
            assert_eq!(pruned.deleted, 2);
            insert_observation(&store, ws, proj, session).await;
            let queued = if ends {
                store.writer.end_session(session, Some(page)).await.unwrap();
                let writer = &store.writer;
                writer
                    .enqueue_session_consolidation(ws, proj, session)
                    .await
            } else {
                store
                    .writer
                    .enqueue_session_checkpoint(ws, proj, session)
                    .await
            }
            .unwrap();
            assert!(queued);
            let manual =
                write_page(&store, ids, &path, llm(), SourceObservations::Listed(read)).await;
            store
                .writer
                .reconcile_session_consolidation_completed(session, mark, vec![manual])
                .await
                .unwrap();
            assert_eq!(claim(&store).await.generation(), 1);
            let pruned = store
                .writer
                .prune_consolidated_observations(ws, proj, later, 100)
                .await
                .unwrap();
            assert_eq!(pruned.deleted, 0, "the only copy was pruned");
        }
    }

    /// Events delivered late carry their original time. They bring the count
    /// back to a used generation, and that old job did not cover them.
    #[tokio::test]
    async fn late_deliveries_with_old_times_do_not_look_covered() {
        let (tmp, store, ws, proj, session) = summarized_session(ResummaryPolicy::default()).await;
        let reused = || store.reader.session_generation_was_reused(session);
        assert!(!reused().await.unwrap(), "the job covered both");
        raw(&tmp).execute("DELETE FROM observations", []).unwrap();
        // The id's clock counts milliseconds.
        tokio::time::sleep(Duration::from_millis(5)).await;
        for _ in 0..2 {
            insert_observation(&store, ws, proj, session).await;
        }
        raw(&tmp)
            .execute("UPDATE observations SET created_at = 1", [])
            .unwrap();
        assert!(reused().await.unwrap());
    }

    /// Only work that arrived after the page's newest source makes it stale.
    #[tokio::test]
    async fn a_page_covers_the_session_until_new_work_arrives() {
        let (tmp, store, ws, proj, session) = open_session().await;
        let ids = (ws, proj, session);
        let path = format!("sessions/{session}.md");
        let covers = |page| store.reader.page_covers_session(page, session);
        let unsourced = write_page(&store, ids, &path, llm(), SourceObservations::Unrecorded).await;
        assert!(!covers(unsourced).await.unwrap());
        let page = write_llm_page(&store, ids, &path).await;
        assert!(covers(page).await.unwrap());
        for (kind, body, covered) in [
            ("session-end", "bye", true),
            ("stop", " ", true),
            ("stop", "the last answer", false),
            ("notification", "", false),
            ("user-prompt", "more", false),
        ] {
            insert_observation(&store, ws, proj, session).await;
            raw(&tmp)
                .execute(
                    "UPDATE observations SET kind = ?1, body = ?2, created_at = 1 \
                     WHERE rowid = (SELECT MAX(rowid) FROM observations)",
                    params![kind, body],
                )
                .unwrap();
            assert_eq!(covers(page).await.unwrap(), covered, "{kind} {body:?}");
            raw(&tmp)
                .execute(
                    "DELETE FROM observations \
                     WHERE rowid = (SELECT MAX(rowid) FROM observations)",
                    [],
                )
                .unwrap();
        }
    }

    /// What the page writers ask before they replace an LLM summary.
    #[tokio::test]
    async fn resummary_waits_reports_recent_running_and_pending_rounds() {
        let policy = ResummaryPolicy::new(HOUR, 2);
        let off = ResummaryPolicy::default();
        let (tmp, store, ws, proj, session) = summarized_session(policy).await;
        let waits = |policy, queues_job| {
            let reader = store.reader.clone();
            async move {
                reader
                    .session_resummary_waits(session, policy, queues_job)
                    .await
                    .unwrap()
            }
        };
        assert!(waits(policy, true).await, "recent completion");
        assert!(!waits(policy, false).await, "nothing is queued yet");
        assert!(!waits(off, true).await);
        assert!(!waits(ResummaryPolicy::new(HOUR, 3), true).await);

        resume_and_end(&store, ws, proj, session).await;
        assert!(waits(policy, false).await, "a job waits");
        assert!(!waits(off, false).await);

        let set = |sql: &str| raw(&tmp).execute(sql, []).unwrap();
        set("UPDATE session_consolidation_jobs SET last_error = 'x' WHERE generation = 3");
        assert!(!waits(policy, false).await, "a retry is not this wait");
        set(
            "UPDATE session_consolidation_jobs SET last_error = NULL, next_attempt_at = 1 \
             WHERE generation = 3",
        );
        assert!(!waits(policy, false).await, "a due job is not waiting");

        set("UPDATE session_consolidation_jobs SET completed_at = 1 WHERE generation = 2");
        assert!(!waits(policy, true).await, "old completion");
        set("UPDATE session_consolidation_jobs SET state = 'running' WHERE generation = 3");
        assert!(waits(policy, true).await, "a long round is running");
        assert!(!waits(ResummaryPolicy::new(HOUR, 4), true).await);
    }

    #[tokio::test]
    async fn checkpoint_enqueue_inserts_a_job_for_an_open_session() {
        let (_tmp, store, workspace_id, project_id, session_id) = open_session().await;
        assert!(
            store
                .writer
                .enqueue_session_checkpoint(workspace_id, project_id, session_id)
                .await
                .unwrap()
        );
        assert!(
            !store
                .writer
                .enqueue_session_checkpoint(workspace_id, project_id, session_id)
                .await
                .unwrap(),
            "the same open-session generation must be idempotent"
        );
        let now = Timestamp::now().as_microsecond();
        let job = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(job.session_id(), session_id);
        assert_eq!(job.generation(), 1);
        store
            .writer
            .complete_session_consolidation(job)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn checkpoint_enqueue_queues_a_resumed_sessions_new_generation() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        // SessionEnd already queued this generation; a checkpoint of the same
        // generation adds nothing.
        assert!(
            store
                .writer
                .enqueue_session_consolidation(workspace_id, project_id, session_id)
                .await
                .unwrap()
        );
        assert!(
            !store
                .writer
                .enqueue_session_checkpoint(workspace_id, project_id, session_id)
                .await
                .unwrap(),
            "the same generation is queued once"
        );
        // The session resumes (it keeps ended_at) and compacts: the checkpoint
        // replaced the page with the rule-based one, so its rewrite must queue.
        insert_observation(&store, workspace_id, project_id, session_id).await;
        assert!(
            store
                .writer
                .enqueue_session_checkpoint(workspace_id, project_id, session_id)
                .await
                .unwrap(),
            "a checkpoint on a resumed session queues its new generation"
        );
    }

    #[tokio::test]
    async fn session_end_enqueue_still_refuses_an_open_session() {
        let (_tmp, store, workspace_id, project_id, session_id) = open_session().await;
        assert!(
            !store
                .writer
                .enqueue_session_consolidation(workspace_id, project_id, session_id)
                .await
                .unwrap(),
            "SessionEnd enqueue must still require ended_at"
        );
    }

    #[tokio::test]
    async fn session_end_enqueue_supersedes_a_pending_checkpoint() {
        let (_tmp, store, workspace_id, project_id, session_id) = open_session().await;
        assert!(
            store
                .writer
                .enqueue_session_checkpoint(workspace_id, project_id, session_id)
                .await
                .unwrap()
        );
        insert_observation(&store, workspace_id, project_id, session_id).await;
        store.writer.end_session(session_id, None).await.unwrap();
        assert!(
            store
                .writer
                .enqueue_session_consolidation(workspace_id, project_id, session_id)
                .await
                .unwrap()
        );
        let now = Timestamp::now().as_microsecond();
        let job = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(job.generation(), 2, "the SessionEnd generation must run");
        store
            .writer
            .complete_session_consolidation(job)
            .await
            .unwrap();
        assert!(
            store
                .writer
                .claim_session_consolidation(now, now - 1)
                .await
                .unwrap()
                .is_none(),
            "the pending checkpoint must have been superseded"
        );
    }

    /// Without the SessionEnd opt-in nothing supersedes a pending checkpoint,
    /// so it still runs once after the end and rewrites the whole session.
    #[tokio::test]
    async fn pending_checkpoint_survives_an_end_without_the_session_end_opt_in() {
        let (_tmp, store, workspace_id, project_id, session_id) = open_session().await;
        assert!(
            store
                .writer
                .enqueue_session_checkpoint(workspace_id, project_id, session_id)
                .await
                .unwrap()
        );
        insert_observation(&store, workspace_id, project_id, session_id).await;
        store.writer.end_session(session_id, None).await.unwrap();

        let now = Timestamp::now().as_microsecond();
        let job = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .expect("the checkpoint must still be claimable after the end");
        assert_eq!(job.generation(), 1);
        store
            .writer
            .complete_session_consolidation(job)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn queue_is_idempotent_per_observation_generation() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        assert!(
            store
                .writer
                .enqueue_session_consolidation(workspace_id, project_id, session_id)
                .await
                .unwrap()
        );
        assert!(
            !store
                .writer
                .enqueue_session_consolidation(workspace_id, project_id, session_id)
                .await
                .unwrap()
        );

        let now = Timestamp::now().as_microsecond();
        let job = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(job.session_id(), session_id);
        assert_eq!(job.generation(), 1);
        assert_eq!(job.attempts(), 1);
        store
            .writer
            .complete_session_consolidation(job)
            .await
            .unwrap();
        assert!(
            store
                .writer
                .claim_session_consolidation(now, now - 1)
                .await
                .unwrap()
                .is_none()
        );

        insert_observation(&store, workspace_id, project_id, session_id).await;
        store.writer.end_session(session_id, None).await.unwrap();
        assert!(
            store
                .writer
                .enqueue_session_consolidation(workspace_id, project_id, session_id)
                .await
                .unwrap(),
            "resumed work creates a new immutable generation"
        );
        let job = store
            .writer
            .claim_session_consolidation(Timestamp::now().as_microsecond(), now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(job.generation(), 2);
    }

    #[tokio::test]
    async fn failed_claim_retries_and_graceful_release_does_not_spend_attempt() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        let first = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        store
            .writer
            .fail_session_consolidation(first, "provider unavailable".into(), Some(now + 100))
            .await
            .unwrap();
        assert!(
            store
                .writer
                .claim_session_consolidation(now + 99, now - 1)
                .await
                .unwrap()
                .is_none()
        );
        let second = store
            .writer
            .claim_session_consolidation(now + 100, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(second.attempts(), 2);
        store
            .writer
            .release_session_consolidation(second)
            .await
            .unwrap();
        let reclaim_at = Timestamp::now().as_microsecond() + 100;
        let reclaimed = store
            .writer
            .claim_session_consolidation(reclaim_at, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(reclaimed.attempts(), 2);
    }

    /// Two ended sessions, queued in the returned order.
    async fn two_queued_sessions() -> (tempfile::TempDir, Store, SessionId, SessionId) {
        let (tmp, store, workspace_id, project_id, first) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, first)
            .await
            .unwrap();
        let second = add_ended_session(&store, workspace_id, project_id).await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, second)
            .await
            .unwrap();
        (tmp, store, first, second)
    }

    async fn claim_at(store: &Store, now: i64) -> SessionConsolidationJob {
        store
            .writer
            .claim_session_consolidation(now, now - 1_000_000)
            .await
            .unwrap()
            .expect("a job is due")
    }

    /// Fairness between projects never hands out a job before its time: a
    /// project whose only job waits is passed over, whatever its turn, and the
    /// job comes back once the time arrives.
    #[tokio::test]
    async fn a_job_not_due_yet_is_never_claimed_whatever_its_projects_turn() {
        let (tmp, store, ws, busy, served) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(ws, busy, served)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        assert_eq!(claim_at(&store, now).await.session_id(), served);
        let next = add_ended_session(&store, ws, busy).await;
        let quiet = store
            .writer
            .get_or_create_project(ws, "quiet", None)
            .await
            .unwrap();
        let waiting = add_ended_session(&store, ws, quiet).await;
        for (project, session) in [(busy, next), (quiet, waiting)] {
            store
                .writer
                .enqueue_session_consolidation(ws, project, session)
                .await
                .unwrap();
        }
        let due = now + HOUR_MICROS;
        raw(&tmp)
            .execute(
                "UPDATE session_consolidation_jobs SET next_attempt_at = ?1 WHERE session_id = ?2",
                params![due, waiting.as_bytes()],
            )
            .unwrap();

        // `quiet` was never served, so its turn comes first; its job does not.
        let soon = Timestamp::now().as_microsecond();
        assert_eq!(claim_at(&store, soon).await.session_id(), next);
        let none = store
            .writer
            .claim_session_consolidation(due - 1, soon - 1_000_000)
            .await
            .unwrap();
        assert!(none.is_none(), "{none:?}");
        assert_eq!(claim_at(&store, due).await.session_id(), waiting);
    }

    async fn late_reply(store: &Store, ws: WorkspaceId, proj: ProjectId, session: SessionId) {
        let sanitizer = Sanitizer::builtin();
        store
            .writer
            .admit_hook_session_event_with_options(
                NewSession {
                    occurred_at: None,
                    id: session,
                    workspace_id: ws,
                    project_id: proj,
                    agent_kind: AgentKind::Codex,
                    cwd: None,
                    actor_user: None,
                    origin: None,
                    lineage: None,
                },
                Sanitized::new(
                    NewObservation {
                        occurred_at: None,
                        session_id: session,
                        workspace_id: ws,
                        project_id: proj,
                        kind: ObservationKind::Stop,
                        extension: None,
                        source_event: None,
                        title: "stop".into(),
                        body: "the late answer".into(),
                        importance: 5,
                        file_path: None,
                        trust_class: None,
                    },
                    &sanitizer,
                ),
                ai_memory_core::OwnerFilter::Any,
                None,
                None,
                None,
                crate::HookIngestOptions {
                    refresh_late_reply: true,
                    ..Default::default()
                },
            )
            .await
            .unwrap();
    }

    /// A late reply reopens the round that finished without it, but the
    /// minimum interval still holds: neither the reply nor an end after it
    /// brings the next summary forward.
    #[tokio::test]
    async fn a_late_reply_does_not_bypass_the_minimum_interval() {
        for (policy, waits) in [
            (ResummaryPolicy::new(HOUR, 1), true),
            (ResummaryPolicy::default(), false),
        ] {
            let (tmp, store, ws, proj, session) = summarized_session(policy).await;
            let completed = rows(&tmp)[0].completed_at.unwrap();
            late_reply(&store, ws, proj, session).await;
            let reopened = &rows(&tmp)[0];
            assert_eq!(reopened.state, "pending");
            if waits {
                assert_eq!(reopened.next_attempt_at, completed + HOUR_MICROS);
            } else {
                assert!(reopened.next_attempt_at < completed + HOUR_MICROS);
            }

            resume_and_end(&store, ws, proj, session).await;
            let rows = rows(&tmp);
            let last = rows.last().unwrap();
            assert_eq!(last.state, "pending");
            if waits {
                assert_eq!(last.next_attempt_at, completed + HOUR_MICROS);
            } else {
                assert_eq!(last.next_attempt_at, last.requested_at);
            }
        }
    }

    /// The reopened round is the one that counts, not an older one, also after
    /// a newer end has taken its place in the queue.
    #[tokio::test]
    async fn a_late_reply_keeps_the_time_of_the_last_of_several_rounds() {
        let policy = ResummaryPolicy::new(HOUR, 1);
        let (tmp, store, ws, proj, session) = summarized_session(policy).await;
        raw(&tmp)
            .execute(
                "UPDATE session_consolidation_jobs SET completed_at = completed_at - ?1",
                [2 * HOUR_MICROS],
            )
            .unwrap();
        resume_and_end(&store, ws, proj, session).await;
        let job = claim_at(&store, Timestamp::now().as_microsecond()).await;
        store
            .writer
            .complete_session_consolidation(job)
            .await
            .unwrap();
        let second = rows(&tmp)[1].completed_at.unwrap();

        late_reply(&store, ws, proj, session).await;
        assert_eq!(rows(&tmp)[1].state, "pending");
        assert_eq!(rows(&tmp)[1].next_attempt_at, second + HOUR_MICROS);

        for newest in [2, 3] {
            resume_and_end(&store, ws, proj, session).await;
            let rows = rows(&tmp);
            assert_eq!(rows[newest].state, "pending");
            assert_eq!(rows[newest].next_attempt_at, second + HOUR_MICROS);
            assert_eq!(rows[1].state, "completed");
            assert_eq!(rows[1].completed_at, Some(second));
        }
        // An ordinary waiting job is still dropped by a newer one.
        assert_eq!(rows(&tmp)[2].state, "superseded");
    }

    /// The same when the reply lands while the round that missed it still runs:
    /// the round reopens on completion, one interval later.
    #[tokio::test]
    async fn a_reply_during_a_round_reopens_it_after_the_minimum_interval() {
        for (policy, waits) in [
            (ResummaryPolicy::new(HOUR, 1), true),
            (ResummaryPolicy::default(), false),
        ] {
            let (tmp, mut store, ws, proj, session) = ended_session().await;
            store.writer.set_resummary_policy(policy);
            store
                .writer
                .enqueue_session_consolidation(ws, proj, session)
                .await
                .unwrap();
            let job = claim_at(&store, Timestamp::now().as_microsecond()).await;
            let job = store
                .reader
                .read_session_observations(ws, proj, session, move |snapshot| {
                    let mut job = job;
                    snapshot
                        .record_consolidation_request(&mut job)
                        .map(|()| job)
                })
                .await
                .unwrap();
            late_reply(&store, ws, proj, session).await;
            assert_eq!(rows(&tmp)[0].state, "running");
            let before = Timestamp::now().as_microsecond();
            store
                .writer
                .complete_session_consolidation(job)
                .await
                .unwrap();
            let reopened = &rows(&tmp)[0];
            assert_eq!(reopened.state, "pending");
            assert_eq!(reopened.next_attempt_at >= before + HOUR_MICROS, waits);
        }
    }

    #[tokio::test]
    async fn a_failed_job_waits_behind_the_jobs_not_tried_yet() {
        let (_tmp, store, first, second) = two_queued_sessions().await;
        let now = Timestamp::now().as_microsecond();
        let job = claim_at(&store, now).await;
        assert_eq!(job.session_id(), first, "new jobs keep their request order");
        store
            .writer
            .fail_session_consolidation(job, "retry".into(), Some(now + 100))
            .await
            .unwrap();
        assert_eq!(claim_at(&store, now + 200).await.session_id(), second);
        assert_eq!(claim_at(&store, now + 200).await.session_id(), first);
    }

    #[tokio::test]
    async fn jobs_due_at_the_same_time_keep_their_request_order() {
        let (_tmp, store, first, second) = two_queued_sessions().await;
        let now = Timestamp::now().as_microsecond();
        let older = claim_at(&store, now).await;
        let newer = claim_at(&store, now).await;
        for job in [newer, older] {
            store
                .writer
                .fail_session_consolidation(job, "retry".into(), Some(now + 100))
                .await
                .unwrap();
        }
        assert_eq!(claim_at(&store, now + 200).await.session_id(), first);
        assert_eq!(claim_at(&store, now + 200).await.session_id(), second);
    }

    #[tokio::test]
    async fn a_released_job_is_claimed_again_before_newer_jobs() {
        let (_tmp, store, first, _second) = two_queued_sessions().await;
        let (_, _, queued_due) = job_state_and_attempts(&store, first);
        let now = Timestamp::now().as_microsecond();
        let job = claim_at(&store, now).await;
        assert_eq!(job.session_id(), first);
        store
            .writer
            .release_session_consolidation(job)
            .await
            .unwrap();
        assert_eq!(
            job_state_and_attempts(&store, first),
            ("pending".into(), 0, queued_due)
        );
        let now = Timestamp::now().as_microsecond();
        assert_eq!(claim_at(&store, now).await.session_id(), first);
    }

    #[tokio::test]
    async fn an_outage_settlement_reports_whether_the_job_ended() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        let job = claim_at(&store, now).await;
        let ended = store
            .writer
            .defer_session_consolidation(job, "outage".into(), now)
            .await
            .unwrap();
        assert!(!ended, "a deferred job stays queued");
        for attempt in 1..=SESSION_CONSOLIDATION_MAX_ATTEMPTS {
            let job = claim_at(&store, now).await;
            assert_eq!(job.attempts(), attempt);
            let ended = store
                .writer
                .fail_session_consolidation(job, "outage".into(), Some(now))
                .await
                .unwrap();
            assert_eq!(ended, attempt == SESSION_CONSOLIDATION_MAX_ATTEMPTS);
        }
        assert_eq!(job_state_and_attempts(&store, session_id).0, "failed");
    }

    /// The row after `defer`: state, attempts, completed, claimed, last error.
    fn settled_row(
        store: &Store,
        session_id: SessionId,
    ) -> (String, u32, bool, bool, Option<String>) {
        let db = Connection::open(store.db_path()).unwrap();
        db.query_row(
            "SELECT state, attempts, completed_at IS NOT NULL, claim_id IS NOT NULL, last_error \
             FROM session_consolidation_jobs WHERE session_id = ?1",
            params![session_id.as_bytes()],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .unwrap()
    }

    /// One session with `spent` transport failures behind it, and the time it
    /// is due.
    async fn session_with_transport_failures(
        spent: u32,
    ) -> (tempfile::TempDir, Store, SessionId, i64) {
        let (tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        // Read after the enqueue, however long the setup took.
        let now = Timestamp::now().as_microsecond();
        for _ in 0..spent {
            let job = claim_at(&store, now).await;
            store
                .writer
                .fail_session_consolidation(
                    job,
                    TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR.into(),
                    Some(now),
                )
                .await
                .unwrap();
        }
        (tmp, store, session_id, now)
    }

    #[tokio::test]
    async fn defer_ends_a_recovered_lease_at_the_hard_cap() {
        let cap = TRANSPORT_RECOVERY_MAX_ATTEMPTS;
        let (_tmp, store, session_id, now) = session_with_transport_failures(cap - 1).await;
        // The last attempt's lease expires twice without a settlement.
        claim_at(&store, now).await;
        let stale = claim_at(&store, now + 2_000_000).await;
        let current = claim_at(&store, now + 4_000_000).await;
        assert_eq!((current.attempts(), current.attempt_spent()), (cap, false));

        store
            .writer
            .defer_session_consolidation(stale, "outage".into(), now)
            .await
            .expect_err("a stale claim must not end the job");
        assert_eq!(
            settled_row(&store, session_id),
            ("running".into(), cap, false, true, None)
        );

        let ended = store
            .writer
            .defer_session_consolidation(current, "outage".into(), now)
            .await
            .unwrap();
        assert!(ended);
        assert_eq!(
            settled_row(&store, session_id),
            ("failed".into(), cap, true, false, Some("outage".into()))
        );
    }

    #[tokio::test]
    async fn defer_ends_a_released_final_attempt_at_the_hard_cap() {
        let cap = TRANSPORT_RECOVERY_MAX_ATTEMPTS;
        let (_tmp, store, session_id, now) = session_with_transport_failures(cap - 1).await;
        claim_at(&store, now).await;
        let recovered = claim_at(&store, now + 2_000_000).await;
        store
            .writer
            .release_session_consolidation(recovered)
            .await
            .unwrap();
        let resumed = claim_at(&store, now).await;
        assert!(!resumed.attempt_spent());
        let ended = store
            .writer
            .defer_session_consolidation(resumed, "outage".into(), now)
            .await
            .unwrap();
        assert!(ended);
        assert_eq!(settled_row(&store, session_id).0, "failed");
    }

    #[tokio::test]
    async fn defer_returns_the_attempt_of_a_claim_that_spent_the_last_one() {
        let cap = TRANSPORT_RECOVERY_MAX_ATTEMPTS;
        let (_tmp, store, session_id, now) = session_with_transport_failures(cap - 1).await;
        let last = claim_at(&store, now).await;
        assert_eq!((last.attempts(), last.attempt_spent()), (cap, true));
        let ended = store
            .writer
            .defer_session_consolidation(last, "outage".into(), now)
            .await
            .unwrap();
        assert!(!ended);
        assert_eq!(
            settled_row(&store, session_id),
            (
                "pending".into(),
                cap - 1,
                false,
                false,
                Some("outage".into())
            )
        );
        assert_eq!(claim_at(&store, now).await.attempts(), cap);
    }

    #[tokio::test]
    async fn defer_keeps_a_recovered_lease_below_the_hard_cap_claimable() {
        let cap = TRANSPORT_RECOVERY_MAX_ATTEMPTS;
        let (_tmp, store, session_id, now) = session_with_transport_failures(cap - 2).await;
        claim_at(&store, now).await;
        let recovered = claim_at(&store, now + 2_000_000).await;
        assert!(!recovered.attempt_spent());
        let ended = store
            .writer
            .defer_session_consolidation(recovered, "outage".into(), now)
            .await
            .unwrap();
        assert!(!ended);
        assert_eq!(
            settled_row(&store, session_id),
            (
                "pending".into(),
                cap - 1,
                false,
                false,
                Some("outage".into())
            )
        );
        assert_eq!(claim_at(&store, now).await.attempts(), cap);
    }

    #[tokio::test]
    async fn newer_generation_supersedes_older_pending_work() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        insert_observation(&store, workspace_id, project_id, session_id).await;
        store.writer.end_session(session_id, None).await.unwrap();
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();

        let now = Timestamp::now().as_microsecond();
        let latest = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(latest.generation(), 2);
        store
            .writer
            .complete_session_consolidation(latest)
            .await
            .unwrap();
        assert!(
            store
                .writer
                .claim_session_consolidation(now, now - 1)
                .await
                .unwrap()
                .is_none(),
            "the superseded first generation must not run"
        );
    }

    #[tokio::test]
    async fn expired_lease_rejects_completion_from_the_old_claim() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        let first = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        let second = store
            .writer
            .claim_session_consolidation(now + 100, now)
            .await
            .unwrap()
            .unwrap();
        assert!(
            store
                .writer
                .complete_session_consolidation(first)
                .await
                .is_err(),
            "an expired claim must not complete its replacement's lease"
        );
        assert_eq!(second.attempts(), 1);
        store
            .writer
            .release_session_consolidation(second)
            .await
            .unwrap();
        let reclaimed = store
            .writer
            .claim_session_consolidation(Timestamp::now().as_microsecond() + 100, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            reclaimed.attempts(),
            2,
            "release after a recovered lease must retain the original attempt count"
        );
        store
            .writer
            .complete_session_consolidation(reclaimed)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn defer_is_claim_guarded_and_returns_only_a_claim_spent_attempt() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        let first = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert!(first.attempt_spent());
        let second = store
            .writer
            .claim_session_consolidation(now + 100, now)
            .await
            .unwrap()
            .unwrap();
        assert!(!second.attempt_spent());

        let defer_error = store
            .writer
            .defer_session_consolidation(first.clone(), "provider unavailable".into(), now + 200)
            .await
            .unwrap_err();
        let release_error = store
            .writer
            .release_session_consolidation(first)
            .await
            .unwrap_err();
        assert_eq!(defer_error.to_string(), release_error.to_string());
        let db = Connection::open(store.db_path()).unwrap();
        let (state, attempts, claim_id): (String, u32, Option<Vec<u8>>) = db
            .query_row(
                "SELECT state, attempts, claim_id FROM session_consolidation_jobs WHERE session_id = ?1",
                params![session_id.as_bytes()],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap();
        assert_eq!(state, "running");
        assert_eq!(attempts, 1);
        assert!(
            claim_id.is_some(),
            "the stale defer must not clear the replacement lease"
        );

        store
            .writer
            .defer_session_consolidation(second, "provider unavailable".into(), now + 200)
            .await
            .unwrap();
        let (state, attempts, due) = job_state_and_attempts(&store, session_id);
        assert_eq!((state.as_str(), attempts), ("pending", 1));
        assert_eq!(due, now + 200);
    }

    #[tokio::test]
    async fn manual_reconcile_completes_a_terminally_failed_job() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        // Drive the job to terminal `failed`: spend every attempt but the last
        // with a scheduled retry, then fail the final attempt with no retry.
        for _ in 1..SESSION_CONSOLIDATION_MAX_ATTEMPTS {
            let job = store
                .writer
                .claim_session_consolidation(now, now - 1)
                .await
                .unwrap()
                .unwrap();
            store
                .writer
                .fail_session_consolidation(job, "retry".into(), Some(now))
                .await
                .unwrap();
        }
        let terminal = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(terminal.attempts(), SESSION_CONSOLIDATION_MAX_ATTEMPTS);
        store
            .writer
            .fail_session_consolidation(terminal, "terminal".into(), None)
            .await
            .unwrap();
        // A terminally failed job is never re-claimed by the worker.
        assert!(
            store
                .writer
                .claim_session_consolidation(now + 1_000, now - 1)
                .await
                .unwrap()
                .is_none(),
            "a terminally failed job must not be re-claimed"
        );

        let page = write_llm_page(
            &store,
            (workspace_id, project_id, session_id),
            &format!("sessions/{session_id}.md"),
        )
        .await;
        let mark = store.reader.session_read_mark(session_id).await.unwrap();
        // The manual reconcile flips the terminal row to `completed`.
        let updated = store
            .writer
            .reconcile_session_consolidation_completed(session_id, mark, vec![page])
            .await
            .unwrap();
        assert_eq!(updated, 1, "the failed job row must be reconciled");
        assert!(
            store
                .writer
                .claim_session_consolidation(now + 1_000, now - 1)
                .await
                .unwrap()
                .is_none(),
            "a reconciled job stays completed and is never re-claimed"
        );
    }

    #[tokio::test]
    async fn manual_reconcile_leaves_a_live_running_lease_intact() {
        // Invariant #16 / #2 guard: a manual reconcile must never stomp a live
        // worker lease. This control fails if the reconcile WHERE clause is
        // widened to touch `state = 'running'`.
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        let leased = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(leased.attempts(), 1);

        let page = write_llm_page(
            &store,
            (workspace_id, project_id, session_id),
            &format!("sessions/{session_id}.md"),
        )
        .await;
        let mark = store.reader.session_read_mark(session_id).await.unwrap();
        // Reconcile while the automatic worker holds the lease: it must not
        // touch the `running` row.
        let updated = store
            .writer
            .reconcile_session_consolidation_completed(session_id, mark, vec![page])
            .await
            .unwrap();
        assert_eq!(
            updated, 0,
            "a live running lease must be left intact by the reconcile"
        );

        // The lease is still valid: its own claim-guarded completion succeeds,
        // proving the reconcile did not clear claim_id or change its state.
        store
            .writer
            .complete_session_consolidation(leased)
            .await
            .expect("the untouched lease must still complete through its own claim");
    }

    #[tokio::test]
    async fn expired_final_attempt_replays_without_spending_an_extra_attempt() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        for expected_attempt in 1..SESSION_CONSOLIDATION_MAX_ATTEMPTS {
            let job = store
                .writer
                .claim_session_consolidation(now, now - 1)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(job.attempts(), expected_attempt);
            store
                .writer
                .fail_session_consolidation(job, "retry".into(), Some(now))
                .await
                .unwrap();
        }
        let final_claim = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(final_claim.attempts(), SESSION_CONSOLIDATION_MAX_ATTEMPTS);

        let recovered = store
            .writer
            .claim_session_consolidation(now + 1, now)
            .await
            .unwrap()
            .expect("a crashed final attempt must be recovered from its expired lease");
        assert_eq!(recovered.attempts(), SESSION_CONSOLIDATION_MAX_ATTEMPTS);
        store
            .writer
            .fail_session_consolidation(recovered, "terminal".into(), None)
            .await
            .unwrap();
    }

    async fn add_ended_session(
        store: &Store,
        workspace_id: WorkspaceId,
        project_id: ProjectId,
    ) -> SessionId {
        let session_id = SessionId::new();
        store
            .writer
            .begin_session(NewSession {
                occurred_at: None,
                id: session_id,
                workspace_id,
                project_id,
                agent_kind: AgentKind::Codex,
                cwd: None,
                actor_user: None,
                origin: None,
                lineage: None,
            })
            .await
            .unwrap();
        insert_observation(store, workspace_id, project_id, session_id).await;
        store.writer.end_session(session_id, None).await.unwrap();
        session_id
    }

    fn job_state_and_attempts(store: &Store, session_id: SessionId) -> (String, u32, i64) {
        let db = Connection::open(store.db_path()).unwrap();
        db.query_row(
            "SELECT state, attempts, next_attempt_at \
             FROM session_consolidation_jobs WHERE session_id = ?1",
            params![session_id.as_bytes()],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn transport_unreachable_failure_retries_past_standard_cap_up_to_recovery_cap() {
        check_transport_retry_budget(TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR).await;
    }

    #[tokio::test]
    async fn fallback_transport_unreachable_failure_uses_the_same_retry_budget() {
        check_transport_retry_budget(FALLBACK_TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR).await;
    }

    async fn check_transport_retry_budget(error: &str) {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();

        for expected_attempt in 1..TRANSPORT_RECOVERY_MAX_ATTEMPTS {
            let job = store
                .writer
                .claim_session_consolidation(now, now - 1)
                .await
                .unwrap()
                .expect("transport-unreachable job must stay claimable below recovery cap");
            assert_eq!(job.attempts(), expected_attempt);
            store
                .writer
                .fail_session_consolidation(job, error.into(), Some(now))
                .await
                .unwrap();
            let (state, attempts, _) = job_state_and_attempts(&store, session_id);
            assert_eq!(state, "pending");
            assert_eq!(attempts, expected_attempt);
        }

        let final_claim = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .expect("the final recovery attempt must still be claimable");
        assert_eq!(final_claim.attempts(), TRANSPORT_RECOVERY_MAX_ATTEMPTS);
        store
            .writer
            .fail_session_consolidation(final_claim, error.into(), Some(now))
            .await
            .unwrap();

        let (state, attempts, _) = job_state_and_attempts(&store, session_id);
        assert_eq!(state, "failed");
        assert_eq!(attempts, TRANSPORT_RECOVERY_MAX_ATTEMPTS);
        assert!(
            store
                .writer
                .claim_session_consolidation(now + 1_000, now - 1)
                .await
                .unwrap()
                .is_none(),
            "a transport-failed job at the hard cap must not be re-claimed"
        );
    }

    #[tokio::test]
    async fn reclaimed_final_attempt_can_resume_after_graceful_release() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();
        let cap = TRANSPORT_RECOVERY_MAX_ATTEMPTS;
        for expected_attempt in 1..cap {
            let job = store
                .writer
                .claim_session_consolidation(now, now - 1)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(job.attempts(), expected_attempt);
            store
                .writer
                .fail_session_consolidation(
                    job,
                    TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR.into(),
                    Some(now),
                )
                .await
                .unwrap();
        }

        let final_claim = store
            .writer
            .claim_session_consolidation(now, now - 1)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(final_claim.attempts(), cap);
        let recovered = store
            .writer
            .claim_session_consolidation(now + 1, now)
            .await
            .unwrap()
            .expect("an expired final lease can be recovered");
        assert_eq!(recovered.attempts(), cap);
        store
            .writer
            .release_session_consolidation(recovered)
            .await
            .unwrap();

        let (state, attempts, due) = job_state_and_attempts(&store, session_id);
        assert_eq!((state.as_str(), attempts), ("pending", cap));
        assert!(
            store
                .writer
                .claim_session_consolidation(due - 1, due - 1)
                .await
                .unwrap()
                .is_none(),
            "a released continuation still respects its due time"
        );
        let continuation = store
            .writer
            .claim_session_consolidation(due, due - 1)
            .await
            .unwrap()
            .expect("graceful release must leave the interrupted final attempt claimable");
        assert_eq!(continuation.attempts(), cap);

        store
            .writer
            .release_session_consolidation(continuation)
            .await
            .unwrap();
        let (state, attempts, due) = job_state_and_attempts(&store, session_id);
        assert_eq!((state.as_str(), attempts), ("pending", cap));
        let resumed = store
            .writer
            .claim_session_consolidation(due, due - 1)
            .await
            .unwrap()
            .expect("another shutdown must leave the same attempt claimable");
        assert_eq!(resumed.attempts(), cap);
        store
            .writer
            .fail_session_consolidation(
                resumed,
                TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR.into(),
                Some(due),
            )
            .await
            .unwrap();
        let (state, attempts, _) = job_state_and_attempts(&store, session_id);
        assert_eq!((state.as_str(), attempts), ("failed", cap));
        assert!(
            store
                .writer
                .claim_session_consolidation(due + 1, due)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn non_transport_failure_still_terminates_at_standard_attempt_cap() {
        let (_tmp, store, workspace_id, project_id, session_id) = ended_session().await;
        store
            .writer
            .enqueue_session_consolidation(workspace_id, project_id, session_id)
            .await
            .unwrap();
        let now = Timestamp::now().as_microsecond();

        for expected_attempt in 1..=SESSION_CONSOLIDATION_MAX_ATTEMPTS {
            let job = store
                .writer
                .claim_session_consolidation(now, now - 1)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(job.attempts(), expected_attempt);
            store
                .writer
                .fail_session_consolidation(
                    job,
                    "consolidation failed: class=provider status=503".into(),
                    Some(now),
                )
                .await
                .unwrap();
        }

        let (state, attempts, _) = job_state_and_attempts(&store, session_id);
        assert_eq!(state, "failed");
        assert_eq!(attempts, SESSION_CONSOLIDATION_MAX_ATTEMPTS);
        assert!(
            store
                .writer
                .claim_session_consolidation(now + 1_000, now - 1)
                .await
                .unwrap()
                .is_none(),
            "non-transport transient failures must still stop at SESSION_CONSOLIDATION_MAX_ATTEMPTS"
        );
    }

    #[tokio::test]
    async fn requeue_transport_failed_respects_limit_error_filter_and_hard_cap() {
        let (_tmp, store, workspace_id, project_id, failed_a) = ended_session().await;
        let failed_b = add_ended_session(&store, workspace_id, project_id).await;
        let failed_c = add_ended_session(&store, workspace_id, project_id).await;
        let capped = add_ended_session(&store, workspace_id, project_id).await;
        let terminal_400 = add_ended_session(&store, workspace_id, project_id).await;
        let failed_503 = add_ended_session(&store, workspace_id, project_id).await;
        let slow_pending = add_ended_session(&store, workspace_id, project_id).await;

        for sid in [
            failed_a,
            failed_b,
            failed_c,
            capped,
            terminal_400,
            failed_503,
            slow_pending,
        ] {
            store
                .writer
                .enqueue_session_consolidation(workspace_id, project_id, sid)
                .await
                .unwrap();
        }

        let now = Timestamp::now().as_microsecond();
        let future = now + 3_600_000_000;
        {
            let db = Connection::open(store.db_path()).unwrap();
            // Simulate jobs that exhausted the old 5-attempt cap during an outage.
            for sid in [failed_a, failed_b, failed_c] {
                db.execute(
                    "UPDATE session_consolidation_jobs \
                     SET state = 'failed', attempts = ?1, completed_at = ?2, \
                         next_attempt_at = ?2, last_error = ?3 \
                     WHERE session_id = ?4",
                    params![
                        i64::from(SESSION_CONSOLIDATION_MAX_ATTEMPTS),
                        now - 10_000,
                        TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR,
                        sid.as_bytes(),
                    ],
                )
                .unwrap();
            }
            // Transport-failed job already at the hard cap: must never be requeued.
            db.execute(
                "UPDATE session_consolidation_jobs \
                 SET state = 'failed', attempts = ?1, completed_at = ?2, \
                     next_attempt_at = ?2, last_error = ?3 \
                 WHERE session_id = ?4",
                params![
                    i64::from(TRANSPORT_RECOVERY_MAX_ATTEMPTS),
                    now - 10_000,
                    TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR,
                    capped.as_bytes(),
                ],
            )
            .unwrap();
            // Non-transport terminal 400 failure: must never be requeued.
            db.execute(
                "UPDATE session_consolidation_jobs \
                 SET state = 'failed', attempts = 1, completed_at = ?1, \
                     next_attempt_at = ?1, last_error = 'consolidation failed: class=provider status=400' \
                 WHERE session_id = ?2",
                params![now - 10_000, terminal_400.as_bytes()],
            )
            .unwrap();
            // Non-transport 503 failure past cap: must never be requeued.
            db.execute(
                "UPDATE session_consolidation_jobs \
                 SET state = 'failed', attempts = ?1, completed_at = ?2, \
                     next_attempt_at = ?2, last_error = 'consolidation failed: class=provider status=503' \
                 WHERE session_id = ?3",
                params![
                    i64::from(SESSION_CONSOLIDATION_MAX_ATTEMPTS),
                    now - 10_000,
                    failed_503.as_bytes(),
                ],
            )
            .unwrap();
            // Slow outage backoff pending job: expedited to `now` on recovery.
            db.execute(
                "UPDATE session_consolidation_jobs \
                 SET state = 'pending', attempts = 6, next_attempt_at = ?1, \
                     last_error = ?2 \
                 WHERE session_id = ?3",
                params![
                    future,
                    FALLBACK_TRANSPORT_UNREACHABLE_CONSOLIDATION_ERROR,
                    slow_pending.as_bytes(),
                ],
            )
            .unwrap();
        }

        // First call is bounded to limit = 2.
        let first_batch = store
            .writer
            .requeue_transport_failed_session_consolidations(now, 2)
            .await
            .unwrap();
        assert_eq!(first_batch, 2, "requeue must respect the per-call limit");

        // Second call picks up the remaining 2 eligible jobs (1 failed + 1 delayed pending).
        let second_batch = store
            .writer
            .requeue_transport_failed_session_consolidations(now, 10)
            .await
            .unwrap();
        assert_eq!(second_batch, 2);

        // Third call is a no-op: all eligible jobs are already pending & due.
        let third_batch = store
            .writer
            .requeue_transport_failed_session_consolidations(now, 10)
            .await
            .unwrap();
        assert_eq!(third_batch, 0);

        for sid in [failed_a, failed_b, failed_c, slow_pending] {
            let (state, _, next_attempt_at) = job_state_and_attempts(&store, sid);
            assert_eq!(state, "pending");
            assert_eq!(next_attempt_at, now);
        }
        for sid in [capped, terminal_400, failed_503] {
            let (state, _, _) = job_state_and_attempts(&store, sid);
            assert_eq!(
                state, "failed",
                "capped and non-transport failed jobs must remain untouched"
            );
        }
    }

    async fn enqueue_ended_session_at(
        store: &Store,
        workspace_id: WorkspaceId,
        project_id: ProjectId,
        requested_at: i64,
    ) -> SessionId {
        let session_id = SessionId::new();
        store
            .writer
            .begin_session(NewSession {
                occurred_at: None,
                id: session_id,
                workspace_id,
                project_id,
                agent_kind: AgentKind::Codex,
                cwd: None,
                actor_user: None,
                origin: None,
                lineage: None,
            })
            .await
            .unwrap();
        insert_observation(store, workspace_id, project_id, session_id).await;
        store.writer.end_session(session_id, None).await.unwrap();
        assert!(
            store
                .writer
                .enqueue_session_consolidation(workspace_id, project_id, session_id)
                .await
                .unwrap()
        );
        let db = Connection::open(store.db_path()).unwrap();
        db.execute(
            "UPDATE session_consolidation_jobs \
             SET requested_at = ?1, next_attempt_at = ?1 \
             WHERE session_id = ?2",
            params![requested_at, session_id.as_bytes()],
        )
        .unwrap();
        session_id
    }

    #[test]
    fn claim_next_work_grows_linearly_with_one_projects_backlog_and_history() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let steps = |jobs_per_state: i64| {
            let mut conn = Connection::open_in_memory().unwrap();
            crate::migrations::run(&mut conn).unwrap();
            let ws = crate::ops::get_or_create_workspace(&mut conn, "default").unwrap();
            let busy = crate::ops::get_or_create_project(&mut conn, &ws, "busy", None).unwrap();
            let peer = crate::ops::get_or_create_project(&mut conn, &ws, "peer", None).unwrap();
            let busy_jobs = jobs_per_state * 2;
            conn.execute(
                "WITH RECURSIVE seq(n) AS (VALUES(1) UNION ALL SELECT n + 1 FROM seq WHERE n <= ?4) \
                 INSERT INTO sessions (id, workspace_id, project_id, agent_kind, started_at, ended_at) \
                 SELECT randomblob(16), ?1, CASE WHEN n <= ?4 THEN ?2 ELSE ?3 END, \
                        'codex', n, n FROM seq",
                params![ws.as_bytes(), busy.as_bytes(), peer.as_bytes(), busy_jobs],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO session_consolidation_jobs \
                    (session_id, workspace_id, project_id, generation, state, requested_at, \
                     next_attempt_at, started_at, completed_at, attempts) \
                 SELECT id, workspace_id, project_id, 1, \
                        CASE WHEN ended_at <= ?1 THEN 'completed' ELSE 'pending' END, \
                        ended_at, ended_at, CASE WHEN ended_at <= ?1 THEN ended_at END, \
                        CASE WHEN ended_at <= ?1 THEN ended_at END, ended_at <= ?1 \
                 FROM sessions",
                [jobs_per_state],
            )
            .unwrap();

            let steps = Arc::new(AtomicUsize::new(0));
            let counted = Arc::clone(&steps);
            conn.progress_handler(
                1,
                Some(move || {
                    counted.fetch_add(1, Ordering::Relaxed);
                    false
                }),
            )
            .unwrap();
            let job = claim_next(&mut conn, busy_jobs + 1, 0).unwrap().unwrap();
            assert_eq!(job.project_id(), peer);
            steps.load(Ordering::Relaxed)
        };

        let small = steps(250);
        let large = steps(500);
        println!("SQLite work for 250 and 500 jobs per state: {small} -> {large} VM steps");
        assert!(
            large < 3 * small,
            "doubling history and the backlog must not triple claim work: {small} -> {large} VM steps"
        );
    }

    /// Multi-project round-robin anti-starvation: a 5-session backfill in
    /// Project A (`requested_at = 1..=5`) must not starve Project B's newly
    /// ended sessions (`requested_at = 6..=7`), under both advancing wall-clock
    /// `now` and same-microsecond constant `now`.
    #[tokio::test]
    async fn claim_next_round_robins_fairly_across_projects_under_advancing_and_constant_now() {
        for advance_clock in [true, false] {
            let tmp = tempfile::TempDir::new().unwrap();
            let store = Store::open(tmp.path()).unwrap();
            let workspace_id = store
                .writer
                .get_or_create_workspace("default")
                .await
                .unwrap();
            let project_a = store
                .writer
                .get_or_create_project(workspace_id, "project-a", None)
                .await
                .unwrap();
            let project_b = store
                .writer
                .get_or_create_project(workspace_id, "project-b", None)
                .await
                .unwrap();

            let mut a_sessions = Vec::new();
            for req_at in 1..=5 {
                a_sessions
                    .push(enqueue_ended_session_at(&store, workspace_id, project_a, req_at).await);
            }
            let mut b_sessions = Vec::new();
            for req_at in 6..=7 {
                b_sessions
                    .push(enqueue_ended_session_at(&store, workspace_id, project_b, req_at).await);
            }

            let expected = [
                a_sessions[0],
                b_sessions[0],
                a_sessions[1],
                b_sessions[1],
                a_sessions[2],
                a_sessions[3],
                a_sessions[4],
            ];

            let mut claimed = Vec::new();
            let base_now = 1_000_i64;
            for step in 0..expected.len() {
                let now = if advance_clock {
                    base_now + i64::try_from(step).unwrap()
                } else {
                    base_now
                };
                let job = store
                    .writer
                    .claim_session_consolidation(now, 0)
                    .await
                    .unwrap()
                    .expect("expected eligible job");
                claimed.push(job.session_id());
                store
                    .writer
                    .complete_session_consolidation(job)
                    .await
                    .unwrap();
            }
            assert_eq!(
                claimed, expected,
                "advance_clock={advance_clock}: expected fair A1,B1,A2,B2,A3,A4,A5 round-robin"
            );
            assert!(
                store
                    .writer
                    .claim_session_consolidation(base_now + 100, 0)
                    .await
                    .unwrap()
                    .is_none()
            );
        }
    }
}
