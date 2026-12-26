//! What the server measured that a person should know: the list behind
//! `GET /api/v1/assistant/notices` and the assistant's `notices` tool.
//!
//! No model takes part. The notices about the server come from the checks of
//! the health page ([`crate::health::checks`]), so the two never disagree on
//! what is wrong; here they are only narrowed to what is recent. Those about a
//! project come from one query for each kind, over every project.
//!
//! Everything found passes [`shown_to`] on its way out, also when it comes from
//! the cache: a grant that ended a second ago hides its project at once.
//!
//! A notice carries numbers and names, and never the text of a provider's error,
//! which can quote a key or an address. The screen writes its own sentences; the
//! model gets those of [`in_plain_words`].

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use ai_memory_core::{ActorContext, AuthLevel, AuthorizedViewer, OwnerFilter, ProjectId};
use ai_memory_llm::{ProviderHealthSnapshot, ProviderHealthStatus};
use ai_memory_store::distinct_projects::DistinctPairs;
use ai_memory_store::{
    AccessQuestion, DerivedIndexStatus, FailedSummaries, MISSING_EMBEDDINGS_COUNTED,
    MissingEmbeddings, NoticeProject, Overdue, ProjectAccess, ProjectBacklog, ProjectLint,
    ScopeCaller, SessionConsolidationQueue, SharedNameProject, SharedProjectName, StoreResult,
};
use axum::Json;
use axum::extract::{Extension, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use jiff::Timestamp;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::time::Instant;

use super::assistant_operations::{self as operations, Permissions, Side, Weight, which_stays};
use crate::health::{CheckStatus, EmbedderIdentity, HealthSnapshot, ProcessState, checks};
use crate::notices::NoticeSettings;
use crate::state::WebState;

/// Most notices in one answer.
pub(crate) const MAX_NOTICES: usize = 50;
/// How long what was measured for a person is used again.
pub(crate) const KEPT_FOR: Duration = Duration::from_secs(30);
/// Projects without vectors told one by one. With more of them, one notice
/// tells of all.
const PROJECTS_TOLD_APART: usize = 5;

const MINUTE_US: i64 = 60 * 1_000_000;
const HOUR_US: i64 = 60 * MINUTE_US;
const DAY_US: i64 = 24 * HOUR_US;

/// What a notice is about. The order is the one inside a severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum NoticeKind {
    ModelProvider,
    EmbeddingProvider,
    LowDisk,
    FailedSummaries,
    MissingEmbeddings,
    SharedProjectName,
    WaitingMessages,
    SourceUnavailable,
    ReclaimableSpace,
    WaitingHandoffs,
    WaitingProposals,
    LintWarnings,
}

impl NoticeKind {
    const fn name(self) -> &'static str {
        match self {
            Self::ModelProvider => "model_provider",
            Self::EmbeddingProvider => "embedding_provider",
            Self::LowDisk => "low_disk",
            Self::FailedSummaries => "failed_summaries",
            Self::MissingEmbeddings => "missing_embeddings",
            Self::SharedProjectName => "shared_project_name",
            Self::WaitingMessages => "waiting_messages",
            Self::SourceUnavailable => "source_unavailable",
            Self::ReclaimableSpace => "reclaimable_space",
            Self::WaitingHandoffs => "waiting_handoffs",
            Self::WaitingProposals => "waiting_proposals",
            Self::LintWarnings => "lint_warnings",
        }
    }

    /// The same in everyday words, for a sentence.
    const fn what_it_checks(self) -> &'static str {
        match self {
            Self::ModelProvider => "the language model",
            Self::EmbeddingProvider => "the model that lets pages be found by meaning",
            Self::LowDisk => "the free disk space",
            Self::FailedSummaries => "the session summaries",
            Self::MissingEmbeddings => "which pages cannot be found by meaning",
            Self::SharedProjectName => "the names that several projects share",
            Self::WaitingMessages => "the messages nobody read",
            Self::SourceUnavailable => "one of the things it measures",
            Self::ReclaimableSpace => "the space the database could give back",
            Self::WaitingHandoffs => "the handoffs nobody continued",
            Self::WaitingProposals => "the proposed page changes nobody decided on",
            Self::LintWarnings => "the warnings about pages",
        }
    }
}

const ALL_KINDS: [NoticeKind; 12] = [
    NoticeKind::ModelProvider,
    NoticeKind::EmbeddingProvider,
    NoticeKind::LowDisk,
    NoticeKind::FailedSummaries,
    NoticeKind::MissingEmbeddings,
    NoticeKind::SharedProjectName,
    NoticeKind::WaitingMessages,
    NoticeKind::SourceUnavailable,
    NoticeKind::ReclaimableSpace,
    NoticeKind::WaitingHandoffs,
    NoticeKind::WaitingProposals,
    NoticeKind::LintWarnings,
];

/// The most severe first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Severity {
    Error,
    Warning,
    Suggestion,
}

impl From<CheckStatus> for Severity {
    fn from(status: CheckStatus) -> Self {
        match status {
            CheckStatus::Error => Self::Error,
            CheckStatus::Warn => Self::Warning,
        }
    }
}

/// An operation of the catalog that resolves the notice, with its arguments.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Remedy {
    pub(crate) id: &'static str,
    pub(crate) arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct Notice {
    /// The same while the problem is the same: see [`notice_id`].
    pub(crate) id: String,
    pub(crate) kind: NoticeKind,
    pub(crate) severity: Severity,
    pub(crate) count: u64,
    pub(crate) since: Option<String>,
    pub(crate) workspace: Option<String>,
    pub(crate) project: Option<String>,
    pub(crate) operation: Option<Remedy>,
    pub(crate) params: Value,
}

impl Notice {
    fn new(kind: NoticeKind, severity: Severity, count: u64, problem: &[&[u8]]) -> Self {
        Self {
            id: notice_id(kind, problem),
            kind,
            severity,
            count,
            since: None,
            workspace: None,
            project: None,
            operation: None,
            params: json!({}),
        }
    }

    fn of(mut self, project: &NoticeProject) -> Self {
        self.workspace = Some(project.workspace.clone());
        self.project = Some(project.project.clone());
        self
    }

    fn since(mut self, at_us: Option<i64>) -> Self {
        self.since = at_us.and_then(shown_time);
        self
    }

    fn with(mut self, params: Value) -> Self {
        self.params = params;
        self
    }

    fn resolved_by(mut self, id: &'static str, arguments: Value) -> Self {
        self.operation = Some(Remedy { id, arguments });
        self
    }
}

/// The id of a problem, from what makes it that one and not another of its
/// kind. It never comes from what a project is called now, so a rename keeps it,
/// and never from the count or from the things that are left, so solving part of
/// the problem keeps it too.
fn notice_id(kind: NoticeKind, problem: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for part in problem {
        // The length keeps two lists of parts from reading as the same bytes.
        hash.update((part.len() as u64).to_be_bytes());
        hash.update(part);
    }
    let digest: String = hash.finalize()[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("{}-{digest}", kind.name())
}

fn shown_time(at_us: i64) -> Option<String> {
    Timestamp::from_microsecond(at_us)
        .ok()
        .map(|at| at.to_string())
}

/// Who a list is for.
#[derive(Debug, Clone)]
pub(crate) struct Reader {
    pub(crate) caller: ScopeCaller,
    /// Whose handoffs they may list.
    pub(crate) owner: OwnerFilter,
    pub(crate) permissions: Permissions,
}

impl Reader {
    fn is_admin(&self) -> bool {
        self.permissions.allows(ai_memory_core::Capability::Admin)
    }
}

/// One thing measured, before it is known whether the person may see it.
#[derive(Debug, Clone)]
enum Found {
    /// About the server: for administrators.
    Server(Notice),
    /// A query that failed, with nothing about any project.
    Source(Notice),
    Project {
        notice: Notice,
        about: (ai_memory_core::WorkspaceId, ProjectId),
        need: ProjectAccess,
    },
    /// Told only with the projects the person may read, so it is written later.
    SharedName(SharedProjectName),
    /// For administrators, and written later: how many projects there are says
    /// whether they are told apart.
    MissingEmbeddings {
        projects: Vec<MissingEmbeddings>,
        severity: Severity,
        /// The embedder whose vectors are missing.
        embedder: String,
    },
}

impl Found {
    fn questions(&self) -> Vec<AccessQuestion> {
        match self {
            Self::Server(_) | Self::Source(_) => Vec::new(),
            Self::Project { about, need, .. } => vec![(about.0, about.1, *need)],
            Self::SharedName(shared) => {
                let namesakes = shared.projects.iter();
                namesakes.map(|one| read_of(&one.project)).collect()
            }
            Self::MissingEmbeddings { projects, .. } => {
                projects.iter().map(|one| read_of(&one.project)).collect()
            }
        }
    }
}

fn read_of(project: &NoticeProject) -> AccessQuestion {
    (
        project.workspace_id,
        project.project_id,
        ProjectAccess::Read,
    )
}

/// Who asks, their owner filter, and whether they are an administrator: what
/// changes the measure.
type PersonKey = (String, String, bool);
type Kept = Arc<tokio::sync::Mutex<Option<(Instant, Arc<Vec<Found>>)>>>;

/// What was measured for each person in the last [`KEPT_FOR`]. Two calls of one
/// person at the same time measure once: the second waits for the first.
#[derive(Clone, Default)]
pub(crate) struct NoticeCache(Arc<Mutex<HashMap<PersonKey, Kept>>>);

impl NoticeCache {
    async fn measured(&self, state: &WebState, reader: &Reader) -> Arc<Vec<Found>> {
        let key = (
            format!("{:?}", reader.caller),
            format!("{:?}", reader.owner),
            reader.is_admin(),
        );
        let place = {
            let mut people = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            // One that a call holds stays: it is being filled or waited for.
            people.retain(|_, kept| {
                Arc::strong_count(kept) > 1
                    || kept
                        .try_lock()
                        .is_ok_and(|kept| kept.as_ref().is_some_and(is_fresh))
            });
            Arc::clone(people.entry(key).or_default())
        };
        let mut kept = place.lock().await;
        if let Some(entry) = kept.as_ref().filter(|entry| is_fresh(entry)) {
            return Arc::clone(&entry.1);
        }
        let found = Arc::new(measure(state, reader).await);
        *kept = Some((Instant::now(), Arc::clone(&found)));
        found
    }
}

fn is_fresh(entry: &(Instant, Arc<Vec<Found>>)) -> bool {
    entry.0.elapsed() < KEPT_FOR
}

/// The notices of one answer.
#[derive(Debug, Serialize)]
pub(crate) struct NoticeList {
    pub(crate) notices: Vec<Notice>,
    /// How many more there are.
    pub(crate) more: usize,
}

/// At most [`MAX_NOTICES`] of [`every_notice`].
async fn notices_for(
    state: &WebState,
    reader: &Reader,
    only: Option<&[ProjectId]>,
) -> StoreResult<NoticeList> {
    let mut notices = every_notice(state, reader, only).await?;
    let more = notices.len().saturating_sub(MAX_NOTICES);
    notices.truncate(MAX_NOTICES);
    Ok(NoticeList { notices, more })
}

/// The notices `reader` may see, the most severe first. With `only`, those of
/// these projects and those of no project.
pub(crate) async fn every_notice(
    state: &WebState,
    reader: &Reader,
    only: Option<&[ProjectId]>,
) -> StoreResult<Vec<Notice>> {
    if !state.notice_settings.enabled {
        return Ok(Vec::new());
    }
    let found = state.notices.measured(state, reader).await;
    let mut notices = shown_to(state, reader, &found, only).await?;
    notices.sort_by(|a, b| {
        (a.severity, a.kind)
            .cmp(&(b.severity, b.kind))
            // The oldest first, and those of unknown age last.
            .then_with(|| (a.since.is_none(), &a.since).cmp(&(b.since.is_none(), &b.since)))
            .then_with(|| a.id.cmp(&b.id))
    });
    Ok(notices)
}

/// What of `found` the person may see now. Every notice leaves through here.
async fn shown_to(
    state: &WebState,
    reader: &Reader,
    found: &[Found],
    only: Option<&[ProjectId]>,
) -> StoreResult<Vec<Notice>> {
    let wanted = |project: &ProjectId| only.is_none_or(|only| only.contains(project));
    let questions: HashSet<AccessQuestion> = found.iter().flat_map(Found::questions).collect();
    let admitted = state
        .reader
        .projects_admitting(reader.caller, questions)
        .await?;
    // Read on every answer and never kept with what was measured, so a decision
    // counts from the next one on.
    let shares_a_name = found.iter().any(|one| matches!(one, Found::SharedName(_)));
    let distinct = match &state.distinct_projects {
        Some(distinct) if shares_a_name => distinct.pairs().await,
        _ => DistinctPairs::default(),
    };
    let mut shown = Vec::new();
    let mut named = HashSet::new();
    for one in found {
        let notice = match one {
            Found::Server(notice) if reader.is_admin() => notice.clone(),
            Found::Server(_) => continue,
            Found::Source(notice) => notice.clone(),
            Found::Project {
                notice,
                about,
                need,
            } => {
                if !wanted(&about.1) || !admitted.contains(&(about.0, about.1, *need)) {
                    continue;
                }
                notice.clone()
            }
            Found::SharedName(shared) => {
                let visible: Vec<&SharedNameProject> = shared
                    .projects
                    .iter()
                    .filter(|namesake| admitted.contains(&read_of(&namesake.project)))
                    .collect();
                // With one left, the name leads to a single project as far as
                // this person can know.
                if visible.len() < 2 || !visible.iter().any(|one| wanted(&one.project.project_id)) {
                    continue;
                }
                // Two names of the same projects are one problem. Which projects
                // they are is only known here: another name may differ by one
                // that this person may not read.
                let same: Vec<ProjectId> =
                    visible.iter().map(|one| one.project.project_id).collect();
                if distinct.all_distinct(visible[0].project.workspace_id, &same) {
                    continue;
                }
                if !named.insert(same) {
                    continue;
                }
                shared_name_notice(&shared.name, &visible)
            }
            Found::MissingEmbeddings { .. } if !reader.is_admin() => continue,
            Found::MissingEmbeddings {
                projects,
                severity,
                embedder,
            } => {
                let visible: Vec<&MissingEmbeddings> = projects
                    .iter()
                    .filter(|one| wanted(&one.project.project_id))
                    .filter(|one| admitted.contains(&read_of(&one.project)))
                    .collect();
                shown.extend(missing_notices(&visible, *severity, embedder));
                continue;
            }
        };
        shown.push(notice);
    }
    for notice in &mut shown {
        let may_run = |remedy: &Remedy| {
            operations::find(remedy.id)
                .is_some_and(|operation| reader.permissions.allows(operation.permission))
        };
        notice.operation = notice.operation.take().filter(may_run);
    }
    Ok(shown)
}

/// One notice for each project, or one for all when they are many: `embed` runs
/// on a single project, so that one has no operation.
fn missing_notices(
    projects: &[&MissingEmbeddings],
    severity: Severity,
    embedder: &str,
) -> Vec<Notice> {
    let kind = NoticeKind::MissingEmbeddings;
    let stopped = |one: &&MissingEmbeddings| one.pages >= MISSING_EMBEDDINGS_COUNTED;
    let params = |projects: &[&MissingEmbeddings]| {
        json!({
            "projects": projects.len(),
            "failed": projects.iter().map(|one| one.failed).sum::<u64>(),
            "at_least": projects.iter().any(stopped),
        })
    };
    if projects.len() > PROJECTS_TOLD_APART {
        let pages = projects.iter().map(|one| one.pages).sum();
        let problem = [embedder.as_bytes()];
        return vec![Notice::new(kind, severity, pages, &problem).with(params(projects))];
    }
    projects
        .iter()
        .map(|one| {
            let project = &one.project;
            let problem: [&[u8]; 2] = [embedder.as_bytes(), project.project_id.as_bytes()];
            let notice = Notice::new(kind, severity, one.pages, &problem)
                .of(project)
                .with(params(&[*one]));
            // The operation takes the project by name.
            if one.by_name {
                notice.resolved_by(
                    "embed",
                    json!({ "workspace": project.workspace, "project": project.project }),
                )
            } else {
                notice
            }
        })
        .collect()
}

fn shared_name_notice(name: &str, namesakes: &[&SharedNameProject]) -> Notice {
    let workspace_id = namesakes[0].project.workspace_id;
    // The name is the problem: it stays the same when one of three projects is
    // merged into another.
    let problem: [&[u8]; 2] = [workspace_id.as_bytes(), name.as_bytes()];
    let names: Vec<&str> = namesakes
        .iter()
        .map(|one| one.project.project.as_str())
        .collect();
    let ids: Vec<ProjectId> = namesakes.iter().map(|one| one.project.project_id).collect();
    let mut notice = Notice::new(
        NoticeKind::SharedProjectName,
        Severity::Warning,
        namesakes.len() as u64,
        &problem,
    )
    .with(json!({ "name": name, "projects": names, "project_ids": ids }));
    let workspace = &namesakes[0].project.workspace;
    notice.workspace = Some(workspace.clone());
    match merge_of(namesakes) {
        Some((from, into)) => notice.resolved_by(
            "merge_project",
            json!({
                "workspace": workspace,
                "from": from.project.project_id.to_string(),
                "into": into.project.project_id.to_string(),
            }),
        ),
        None => notice,
    }
}

/// Which of two namesakes goes away and which stays, by [`which_stays`].
fn merge_of<'a>(
    namesakes: &[&'a SharedNameProject],
) -> Option<(&'a SharedNameProject, &'a SharedNameProject)> {
    let [one, other] = namesakes else {
        return None;
    };
    let weight = |of: &SharedNameProject| Weight {
        has_identity: of.has_identity,
        pages: of.pages,
    };
    Some(match which_stays(weight(one), weight(other))?.0 {
        Side::One => (other, one),
        Side::Other => (one, other),
    })
}

/// Ask every source at once. One that fails becomes a notice of its own and
/// costs no other.
async fn measure(state: &WebState, reader: &Reader) -> Vec<Found> {
    let limits = &state.notice_settings;
    let now_us = Timestamp::now().as_microsecond();
    let after = |days: u32| Overdue {
        now_us,
        after_us: i64::from(days) * DAY_US,
    };
    let store = &state.reader;
    let unanswered = after(limits.unanswered_days);
    let (server, names, proposals, lint, messages, handoffs) = tokio::join!(
        async {
            if reader.is_admin() {
                measure_server(state, now_us).await
            } else {
                Vec::new()
            }
        },
        store.shared_project_names(),
        store.waiting_proposals(after(limits.pending_proposal_days)),
        store.projects_with_lint_warnings(),
        store.waiting_messages(unanswered),
        store.waiting_handoffs(unanswered, &reader.owner),
    );
    let mut found = server;
    add(
        &mut found,
        NoticeKind::SharedProjectName,
        names,
        Found::SharedName,
    );
    let mut waiting = |kind, severity, need, days, rows| {
        add(&mut found, kind, rows, |row| {
            backlog_notice(kind, severity, need, days, &row)
        });
    };
    waiting(
        NoticeKind::WaitingProposals,
        Severity::Suggestion,
        ProjectAccess::Write,
        limits.pending_proposal_days,
        proposals,
    );
    waiting(
        NoticeKind::WaitingMessages,
        Severity::Warning,
        ProjectAccess::Read,
        limits.unanswered_days,
        messages,
    );
    waiting(
        NoticeKind::WaitingHandoffs,
        Severity::Suggestion,
        ProjectAccess::Read,
        limits.unanswered_days,
        handoffs,
    );
    add(&mut found, NoticeKind::LintWarnings, lint, |row| {
        lint_notice(&row)
    });
    found
}

fn add<T>(
    found: &mut Vec<Found>,
    kind: NoticeKind,
    rows: StoreResult<Vec<T>>,
    notice: impl FnMut(T) -> Found,
) {
    match rows {
        Ok(rows) => found.extend(rows.into_iter().map(notice)),
        Err(error) => {
            tracing::warn!(%error, source = kind.name(), "a source of notices failed");
            found.push(Found::Source(unavailable(kind)));
        }
    }
}

fn unavailable(source: NoticeKind) -> Notice {
    Notice::new(
        NoticeKind::SourceUnavailable,
        Severity::Warning,
        1,
        &[source.name().as_bytes()],
    )
    .with(json!({ "source": source.name() }))
}

/// The last one that was ever late tells a backlog from the next. It is the same
/// after that one is solved: only another that becomes late makes a new problem.
fn backlog_notice(
    kind: NoticeKind,
    severity: Severity,
    need: ProjectAccess,
    days: u32,
    row: &ProjectBacklog,
) -> Found {
    let project = &row.project;
    let last = row.last_late_us.to_be_bytes();
    let problem: [&[u8]; 2] = [project.project_id.as_bytes(), &last];
    Found::Project {
        notice: Notice::new(kind, severity, row.count, &problem)
            .of(project)
            .since(Some(row.oldest_at_us))
            .with(json!({ "days": days })),
        about: (project.workspace_id, project.project_id),
        need,
    }
}

/// A report is written again by each run, with fewer warnings when some were
/// solved, and names only the first pages. So what is wrong with the project is
/// one problem, whatever the warnings are.
fn lint_notice(row: &ProjectLint) -> Found {
    let (project, report) = (&row.project, &row.report);
    let problem: [&[u8]; 1] = [project.project_id.as_bytes()];
    Found::Project {
        notice: Notice::new(
            NoticeKind::LintWarnings,
            Severity::Suggestion,
            report.warnings,
            &problem,
        )
        .of(project)
        .with(json!({
            "findings": report.findings,
            "report_path": report.report_path,
            "reported_at": report.updated_at,
        })),
        about: (project.workspace_id, project.project_id),
        need: ProjectAccess::Write,
    }
}

async fn measure_server(state: &WebState, now_us: i64) -> Vec<Found> {
    let limits = &state.notice_settings;
    let since_us = now_us - i64::from(limits.failed_summary_days) * DAY_US;
    let embedder = state.recall.embedder.as_deref().map(|embedder| {
        (
            embedder.provider().to_owned(),
            embedder.model_identity(),
            embedder.dim(),
        )
    });
    let store = &state.reader;
    let (summaries, missing, storage) = tokio::join!(
        store.failed_summaries_since(since_us),
        async {
            match embedder.clone() {
                Some(identity) => store.missing_embeddings(identity, now_us - HOUR_US).await,
                None => Ok(Vec::new()),
            }
        },
        store.storage_status(),
    );
    let mut found = Vec::new();
    let mut unread = |kind: NoticeKind, error: ai_memory_store::StoreError| {
        tracing::warn!(%error, source = kind.name(), "a source of notices failed");
        found.push(Found::Server(unavailable(kind)));
    };
    let summaries = summaries.unwrap_or_else(|error| {
        unread(NoticeKind::FailedSummaries, error);
        FailedSummaries::default()
    });
    let missing = missing.unwrap_or_else(|error| {
        unread(NoticeKind::MissingEmbeddings, error);
        Vec::new()
    });
    match store.disk_space() {
        Ok(disk) => found.extend(low_disk_notice(limits, disk).map(Found::Server)),
        Err(error) => unread(NoticeKind::LowDisk, error),
    }
    let sources = state.health.as_ref();
    let mut providers = sources
        .map(|sources| sources.providers.snapshot())
        .unwrap_or_default();
    keep_recent_errors(
        &mut providers,
        now_us - i64::from(limits.provider_error_minutes) * MINUTE_US,
    );
    let started_ms = sources.map_or(0, |sources| {
        i64::try_from(sources.ingest.snapshot().started_ms).unwrap_or_default()
    });
    // The counters, the write queue and the spool are left at rest: they tell
    // of a busy moment, not of a problem to act on.
    let snapshot = HealthSnapshot {
        ingest: ai_memory_core::IngestMetrics::default().snapshot(),
        providers,
        process: ProcessState::default(),
        derived: DerivedIndexStatus {
            latest_pages_missing_embeddings: missing.iter().map(|one| one.pages).sum(),
            ..DerivedIndexStatus::default()
        },
        storage: storage
            .inspect_err(|error| tracing::warn!(%error, "a source of notices failed"))
            .ok(),
        consolidation: SessionConsolidationQueue {
            failed: summaries.count,
            ..SessionConsolidationQueue::default()
        },
        embedder: embedder.map(|(provider, model, dim)| EmbedderIdentity {
            provider,
            model,
            dim,
        }),
    };
    found.extend(told_by_checks(
        limits, &snapshot, &summaries, &missing, started_ms,
    ));
    found
}

/// The notices of what the health checks report of `snapshot`.
fn told_by_checks(
    limits: &NoticeSettings,
    snapshot: &HealthSnapshot,
    summaries: &FailedSummaries,
    missing: &[MissingEmbeddings],
    started_ms: i64,
) -> Vec<Found> {
    let mut found = Vec::new();
    let mut tasks_told = false;
    for check in checks(snapshot) {
        let severity = Severity::from(check.status);
        match check.id {
            "llm_provider" => found.push(Found::Server(role_notice(
                NoticeKind::ModelProvider,
                severity,
                &snapshot.providers.llm,
                started_ms,
            ))),
            "embedding_provider" => found.push(Found::Server(role_notice(
                NoticeKind::EmbeddingProvider,
                severity,
                &snapshot.providers.embedding,
                started_ms,
            ))),
            // One check for each task, and none says which.
            "llm_task_provider" if !std::mem::replace(&mut tasks_told, true) => {
                found.extend(
                    task_notices(severity, &snapshot.providers, started_ms).map(Found::Server),
                );
            }
            "missing_vectors" => {
                let identity = snapshot.embedder.as_ref();
                found.push(Found::MissingEmbeddings {
                    projects: missing.to_vec(),
                    severity,
                    embedder: identity.map_or_else(String::new, |embedder| {
                        format!("{}/{}/{}", embedder.provider, embedder.model, embedder.dim)
                    }),
                });
            }
            "storage_reclaim" => {
                let storage = snapshot.storage.unwrap_or_default();
                found.push(Found::Server(
                    Notice::new(NoticeKind::ReclaimableSpace, Severity::Suggestion, 1, &[])
                        .with(json!({
                            "reclaimable_bytes": storage.reclaimable_bytes,
                            "database_bytes": storage.database_bytes,
                        }))
                        .resolved_by("compact", json!({})),
                ));
            }
            "storage_unreadable" => {
                found.push(Found::Server(unavailable(NoticeKind::ReclaimableSpace)));
            }
            "consolidation_failed" => {
                let last = summaries.last_try_us.unwrap_or_default().to_be_bytes();
                found.push(Found::Server(
                    Notice::new(
                        NoticeKind::FailedSummaries,
                        severity,
                        summaries.count,
                        &[&last],
                    )
                    .since(summaries.oldest_at_us)
                    .with(json!({
                        "days": limits.failed_summary_days,
                        "last_failed_at": summaries.newest_at_us.and_then(shown_time),
                    })),
                ));
            }
            _ => {}
        }
    }
    found
}

fn low_disk_notice(limits: &NoticeSettings, disk: ai_memory_store::DiskSpace) -> Option<Notice> {
    let few_bytes = disk.free_bytes < limits.min_free_disk_bytes;
    let small_share = u128::from(disk.free_bytes) * 100
        < u128::from(disk.total_bytes) * u128::from(limits.min_free_disk_percent);
    // A small share of a large disk still has room for a long while.
    let small_share = small_share && disk.free_bytes < limits.warn_free_disk_bytes;
    let severity = match (few_bytes, small_share) {
        (true, _) => Severity::Error,
        (false, true) => Severity::Warning,
        (false, false) => return None,
    };
    Some(
        Notice::new(NoticeKind::LowDisk, severity, 1, &[]).with(json!({
            "free_bytes": disk.free_bytes,
            "total_bytes": disk.total_bytes,
        })),
    )
}

/// Leave in error only the providers whose last call failed at or after
/// `since_us`, for the health checks to report.
fn keep_recent_errors(providers: &mut ProviderHealthSnapshot, since_us: i64) {
    let recent = |failed: Option<Timestamp>, worked: Option<Timestamp>| {
        failed.is_some_and(|failed| {
            failed.as_microsecond() >= since_us && worked.is_none_or(|worked| worked <= failed)
        })
    };
    for role in [&mut providers.llm, &mut providers.embedding] {
        if role.status == ProviderHealthStatus::Error
            && !recent(role.last_error_at, role.last_success_at)
        {
            role.status = ProviderHealthStatus::Ok;
        }
    }
    let workloads = &providers.llm_workloads;
    for chain in &mut providers.llm_task_chains {
        let calls = workloads.iter().find(|calls| calls.workload == chain.task);
        if chain.status == ProviderHealthStatus::Error
            && !calls.is_some_and(|calls| recent(calls.last_error_at, calls.last_success_at))
        {
            chain.status = ProviderHealthStatus::Ok;
        }
    }
}

/// What tells an outage from the next one: the last call that worked before it,
/// or the start of the server when none did.
fn outage(worked: Option<Timestamp>, started_ms: i64) -> [u8; 8] {
    worked
        .map_or(started_ms.saturating_mul(1_000), Timestamp::as_microsecond)
        .to_be_bytes()
}

fn role_notice(
    kind: NoticeKind,
    severity: Severity,
    role: &ai_memory_llm::ProviderRoleHealthSnapshot,
    started_ms: i64,
) -> Notice {
    let provider = role.provider.as_deref().unwrap_or_default();
    let model = role.model.as_deref().unwrap_or_default();
    let outage = outage(role.last_success_at, started_ms);
    let problem = [provider.as_bytes(), model.as_bytes(), &outage];
    Notice::new(kind, severity, 1, &problem).with(json!({
        "provider": role.provider,
        "model": role.model,
        "http_status": role.last_error_status,
        "last_error_at": role.last_error_at.map(|at| at.to_string()),
    }))
}

fn task_notices(
    severity: Severity,
    providers: &ProviderHealthSnapshot,
    started_ms: i64,
) -> impl Iterator<Item = Notice> + '_ {
    let failing = |chain: &&ai_memory_llm::LlmTaskChainHealthSnapshot| {
        chain.status == ProviderHealthStatus::Error
    };
    providers
        .llm_task_chains
        .iter()
        .filter(failing)
        .map(move |chain| {
            let mut calls = providers.llm_workloads.iter();
            let calls = calls.find(|calls| calls.workload == chain.task);
            let task = chain.task.config_key();
            let outage = outage(calls.and_then(|calls| calls.last_success_at), started_ms);
            let problem = [
                chain.provider.as_bytes(),
                chain.model.as_bytes(),
                &outage,
                task.as_bytes(),
            ];
            Notice::new(NoticeKind::ModelProvider, severity, 1, &problem).with(json!({
                "provider": chain.provider,
                "model": chain.model,
                "http_status": calls.and_then(|calls| calls.last_error_status),
                "last_error_at": calls.and_then(|calls| calls.last_error_at).map(|at| at.to_string()),
                "task": task,
            }))
        })
}

/// A name written by someone else, as a quoted text on one line.
pub(super) fn quoted(name: &str) -> String {
    Value::from(super::assistant::one_line(name)).to_string()
}

fn counted(count: u64, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

#[allow(clippy::cast_precision_loss)]
fn readable_bytes(bytes: u64) -> String {
    match bytes as f64 / 1e9 {
        gigabytes if gigabytes >= 1.0 => format!("{gigabytes:.1} GB"),
        gigabytes => format!("{:.0} MB", gigabytes * 1e3),
    }
}

/// One notice as the model gets it: a common word for how much it matters, one
/// sentence, and the call that prepares the operation. An id is only ever inside
/// that call, and no name of a kind, a severity or a parameter is anywhere.
pub(crate) fn in_plain_words(notice: &Notice) -> String {
    let weight = match notice.severity {
        Severity::Error => "urgent",
        Severity::Warning => "attention",
        Severity::Suggestion => "suggestion",
    };
    let mut line = format!("- {weight}: {}", sentence(notice));
    if let Some(remedy) = &notice.operation {
        line.push_str(&fix(remedy));
    }
    line
}

/// What the model is told to do with a [`fix`]. Not in the JSON of each one: an
/// example there would be copied with it.
pub(super) const PROPOSE_A_FIX: &str = "to propose a `Fix`, call `propose_operation` with it as \
         it is, and add `summary`: one sentence with the reason, in the language of the person";

/// The end of a line for the model: the call that prepares an operation, ready
/// to copy.
pub(super) fn fix(Remedy { id, arguments }: &Remedy) -> String {
    // The fence around the result escapes these three as markup, which would
    // change a name in the call. Written like this it leaves them alone, and
    // they read back as they were.
    let call = json!({ "operation": id, "params": arguments })
        .to_string()
        .replace('&', "\\u0026")
        .replace('<', "\\u003c")
        .replace('>', "\\u003e");
    format!(" Fix: {call}")
}

fn sentence(notice: &Notice) -> String {
    let params = &notice.params;
    let text = |name: &str| params[name].as_str().unwrap_or_default();
    let number = |name: &str| params[name].as_u64().unwrap_or_default();
    let place = format!(
        "the project {} of the workspace {}",
        quoted(notice.project.as_deref().unwrap_or_default()),
        quoted(notice.workspace.as_deref().unwrap_or_default()),
    );
    let failed_call = |what: &str| {
        let code = match params["http_status"].as_u64() {
            Some(code) => format!(" with the error code {code}"),
            None => String::new(),
        };
        format!(
            "{what}, {} of {}, failed on its last call{code}.",
            quoted(text("model")),
            quoted(text("provider")),
        )
    };
    let waited = |one: &str, many: &str, how: &str| {
        let days = counted(number("days"), "day", "days");
        let things = counted(notice.count, one, many);
        format!("In {place}, {things} waited more than {days} {how}.")
    };
    match notice.kind {
        NoticeKind::ModelProvider => match text("task") {
            "" => failed_call("The language model of the server"),
            task => failed_call(&format!(
                "The language model the server uses for {}",
                quoted(&task.replace('_', " "))
            )),
        },
        NoticeKind::EmbeddingProvider => {
            failed_call("The model that lets pages be found by meaning")
        }
        NoticeKind::LowDisk => format!(
            "The disk of the server is almost full: {} free of {}.",
            readable_bytes(number("free_bytes")),
            readable_bytes(number("total_bytes")),
        ),
        NoticeKind::FailedSummaries => format!(
            "{} failed in the last {} without a replacement yet.",
            counted(notice.count, "session summary", "session summaries"),
            counted(number("days"), "day", "days"),
        ),
        NoticeKind::MissingEmbeddings => {
            let place = match notice.project {
                Some(_) => place,
                None => counted(number("projects"), "project", "projects"),
            };
            let at_least = match params["at_least"].as_bool() {
                Some(true) => "at least ",
                _ => "",
            };
            let failed = match number("failed") {
                0 => String::new(),
                failed => format!(
                    " The last try failed for {}.",
                    counted(failed, "page", "pages")
                ),
            };
            format!(
                "In {place}, {at_least}{} cannot be found by meaning yet, only by exact words.\
                 {failed}",
                counted(notice.count, "page", "pages"),
            )
        }
        NoticeKind::SharedProjectName => {
            let names = params["projects"].as_array().into_iter().flatten();
            let names: Vec<String> = names.filter_map(Value::as_str).map(quoted).collect();
            format!(
                "In the workspace {}, the name {} leads to {} projects ({}), so the server \
                 cannot tell which one is meant.",
                quoted(notice.workspace.as_deref().unwrap_or_default()),
                quoted(text("name")),
                notice.count,
                names.join(", "),
            )
        }
        NoticeKind::WaitingMessages => {
            waited("message", "messages", "without being read by any session")
        }
        NoticeKind::WaitingHandoffs => waited(
            "handoff",
            "handoffs",
            "for a session to continue the work described",
        ),
        NoticeKind::WaitingProposals => waited(
            "proposed page change",
            "proposed page changes",
            "for someone to approve or reject",
        ),
        NoticeKind::SourceUnavailable => {
            let checks = ALL_KINDS.iter().find(|kind| kind.name() == text("source"));
            format!(
                "The server could not check {} this time, so nothing is known about that.",
                checks.map_or("one of the things it measures", |kind| kind
                    .what_it_checks()),
            )
        }
        NoticeKind::ReclaimableSpace => format!(
            "The database takes {} of disk and {} of it is empty space that can be given back.",
            readable_bytes(number("database_bytes")),
            readable_bytes(number("reclaimable_bytes")),
        ),
        NoticeKind::LintWarnings => format!(
            "The last review of the pages of {place} left {} to look at, listed in its page {}.",
            counted(notice.count, "warning", "warnings"),
            quoted(text("report_path")),
        ),
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct NoticesQuery {
    workspace: Option<String>,
    project: Option<String>,
}

/// `GET /api/v1/assistant/notices` — what the person should know, the most
/// severe first.
pub(super) async fn notices_handler(
    State(state): State<Arc<WebState>>,
    auth: Option<Extension<AuthLevel>>,
    viewer: Option<Extension<AuthorizedViewer>>,
    actor: Option<Extension<ActorContext>>,
    Query(query): Query<NoticesQuery>,
) -> Result<Response, Response> {
    let caller = super::caller_from_auth(auth, viewer);
    let level = auth.map(|Extension(level)| level);
    let permissions = Permissions::of(&state, level)
        .await
        .map_err(|refused| *refused)?;
    let given = |name: &Option<String>| {
        let name = name.as_deref().map(str::trim).unwrap_or_default();
        (!name.is_empty()).then(|| name.to_owned())
    };
    let only = match (given(&query.workspace), given(&query.project)) {
        (None, None) => None,
        (Some(workspace), Some(project)) => {
            let ids = super::api::lookup_project(&state, &workspace, &project, caller).await?;
            Some([ids.1])
        }
        _ => {
            return Err(super::api::json_error(
                StatusCode::BAD_REQUEST,
                "workspace and project must be provided together",
            ));
        }
    };
    let reader = Reader {
        caller,
        owner: super::api::owner_filter_for(actor),
        permissions,
    };
    let list = notices_for(
        &state,
        &reader,
        only.as_ref().map(<[ProjectId; 1]>::as_slice),
    )
    .await
    .map_err(|error| {
        tracing::error!(%error, "the notices could not be authorized");
        super::api::json_error(StatusCode::INTERNAL_SERVER_ERROR, "internal server error")
    })?;
    Ok(super::api::with_no_store(Json(list).into_response()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai_memory_llm::{LlmTaskChainHealthSnapshot, LlmWorkload, LlmWorkloadHealthSnapshot};

    const NOW_US: i64 = 1_800_000_000_000_000;

    fn minutes_ago(minutes: i64) -> Option<Timestamp> {
        Timestamp::from_microsecond(NOW_US - minutes * MINUTE_US).ok()
    }

    /// Whether the model, the embedder and one task are still in error after the
    /// window of 15 minutes, for calls that failed and worked at these times.
    fn errors_left(failed: Option<Timestamp>, worked: Option<Timestamp>) -> [bool; 3] {
        let task = LlmWorkload::ALL[0];
        let mut providers = ProviderHealthSnapshot::default();
        for role in [&mut providers.llm, &mut providers.embedding] {
            role.status = ProviderHealthStatus::Error;
            role.last_error_at = failed;
            role.last_success_at = worked;
        }
        providers.llm_task_chains = vec![LlmTaskChainHealthSnapshot {
            task,
            provider: "p".into(),
            model: "m".into(),
            status: ProviderHealthStatus::Error,
            candidates: Vec::new(),
        }];
        providers.llm_workloads = vec![LlmWorkloadHealthSnapshot {
            workload: task,
            calls: 1,
            successes: 0,
            errors: 1,
            latency_total_us: 0,
            latency_max_us: 0,
            latency_p50_upper_us: None,
            latency_p95_upper_us: None,
            estimated_input_tokens: 0,
            estimated_output_tokens: 0,
            reported_input_tokens: 0,
            reported_output_tokens: 0,
            usage_reported_calls: 0,
            status: ProviderHealthStatus::Error,
            last_call_at: failed,
            last_success_at: worked,
            last_error_at: failed,
            last_error_class: None,
            last_error_status: Some(503),
        }];
        keep_recent_errors(&mut providers, NOW_US - 15 * MINUTE_US);
        [
            providers.llm.status,
            providers.embedding.status,
            providers.llm_task_chains[0].status,
        ]
        .map(|status| status == ProviderHealthStatus::Error)
    }

    /// The kinds and severities told of `snapshot`, with their parameters.
    fn told(snapshot: &HealthSnapshot) -> Vec<Notice> {
        let limits = NoticeSettings::default();
        let found = told_by_checks(&limits, snapshot, &FailedSummaries::default(), &[], 1);
        let notices = found.into_iter().map(|one| match one {
            Found::Server(notice) => notice,
            other => panic!("not of the server: {other:?}"),
        });
        notices.collect()
    }

    fn at_rest() -> HealthSnapshot {
        HealthSnapshot {
            ingest: ai_memory_core::IngestMetrics::default().snapshot(),
            providers: ProviderHealthSnapshot::default(),
            process: ProcessState::default(),
            derived: DerivedIndexStatus::default(),
            storage: Some(ai_memory_store::StorageStatus::default()),
            consolidation: SessionConsolidationQueue::default(),
            embedder: None,
        }
    }

    #[test]
    fn space_that_cannot_be_read_is_told_and_not_passed_over() {
        assert_eq!(told(&at_rest()), []);
        let unread = told(&HealthSnapshot {
            storage: None,
            ..at_rest()
        });
        assert_eq!(unread.len(), 1, "{unread:?}");
        assert_eq!(unread[0].kind, NoticeKind::SourceUnavailable);
        assert_eq!(unread[0].params, json!({ "source": "reclaimable_space" }));
    }

    #[test]
    fn each_task_whose_provider_fails_is_told_apart() {
        let mut snapshot = at_rest();
        let chain = |task, status| LlmTaskChainHealthSnapshot {
            task,
            provider: "p".into(),
            model: "m".into(),
            status,
            candidates: Vec::new(),
        };
        let tasks = LlmWorkload::ALL;
        snapshot.providers.llm_task_chains = vec![
            chain(tasks[0], ProviderHealthStatus::Error),
            chain(tasks[1], ProviderHealthStatus::Ok),
            chain(tasks[2], ProviderHealthStatus::Error),
        ];
        let notices = told(&snapshot);
        let named: Vec<&Value> = notices.iter().map(|one| &one.params["task"]).collect();
        assert_eq!(named, [tasks[0].config_key(), tasks[2].config_key()]);
        assert_ne!(notices[0].id, notices[1].id);
        assert!(in_plain_words(&notices[0]).contains("failed on its last call"));
    }

    #[test]
    fn a_provider_error_counts_for_fifteen_minutes_and_until_a_call_works() {
        assert_eq!(errors_left(minutes_ago(14), None), [true; 3]);
        assert_eq!(errors_left(minutes_ago(14), minutes_ago(20)), [true; 3]);
        assert_eq!(errors_left(minutes_ago(16), None), [false; 3]);
        assert_eq!(errors_left(minutes_ago(14), minutes_ago(13)), [false; 3]);
        assert_eq!(errors_left(None, None), [false; 3]);
    }

    /// One outage keeps its id while calls go on failing; the next has another.
    #[test]
    fn an_outage_is_told_from_the_next_by_the_last_call_that_worked() {
        let id = |failed, worked, started_ms| {
            let role = ai_memory_llm::ProviderRoleHealthSnapshot {
                last_error_at: failed,
                last_success_at: worked,
                ..Default::default()
            };
            role_notice(
                NoticeKind::ModelProvider,
                Severity::Error,
                &role,
                started_ms,
            )
            .id
        };
        let first = id(minutes_ago(9), minutes_ago(20), 5);
        assert_eq!(first, id(minutes_ago(1), minutes_ago(20), 5));
        assert_ne!(first, id(minutes_ago(1), minutes_ago(5), 5));
        assert_ne!(id(minutes_ago(1), None, 5), id(minutes_ago(1), None, 6));
    }

    fn server_short_of_disk() -> (tempfile::TempDir, ai_memory_store::Store, WebState) {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = ai_memory_store::Store::open(tmp.path()).unwrap();
        let wiki = ai_memory_wiki::Wiki::new(tmp.path(), store.writer.clone()).unwrap();
        let settings = NoticeSettings {
            min_free_disk_bytes: u64::MAX,
            ..NoticeSettings::default()
        };
        let state = WebState::new(store.reader.clone(), wiki).with_notice_settings(settings);
        (tmp, store, state)
    }

    fn reader(level: AuthLevel) -> Reader {
        Reader {
            caller: ScopeCaller::ProxyUser,
            owner: OwnerFilter::Unattributed,
            permissions: Permissions {
                level,
                distinguishes_operators: true,
            },
        }
    }

    /// The way out refuses by itself what is of the server, whoever it was
    /// measured for.
    #[tokio::test]
    async fn what_was_measured_of_the_server_leaves_only_to_an_administrator() {
        let (_tmp, store, state) = server_short_of_disk();
        let workspace_id = store.writer.get_or_create_workspace("w").await.unwrap();
        let made = store.writer.get_or_create_project(workspace_id, "p", None);
        let bare = MissingEmbeddings {
            project: NoticeProject {
                workspace_id,
                project_id: made.await.unwrap(),
                workspace: "w".into(),
                project: "p".into(),
            },
            pages: 1,
            failed: 0,
            by_name: true,
        };
        let found = [
            Found::Server(unavailable(NoticeKind::LowDisk)),
            Found::MissingEmbeddings {
                projects: vec![bare],
                severity: Severity::Warning,
                embedder: "e".into(),
            },
        ];
        let person = reader(AuthLevel::User);
        let shown = shown_to(&state, &person, &found, None).await.unwrap();
        assert_eq!(shown, []);
        let root = reader(AuthLevel::Root);
        let shown = shown_to(&state, &root, &found, None).await.unwrap();
        assert_eq!(shown.len(), 2);
    }

    /// Nor is the server measured for anyone else.
    #[tokio::test]
    async fn the_server_is_measured_only_for_an_administrator() {
        let (_tmp, _store, state) = server_short_of_disk();
        assert!(measure(&state, &reader(AuthLevel::User)).await.is_empty());
        let found = measure(&state, &reader(AuthLevel::Root)).await;
        assert!(matches!(found.as_slice(), [Found::Server(_)]), "{found:?}");
    }

    #[test]
    fn free_disk_warns_under_ten_percent_and_twenty_gibibytes_and_is_an_error_under_two() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let severity = |free_gib: u64, total_gib: u64| {
            let disk = ai_memory_store::DiskSpace {
                free_bytes: free_gib * GIB,
                total_bytes: total_gib * GIB,
            };
            low_disk_notice(&NoticeSettings::default(), disk).map(|notice| notice.severity)
        };
        // Either limit alone is not enough.
        assert_eq!(severity(93, 995), None);
        assert_eq!(severity(20, 1000), None);
        assert_eq!(severity(19, 1000), Some(Severity::Warning));
        assert_eq!(severity(19, 190), None);
        assert_eq!(severity(19, 191), Some(Severity::Warning));
        assert_eq!(severity(2, 10), None);
        assert_eq!(severity(2, 21), Some(Severity::Warning));
        assert_eq!(severity(1, 5), Some(Severity::Error));
    }
}
