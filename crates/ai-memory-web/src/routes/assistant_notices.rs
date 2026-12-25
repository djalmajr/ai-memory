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
//! A notice carries numbers and names, never a sentence, and never the text of
//! a provider's error, which can quote a key or an address.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use ai_memory_core::{ActorContext, AuthLevel, AuthorizedViewer, OwnerFilter, ProjectId};
use ai_memory_llm::{ProviderHealthSnapshot, ProviderHealthStatus};
use ai_memory_store::{
    AccessQuestion, DerivedIndexStatus, FailedSummaries, MISSING_EMBEDDINGS_COUNTED,
    MissingEmbeddings, NoticeProject, ProjectAccess, ProjectBacklog, ProjectLint, ScopeCaller,
    SessionConsolidationQueue, SharedNameProject, SharedProjectName, StoreResult,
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

use super::assistant_operations::{self as operations, Permissions};
use crate::health::{CheckStatus, EmbedderIdentity, HealthSnapshot, ProcessState, checks};
use crate::notices::NoticeSettings;
use crate::state::WebState;

/// Most notices in one answer.
pub(crate) const MAX_NOTICES: usize = 50;
/// How long what was measured for a person is used again.
pub(crate) const KEPT_FOR: Duration = Duration::from_secs(30);

const MINUTE_US: i64 = 60 * 1_000_000;
const DAY_US: i64 = 24 * 60 * MINUTE_US;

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
}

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
/// kind. It never comes from a name, so renaming a project keeps it, and never
/// from the count, so solving part of the problem keeps it too.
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
}

impl Found {
    fn questions(&self) -> Vec<AccessQuestion> {
        match self {
            Self::Server(_) | Self::Source(_) => Vec::new(),
            Self::Project { about, need, .. } => vec![(about.0, about.1, *need)],
            Self::SharedName(shared) => shared.projects.iter().map(read_of).collect(),
        }
    }
}

fn read_of(namesake: &SharedNameProject) -> AccessQuestion {
    let project = &namesake.project;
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

/// The notices `reader` may see, the most severe first. With `only`, those of
/// these projects and those of no project.
pub(crate) async fn notices_for(
    state: &WebState,
    reader: &Reader,
    only: Option<&[ProjectId]>,
) -> StoreResult<NoticeList> {
    if !state.notice_settings.enabled {
        return Ok(NoticeList {
            notices: Vec::new(),
            more: 0,
        });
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
    let more = notices.len().saturating_sub(MAX_NOTICES);
    notices.truncate(MAX_NOTICES);
    Ok(NoticeList { notices, more })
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
    let mut shown = Vec::new();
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
                    .filter(|namesake| admitted.contains(&read_of(namesake)))
                    .collect();
                // With one left, the name leads to a single project as far as
                // this person can know.
                if visible.len() < 2 || !visible.iter().any(|one| wanted(&one.project.project_id)) {
                    continue;
                }
                shared_name_notice(&shared.name, &visible)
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

fn shared_name_notice(name: &str, namesakes: &[&SharedNameProject]) -> Notice {
    let ids: Vec<&[u8]> = namesakes
        .iter()
        .map(|one| one.project.project_id.as_bytes().as_slice())
        .collect();
    let names: Vec<&str> = namesakes
        .iter()
        .map(|one| one.project.project.as_str())
        .collect();
    let mut notice = Notice::new(
        NoticeKind::SharedProjectName,
        Severity::Warning,
        namesakes.len() as u64,
        &ids,
    )
    .with(json!({ "name": name, "projects": names }));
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

/// Which of two namesakes goes away, by the rule the assistant follows: the one
/// of a repository stays, or else the one with more pages. Two repositories are
/// not one project, and two that nothing tells apart are for the person to
/// choose.
fn merge_of<'a>(
    namesakes: &[&'a SharedNameProject],
) -> Option<(&'a SharedNameProject, &'a SharedNameProject)> {
    let [one, other] = namesakes else {
        return None;
    };
    let one_stays = match (one.has_identity, other.has_identity) {
        (true, true) => return None,
        (true, false) => true,
        (false, true) => false,
        (false, false) if one.pages == other.pages => return None,
        (false, false) => one.pages > other.pages,
    };
    Some(if one_stays {
        (other, one)
    } else {
        (one, other)
    })
}

/// Ask every source at once. One that fails becomes a notice of its own and
/// costs no other.
async fn measure(state: &WebState, reader: &Reader) -> Vec<Found> {
    let limits = &state.notice_settings;
    let now_us = Timestamp::now().as_microsecond();
    let days_ago = |days: u32| now_us - i64::from(days) * DAY_US;
    let store = &state.reader;
    let unanswered = days_ago(limits.unanswered_days);
    let (server, names, proposals, lint, messages, handoffs) = tokio::join!(
        async {
            if reader.is_admin() {
                measure_server(state, now_us).await
            } else {
                Vec::new()
            }
        },
        store.shared_project_names(),
        store.waiting_proposals(days_ago(limits.pending_proposal_days)),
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

/// Mail and proposals leave from the oldest, so the last one that is late is
/// what tells one backlog from the next.
fn backlog_notice(
    kind: NoticeKind,
    severity: Severity,
    need: ProjectAccess,
    days: u32,
    row: &ProjectBacklog,
) -> Found {
    let project = &row.project;
    let last = row.newest_at_us.to_be_bytes();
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

/// A report is written again by each run, so its warnings tell the problem and
/// not its date.
fn lint_notice(row: &ProjectLint) -> Found {
    let (project, report) = (&row.project, &row.report);
    let warnings = report.warnings.to_be_bytes();
    let mut problem: Vec<&[u8]> = vec![project.project_id.as_bytes(), &warnings];
    problem.extend(report.warning_pages.iter().map(String::as_bytes));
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
                Some(identity) => store.missing_embeddings(identity).await,
                None => Ok(MissingEmbeddings::default()),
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
        MissingEmbeddings::default()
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
            latest_pages_missing_embeddings: missing.pages,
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
    let mut tasks_told = false;
    for check in checks(&snapshot) {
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
                let problem = identity.map_or_else(String::new, |embedder| {
                    format!("{}/{}/{}", embedder.provider, embedder.model, embedder.dim)
                });
                let params = json!({
                    "failed": missing.failed,
                    "at_least": missing.pages >= MISSING_EMBEDDINGS_COUNTED,
                });
                found.push(Found::Server(
                    Notice::new(
                        NoticeKind::MissingEmbeddings,
                        severity,
                        missing.pages,
                        &[problem.as_bytes()],
                    )
                    .with(params)
                    .resolved_by("embed", json!({ "all_projects": true })),
                ));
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
                let last = summaries.newest_at_us.unwrap_or_default().to_be_bytes();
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
    // A small share of a large disk still has room for a while.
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

    fn server_short_of_disk() -> (tempfile::TempDir, WebState) {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = ai_memory_store::Store::open(tmp.path()).unwrap();
        let wiki = ai_memory_wiki::Wiki::new(tmp.path(), store.writer.clone()).unwrap();
        let settings = NoticeSettings {
            min_free_disk_bytes: u64::MAX,
            ..NoticeSettings::default()
        };
        let state = WebState::new(store.reader.clone(), wiki).with_notice_settings(settings);
        (tmp, state)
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
        let (_tmp, state) = server_short_of_disk();
        let found = [Found::Server(unavailable(NoticeKind::LowDisk))];
        let person = reader(AuthLevel::User);
        let shown = shown_to(&state, &person, &found, None).await.unwrap();
        assert_eq!(shown, []);
        let root = reader(AuthLevel::Root);
        let shown = shown_to(&state, &root, &found, None).await.unwrap();
        assert_eq!(shown.len(), 1);
    }

    /// Nor is the server measured for anyone else.
    #[tokio::test]
    async fn the_server_is_measured_only_for_an_administrator() {
        let (_tmp, state) = server_short_of_disk();
        assert!(measure(&state, &reader(AuthLevel::User)).await.is_empty());
        let found = measure(&state, &reader(AuthLevel::Root)).await;
        assert!(matches!(found.as_slice(), [Found::Server(_)]), "{found:?}");
    }

    #[test]
    fn free_disk_warns_under_ten_percent_and_is_an_error_under_two_gibibytes() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let severity = |free_gib: u64, total_gib: u64| {
            let disk = ai_memory_store::DiskSpace {
                free_bytes: free_gib * GIB,
                total_bytes: total_gib * GIB,
            };
            low_disk_notice(&NoticeSettings::default(), disk).map(|notice| notice.severity)
        };
        assert_eq!(severity(100, 1000), None);
        assert_eq!(severity(99, 1000), Some(Severity::Warning));
        assert_eq!(severity(2, 10), None);
        assert_eq!(severity(1, 5), Some(Severity::Error));
    }
}
