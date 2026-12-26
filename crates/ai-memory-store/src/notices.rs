//! The facts behind the notices: which problems the store can measure with
//! short, set-based queries.
//!
//! Nothing here decides who may see a fact. Every per-project row carries its
//! project, and the caller keeps only what [`ReaderPool::projects_admitting`]
//! returns, which asks the same choke point as every other project access.

use std::collections::HashSet;

use ai_memory_core::{OwnerFilter, ProjectId, UserId, WorkspaceId};
use rusqlite::{Connection, OptionalExtension, params};

use crate::project_authz::{
    ProjectAccess, ProjectPrincipal, ScopeCaller, authorize_project, resolve_project_authz,
};
use crate::reader::{
    LintSummary, UNRECOVERED_FAILED_CONSOLIDATION_JOB, lint_summary_of, not_expired, now_us,
};
use crate::{ReaderPool, StoreError, StoreResult};

/// Pages without a vector are counted up to here: past it the number adds
/// nothing, and counting on would read the body of every one of them.
pub const MISSING_EMBEDDINGS_COUNTED: u64 = 1_000;

/// The project a fact is about, with its names of now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoticeProject {
    /// Owning workspace.
    pub workspace_id: WorkspaceId,
    /// The project.
    pub project_id: ProjectId,
    /// Workspace name.
    pub workspace: String,
    /// Project name.
    pub project: String,
}

/// Session summaries that gave up since a given time.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FailedSummaries {
    /// How many, without those a later summary of the session made good.
    pub count: u64,
    /// When the first of them failed (Unix microseconds).
    pub oldest_at_us: Option<i64>,
    /// When the last of them failed (Unix microseconds).
    pub newest_at_us: Option<i64>,
    /// When the last try of the newest failure began, also when that one was
    /// made good since (Unix microseconds). Solving one does not change it.
    pub last_try_us: Option<i64>,
}

/// Latest pages of one project with no vector of the configured embedder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingEmbeddings {
    /// The project.
    pub project: NoticeProject,
    /// Pages with text and no vector, counted up to
    /// [`MISSING_EMBEDDINGS_COUNTED`].
    pub pages: u64,
    /// Of the latest pages, those whose last attempt failed and that have no
    /// vector at all.
    pub failed: u64,
    /// The names of the project lead to it and to no other, so an operation
    /// that takes names reaches it.
    pub by_name: bool,
}

/// How long something waits before it is late.
#[derive(Debug, Clone, Copy)]
pub struct Overdue {
    /// The time now (Unix microseconds).
    pub now_us: i64,
    /// What is waited before that (microseconds).
    pub after_us: i64,
}

/// Things of one project that have waited too long.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectBacklog {
    /// Where they wait.
    pub project: NoticeProject,
    /// How many.
    pub count: u64,
    /// When the first of them arrived (Unix microseconds).
    pub oldest_at_us: i64,
    /// When the last one that ever waited too long arrived, also when it was
    /// solved since (Unix microseconds). Solving one does not change it.
    pub last_late_us: i64,
}

/// The SQL of one kind of thing that waits, always under the alias `item`.
struct Queue {
    /// `table item ON …`: those that wait, of the project `p`.
    waiting: String,
    /// `table item WHERE …`: all of `:workspace` and `:project`.
    all: String,
    /// When it arrived.
    arrived: &'static str,
    /// When it stopped waiting; `NULL` when it has not, or nobody knows.
    solved: &'static str,
    /// The value of `:owner`, when the conditions have it.
    owner: Option<String>,
}

/// The characters `str::trim` takes out: those with the Unicode property
/// `White_Space`.
const BLANKS: &str = "\t\n\u{b}\u{c}\r \u{85}\u{a0}\u{1680}\u{2000}\u{2001}\u{2002}\u{2003}\
     \u{2004}\u{2005}\u{2006}\u{2007}\u{2008}\u{2009}\u{200a}\u{2028}\u{2029}\u{202f}\u{205f}\u{3000}";

/// A project whose current lint report has warnings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectLint {
    /// The project.
    pub project: NoticeProject,
    /// The counts of its report.
    pub report: LintSummary,
}

/// One of the projects behind a shared name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedNameProject {
    /// The project.
    pub project: NoticeProject,
    /// It is tied to a repository.
    pub has_identity: bool,
    /// Its unexpired latest pages, as in [`crate::ProjectCandidate`].
    pub pages: u64,
}

/// A name that the server refuses because it leads to several projects of one
/// workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SharedProjectName {
    /// The name.
    pub name: String,
    /// The projects, ordered by id.
    pub projects: Vec<SharedNameProject>,
}

/// Free and total bytes of the filesystem that holds the database.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskSpace {
    /// Bytes this process may still write.
    pub free_bytes: u64,
    /// Size of the filesystem.
    pub total_bytes: u64,
}

/// One project and what is asked of it.
pub type AccessQuestion = (WorkspaceId, ProjectId, ProjectAccess);

impl ReaderPool {
    /// Which of `questions` the caller is admitted to, by the decision every
    /// scoped route makes. A project that is gone, or that is now in another
    /// workspace, is not admitted; neither is a private profile to anyone but
    /// its owner, root included: a notice about one would tell that it exists.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn projects_admitting(
        &self,
        caller: ScopeCaller,
        questions: HashSet<AccessQuestion>,
    ) -> StoreResult<HashSet<AccessQuestion>> {
        self.with_conn(move |conn| {
            let mut admitted = HashSet::new();
            for question in questions {
                if admits(conn, caller, question)? {
                    admitted.insert(question);
                }
            }
            Ok(admitted)
        })
        .await
    }

    /// Summaries that failed at or after `since_us`.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn failed_summaries_since(&self, since_us: i64) -> StoreResult<FailedSummaries> {
        self.with_conn(move |conn| {
            let sql = format!(
                "SELECT COUNT(*), MIN(job.completed_at), MAX(job.completed_at) \
                 FROM session_consolidation_jobs job \
                 WHERE {UNRECOVERED_FAILED_CONSOLIDATION_JOB} AND job.completed_at >= ?1"
            );
            let mut failed = conn.query_row(&sql, [since_us], |row| {
                Ok(FailedSummaries {
                    count: unsigned(row.get(0)?),
                    oldest_at_us: row.get(1)?,
                    newest_at_us: row.get(2)?,
                    last_try_us: None,
                })
            })?;
            if failed.count > 0 {
                // One made good by a page written later keeps its row, and only
                // such a completed row still has its error. The time of the
                // failure is gone from it, so the last try dates them all.
                failed.last_try_us = conn.query_row(
                    "SELECT MAX(COALESCE(started_at, requested_at)) \
                     FROM session_consolidation_jobs \
                     WHERE state IN ('failed', 'completed') AND completed_at >= ?1 \
                       AND (state = 'failed' OR last_error IS NOT NULL)",
                    [since_us],
                    |row| row.get(0),
                )?;
            }
            Ok(failed)
        })
        .await
    }

    /// Latest pages written before `before_us` and without a vector of
    /// `(provider, model, dim)`, by project. A write stores the page first and
    /// asks for its vector then, so one just written may still get it.
    /// The text of a page is read only when it has no vector, to leave out the
    /// blank ones, which no embedder covers.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn missing_embeddings(
        &self,
        (provider, model, dim): (String, String, u32),
        before_us: i64,
    ) -> StoreResult<Vec<MissingEmbeddings>> {
        self.with_conn(move |conn| {
            // `embed` skips a page that `str::trim` leaves empty, so the same
            // characters are taken out here.
            let mut stmt = conn.prepare(
                "SELECT p.workspace_id, p.id, w.name, p.name, \
                        (SELECT COUNT(*) FROM ( \
                             SELECT 1 FROM pages pg \
                             WHERE pg.workspace_id = p.workspace_id AND pg.project_id = p.id \
                               AND pg.is_latest = 1 AND pg.updated_at < ?6 \
                               AND NOT EXISTS (SELECT 1 FROM page_embeddings pe \
                                               WHERE pe.page_id = pg.id AND pe.provider = ?1 \
                                                 AND pe.model = ?2 AND pe.dim = ?3) \
                               AND TRIM(pg.body, ?5) <> '' \
                             LIMIT ?4)) \
                 FROM projects p JOIN workspaces w ON w.id = p.workspace_id",
            )?;
            let mut namesake = conn.prepare(
                "SELECT EXISTS (SELECT 1 FROM projects \
                                WHERE workspace_id = ?1 AND id <> ?2 \
                                  AND (name = ?3 OR canonical_name = ?3 OR legacy_name = ?3))",
            )?;
            let counted = i64::try_from(MISSING_EMBEDDINGS_COUNTED).unwrap_or(i64::MAX);
            let mut rows = stmt.query(params![provider, model, dim, counted, BLANKS, before_us])?;
            let mut found = Vec::new();
            while let Some(row) = rows.next()? {
                let pages = unsigned(row.get(4)?);
                if pages == 0 {
                    continue;
                }
                let project = project_of(row)?;
                let shared: bool = namesake.query_row(
                    params![
                        project.workspace_id.as_bytes(),
                        project.project_id.as_bytes(),
                        project.project
                    ],
                    |row| row.get(0),
                )?;
                let named = |name: &str| !name.is_empty() && name.trim() == name;
                found.push(MissingEmbeddings {
                    pages,
                    failed: 0,
                    by_name: !shared && named(&project.workspace) && named(&project.project),
                    project,
                });
            }
            drop(rows);
            let mut stmt = conn.prepare(
                "SELECT pg.project_id, COUNT(*) FROM page_embed_failures f \
                 JOIN pages pg ON pg.id = f.page_id AND pg.is_latest = 1 \
                                  AND pg.updated_at < ?1 \
                 WHERE NOT EXISTS (SELECT 1 FROM page_embeddings pe WHERE pe.page_id = f.page_id) \
                 GROUP BY pg.project_id",
            )?;
            let mut rows = stmt.query([before_us])?;
            while let Some(row) = rows.next()? {
                let id = ProjectId::from_slice(&row.get::<_, Vec<u8>>(0)?)?;
                let failed = unsigned(row.get(1)?);
                if let Some(one) = found.iter_mut().find(|one| one.project.project_id == id) {
                    one.failed = failed;
                }
            }
            Ok(found)
        })
        .await
    }

    /// Proposals that have waited for a decision longer than `overdue`, by
    /// project.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn waiting_proposals(&self, overdue: Overdue) -> StoreResult<Vec<ProjectBacklog>> {
        // Every column read is in the scope and status index: the row holds the
        // whole proposed page.
        self.backlog(
            Queue {
                waiting: "auto_improve_proposals item ON item.workspace_id = p.workspace_id \
                          AND item.project_id = p.id AND item.status = 'pending'"
                    .to_owned(),
                all: "auto_improve_proposals item WHERE item.workspace_id = :workspace \
                      AND item.project_id = :project AND item.status IN \
                          ('pending', 'approved', 'rejected', 'conflict', 'failed')"
                    .to_owned(),
                arrived: "item.staged_at",
                solved: "item.decided_at",
                owner: None,
            },
            overdue,
        )
        .await
    }

    /// Messages that have waited longer than `overdue` and that no session of
    /// the project they are for has taken, by that project. One for every
    /// session was taken once one of them read it, although it stays pending
    /// for the others. An expired one no longer waits.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn waiting_messages(&self, overdue: Overdue) -> StoreResult<Vec<ProjectBacklog>> {
        self.backlog(
            Queue {
                waiting: format!(
                    "agent_messages item ON item.to_workspace_id = p.workspace_id \
                     AND item.to_project_id = p.id AND item.state = 'pending' \
                     AND (item.expires_at IS NULL OR item.expires_at > {}) \
                     AND NOT EXISTS (SELECT 1 FROM agent_message_receipts r \
                                     WHERE r.message_id = item.id)",
                    overdue.now_us
                ),
                all: "agent_messages item WHERE item.to_workspace_id = :workspace \
                      AND item.to_project_id = :project AND item.state IN \
                          ('pending', 'editing', 'claimed', 'cancelled')"
                    .to_owned(),
                arrived: "item.created_at",
                solved: "COALESCE(item.claimed_at, item.cancelled_at, \
                         (SELECT MIN(r.claimed_at) FROM agent_message_receipts r \
                          WHERE r.message_id = item.id), item.expires_at)",
                owner: None,
            },
            overdue,
        )
        .await
    }

    /// Handoffs open for longer than `overdue`, by project, of those `owner`
    /// may list: a handoff belongs to its operator.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn waiting_handoffs(
        &self,
        overdue: Overdue,
        owner: &OwnerFilter,
    ) -> StoreResult<Vec<ProjectBacklog>> {
        let (owned, owner) = match owner {
            OwnerFilter::Any => ("", None),
            OwnerFilter::Unattributed => (" AND item.owner_user IS NULL", None),
            OwnerFilter::User(user) => (
                " AND (item.owner_user IS NULL OR item.owner_user = :owner)",
                Some(user.clone()),
            ),
        };
        self.backlog(
            Queue {
                waiting: format!(
                    "handoffs item ON item.workspace_id = p.workspace_id \
                     AND item.project_id = p.id AND item.state = 'open'{owned}"
                ),
                // An expired row does not say when. The server expires the
                // automatic ones all the time, as new ones replace them, so
                // only one written by hand is taken for one that was late.
                all: format!(
                    "handoffs item WHERE item.workspace_id = :workspace AND item.project_id = :project \
                     AND (item.state <> 'expired' OR item.manual = 1 \
                          OR item.from_session_id IS NULL){owned}"
                ),
                arrived: "item.created_at",
                solved: "item.accepted_at",
                owner,
            },
            overdue,
        )
        .await
    }

    async fn backlog(&self, queue: Queue, overdue: Overdue) -> StoreResult<Vec<ProjectBacklog>> {
        let Queue {
            waiting,
            all,
            arrived,
            solved,
            owner,
        } = queue;
        let before_us = overdue.now_us.saturating_sub(overdue.after_us);
        let waiting = format!(
            "SELECT p.workspace_id, p.id, w.name, p.name, \
                    COUNT(*), MIN({arrived}), MAX({arrived}) \
             FROM projects p JOIN workspaces w ON w.id = p.workspace_id \
             JOIN {waiting} AND {arrived} < :before GROUP BY p.id"
        );
        // Only what is newer than the last one that waits can change the answer.
        let newest = format!(
            "SELECT MAX({arrived}) FROM {all} \
               AND {arrived} > :last AND {arrived} < :before \
               AND COALESCE({solved} - {arrived} >= :after, 1)"
        );
        self.with_conn(move |conn| {
            let mut stmt = conn.prepare(&waiting)?;
            let mut values: Vec<(&str, &dyn rusqlite::ToSql)> = vec![(":before", &before_us)];
            if let Some(owner) = &owner {
                values.push((":owner", owner));
            }
            let mut rows = stmt.query(values.as_slice())?;
            let mut newest = conn.prepare(&newest)?;
            let mut found = Vec::new();
            while let Some(row) = rows.next()? {
                let project = project_of(row)?;
                let last_waiting: i64 = row.get(6)?;
                let mut values: Vec<(&str, &dyn rusqlite::ToSql)> = vec![
                    (":workspace", project.workspace_id.as_bytes()),
                    (":project", project.project_id.as_bytes()),
                    (":last", &last_waiting),
                    (":before", &before_us),
                    (":after", &overdue.after_us),
                ];
                if let Some(owner) = &owner {
                    values.push((":owner", owner));
                }
                let last_late: Option<i64> =
                    newest.query_row(values.as_slice(), |row| row.get(0))?;
                found.push(ProjectBacklog {
                    count: unsigned(row.get(4)?),
                    oldest_at_us: row.get(5)?,
                    last_late_us: last_late.unwrap_or(last_waiting),
                    project,
                });
            }
            Ok(found)
        })
        .await
    }

    /// Every project whose current lint report counts a warning, in one query
    /// over the index of page paths. A report without the counts is left out,
    /// as [`Self::lint_summary`] does.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn projects_with_lint_warnings(&self) -> StoreResult<Vec<ProjectLint>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT p.workspace_id, p.id, w.name, p.name, pg.frontmatter_json, pg.updated_at \
                 FROM projects p JOIN workspaces w ON w.id = p.workspace_id \
                 JOIN pages pg ON pg.workspace_id = p.workspace_id AND pg.project_id = p.id \
                  AND pg.path = ?1 AND pg.is_latest = 1 \
                  AND (pg.expires_at IS NULL OR pg.expires_at > ?2)",
            )?;
            let mut rows = stmt.query(params![crate::reader::LINT_REPORT_PATH, now_us()])?;
            let mut found = Vec::new();
            while let Some(row) = rows.next()? {
                let frontmatter: String = row.get(4)?;
                if let Some(report) = lint_summary_of(&frontmatter, row.get(5)?)
                    && report.warnings > 0
                {
                    found.push(ProjectLint {
                        project: project_of(row)?,
                        report,
                    });
                }
            }
            Ok(found)
        })
        .await
    }

    /// The names that lead to several projects of one workspace, ordered by
    /// name. The resolver itself says whether a name is refused, so one it
    /// settles (the empty twin of a repository's own name) is not here. Two
    /// names may have the same projects behind them. Reserved scopes and private
    /// profiles are nobody's namesake.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn shared_project_names(&self) -> StoreResult<Vec<SharedProjectName>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "WITH names(workspace_id, name, id) AS ( \
                     SELECT workspace_id, name, id FROM projects \
                     UNION SELECT workspace_id, canonical_name, id FROM projects \
                      WHERE canonical_name <> '' \
                     UNION SELECT workspace_id, legacy_name, id FROM projects \
                      WHERE legacy_name <> '') \
                 SELECT workspace_id, name FROM names \
                 GROUP BY workspace_id, name HAVING COUNT(*) > 1 \
                 ORDER BY workspace_id, name",
            )?;
            let shared = stmt
                .query_map([], |row| {
                    Ok((row.get::<_, Vec<u8>>(0)?, row.get::<_, String>(1)?))
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            let mut found = Vec::new();
            for (workspace, name) in shared {
                let workspace_id = WorkspaceId::from_slice(&workspace)?;
                match crate::project_coordinates::resolve(conn, workspace_id, &name) {
                    Err(StoreError::ProjectNameAmbiguous { .. }) => {}
                    Err(error) => return Err(error),
                    Ok(_) => continue,
                }
                let projects = namesakes(conn, workspace_id, &name)?;
                if projects.len() > 1 {
                    found.push(SharedProjectName { name, projects });
                }
            }
            Ok(found)
        })
        .await
    }
}

fn unsigned(value: i64) -> u64 {
    u64::try_from(value).unwrap_or(0)
}

/// The project in the first four columns of a row.
fn project_of(row: &rusqlite::Row<'_>) -> StoreResult<NoticeProject> {
    Ok(NoticeProject {
        workspace_id: WorkspaceId::from_slice(&row.get::<_, Vec<u8>>(0)?)?,
        project_id: ProjectId::from_slice(&row.get::<_, Vec<u8>>(1)?)?,
        workspace: row.get(2)?,
        project: row.get(3)?,
    })
}

fn namesakes(
    conn: &Connection,
    workspace_id: WorkspaceId,
    name: &str,
) -> StoreResult<Vec<SharedNameProject>> {
    let mut stmt = conn.prepare_cached(&format!(
        "SELECT p.workspace_id, p.id, w.name, p.name, COALESCE(p.identity, '') <> '', \
                (SELECT COUNT(*) FROM pages pg WHERE pg.workspace_id = p.workspace_id \
                   AND pg.project_id = p.id AND pg.is_latest = 1{ttl}) \
         FROM projects p JOIN workspaces w ON w.id = p.workspace_id \
         WHERE p.workspace_id = ?1 AND ?2 <> '' \
           AND (p.name = ?2 OR p.canonical_name = ?2 OR p.legacy_name = ?2) \
         ORDER BY p.id",
        ttl = not_expired("pg", "?3"),
    ))?;
    let mut rows = stmt.query(params![workspace_id.as_bytes(), name, now_us()])?;
    let mut found = Vec::new();
    while let Some(row) = rows.next()? {
        let project = project_of(row)?;
        if is_reserved(&project.project) {
            continue;
        }
        found.push(SharedNameProject {
            project,
            has_identity: row.get(4)?,
            pages: unsigned(row.get(5)?),
        });
    }
    Ok(found)
}

fn is_private_profile(project: &str) -> bool {
    project.starts_with(ai_memory_core::profile::USER_PROFILE_PROJECT_PREFIX)
}

pub(crate) fn is_reserved(project: &str) -> bool {
    project == ai_memory_core::GLOBAL_SCOPE_PROJECT
        || project == ai_memory_core::profile::WORKSPACE_PROFILE_PROJECT
        || is_private_profile(project)
}

pub(crate) fn admits(
    conn: &Connection,
    caller: ScopeCaller,
    (workspace_id, project_id, need): AccessQuestion,
) -> StoreResult<bool> {
    let row = conn
        .prepare_cached(
            "SELECT name, created_by FROM projects WHERE id = ?1 AND workspace_id = ?2",
        )?
        .query_row(
            params![project_id.as_bytes(), workspace_id.as_bytes()],
            |row| Ok((row.get::<_, String>(0)?, row.get::<_, Option<Vec<u8>>>(1)?)),
        )
        .optional()?;
    let Some((name, creator)) = row else {
        return Ok(false);
    };
    if is_private_profile(&name) {
        let owner = creator.and_then(|raw| UserId::from_slice(&raw).ok());
        if owner.is_none() || owner != caller.user_id() {
            return Ok(false);
        }
    }
    let principal = match caller {
        ScopeCaller::Unrestricted => return Ok(true),
        ScopeCaller::User(user) => ProjectPrincipal::user(user),
        ScopeCaller::ProxyUser => ProjectPrincipal::proxy_user(),
    };
    let authz = resolve_project_authz(conn, workspace_id, project_id, &principal, true)?;
    Ok(authorize_project(&authz, need).is_ok())
}
