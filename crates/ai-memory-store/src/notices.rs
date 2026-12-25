//! The facts behind the notices: which problems the store can measure with
//! short, set-based queries.
//!
//! Nothing here decides who may see a fact. Every per-project row carries its
//! project, and the caller keeps only what [`ReaderPool::projects_admitting`]
//! returns, which asks the same choke point as every other project access.

use std::collections::{BTreeMap, HashSet};

use ai_memory_core::{OwnerFilter, ProjectId, UserId, WorkspaceId};
use rusqlite::{Connection, OptionalExtension, params, types::Value};

use crate::project_authz::{
    ProjectAccess, ProjectPrincipal, ScopeCaller, authorize_project, resolve_project_authz,
};
use crate::reader::{LintSummary, UNRECOVERED_FAILED_CONSOLIDATION_JOB, lint_summary_of, now_us};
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
}

/// Latest pages with no vector of the configured embedder.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MissingEmbeddings {
    /// Pages with text and no vector, counted up to
    /// [`MISSING_EMBEDDINGS_COUNTED`].
    pub pages: u64,
    /// Of the latest pages, those whose last attempt failed and that have no
    /// vector at all.
    pub failed: u64,
}

/// Things of one project that have waited since before a given time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectBacklog {
    /// Where they wait.
    pub project: NoticeProject,
    /// How many.
    pub count: u64,
    /// When the first of them arrived (Unix microseconds).
    pub oldest_at_us: i64,
    /// When the last of them arrived (Unix microseconds).
    pub newest_at_us: i64,
}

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
    /// Its latest pages.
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
            Ok(conn.query_row(&sql, [since_us], |row| {
                Ok(FailedSummaries {
                    count: unsigned(row.get(0)?),
                    oldest_at_us: row.get(1)?,
                    newest_at_us: row.get(2)?,
                })
            })?)
        })
        .await
    }

    /// Latest pages without a vector of `(provider, model, dim)`. The text of a
    /// page is read only when it has no vector, to leave out the empty ones,
    /// which no embedder covers.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn missing_embeddings(
        &self,
        (provider, model, dim): (String, String, u32),
    ) -> StoreResult<MissingEmbeddings> {
        self.with_conn(move |conn| {
            let pages: i64 = conn.query_row(
                "SELECT COUNT(*) FROM ( \
                     SELECT 1 FROM pages pg \
                     WHERE pg.is_latest = 1 \
                       AND NOT EXISTS (SELECT 1 FROM page_embeddings pe \
                                       WHERE pe.page_id = pg.id AND pe.provider = ?1 \
                                         AND pe.model = ?2 AND pe.dim = ?3) \
                       AND TRIM(pg.body) <> '' \
                     LIMIT ?4)",
                params![
                    provider,
                    model,
                    dim,
                    i64::try_from(MISSING_EMBEDDINGS_COUNTED).unwrap_or(i64::MAX)
                ],
                |row| row.get(0),
            )?;
            let failed: i64 = conn.query_row(
                "SELECT COUNT(*) FROM page_embed_failures f \
                 JOIN pages pg ON pg.id = f.page_id AND pg.is_latest = 1 \
                 WHERE NOT EXISTS (SELECT 1 FROM page_embeddings pe WHERE pe.page_id = f.page_id)",
                [],
                |row| row.get(0),
            )?;
            Ok(MissingEmbeddings {
                pages: unsigned(pages),
                failed: unsigned(failed),
            })
        })
        .await
    }

    /// Proposals staged before `before_us` that still wait for a decision, by
    /// project.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn waiting_proposals(&self, before_us: i64) -> StoreResult<Vec<ProjectBacklog>> {
        // Every column read is in the scope and status index: the row holds the
        // whole proposed page.
        self.backlog(
            "auto_improve_proposals item ON item.workspace_id = p.workspace_id \
                 AND item.project_id = p.id AND item.status = 'pending' \
                 AND item.staged_at < ?1",
            "item.staged_at",
            vec![Value::Integer(before_us)],
        )
        .await
    }

    /// Messages sent before `before_us` that no session of the project they are
    /// for has taken, by that project. An expired one no longer waits.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn waiting_messages(&self, before_us: i64) -> StoreResult<Vec<ProjectBacklog>> {
        self.backlog(
            "agent_messages item ON item.to_workspace_id = p.workspace_id \
                 AND item.to_project_id = p.id AND item.state = 'pending' \
                 AND item.created_at < ?1 \
                 AND (item.expires_at IS NULL OR item.expires_at > ?2)",
            "item.created_at",
            vec![Value::Integer(before_us), Value::Integer(now_us())],
        )
        .await
    }

    /// Open handoffs from before `before_us`, by project, of those `owner` may
    /// list: a handoff belongs to its operator.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn waiting_handoffs(
        &self,
        before_us: i64,
        owner: &OwnerFilter,
    ) -> StoreResult<Vec<ProjectBacklog>> {
        let mut values = vec![Value::Integer(before_us)];
        let owned = match owner {
            OwnerFilter::Any => "",
            OwnerFilter::Unattributed => " AND item.owner_user IS NULL",
            OwnerFilter::User(user) => {
                values.push(Value::Text(user.clone()));
                " AND (item.owner_user IS NULL OR item.owner_user = ?2)"
            }
        };
        self.backlog(
            &format!(
                "handoffs item ON item.workspace_id = p.workspace_id \
                     AND item.project_id = p.id AND item.state = 'open' \
                     AND item.created_at < ?1{owned}"
            ),
            "item.created_at",
            values,
        )
        .await
    }

    async fn backlog(
        &self,
        waiting: &str,
        arrived: &str,
        values: Vec<Value>,
    ) -> StoreResult<Vec<ProjectBacklog>> {
        let sql = format!(
            "SELECT p.workspace_id, p.id, w.name, p.name, \
                    COUNT(*), MIN({arrived}), MAX({arrived}) \
             FROM projects p JOIN workspaces w ON w.id = p.workspace_id \
             JOIN {waiting} GROUP BY p.id"
        );
        self.with_conn(move |conn| {
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(rusqlite::params_from_iter(values.iter()))?;
            let mut found = Vec::new();
            while let Some(row) = rows.next()? {
                found.push(ProjectBacklog {
                    project: project_of(row)?,
                    count: unsigned(row.get(4)?),
                    oldest_at_us: row.get(5)?,
                    newest_at_us: row.get(6)?,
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

    /// The names that lead to several projects of one workspace. The resolver
    /// itself says whether a name is refused, so one it settles (the empty twin
    /// of a repository's own name) is not here. Two names with the same
    /// projects behind them are one entry. Reserved scopes and private profiles
    /// are nobody's namesake.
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
            let mut groups: BTreeMap<Vec<[u8; 16]>, SharedProjectName> = BTreeMap::new();
            for (workspace, name) in shared {
                let workspace_id = WorkspaceId::from_slice(&workspace)?;
                match crate::project_coordinates::resolve(conn, workspace_id, &name) {
                    Err(StoreError::ProjectNameAmbiguous { .. }) => {}
                    Err(error) => return Err(error),
                    Ok(_) => continue,
                }
                let projects = namesakes(conn, workspace_id, &name)?;
                if projects.len() > 1 {
                    let ids = projects
                        .iter()
                        .map(|one| *one.project.project_id.as_bytes())
                        .collect();
                    groups
                        .entry(ids)
                        .or_insert(SharedProjectName { name, projects });
                }
            }
            Ok(groups.into_values().collect())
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
    let mut stmt = conn.prepare_cached(
        "SELECT p.workspace_id, p.id, w.name, p.name, COALESCE(p.identity, '') <> '', \
                (SELECT COUNT(*) FROM pages pg WHERE pg.workspace_id = p.workspace_id \
                   AND pg.project_id = p.id AND pg.is_latest = 1) \
         FROM projects p JOIN workspaces w ON w.id = p.workspace_id \
         WHERE p.workspace_id = ?1 AND ?2 <> '' \
           AND (p.name = ?2 OR p.canonical_name = ?2 OR p.legacy_name = ?2) \
         ORDER BY p.id",
    )?;
    let mut rows = stmt.query(params![workspace_id.as_bytes(), name])?;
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

fn is_reserved(project: &str) -> bool {
    project == ai_memory_core::GLOBAL_SCOPE_PROJECT
        || project == ai_memory_core::profile::WORKSPACE_PROFILE_PROJECT
        || is_private_profile(project)
}

fn admits(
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
