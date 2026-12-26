//! Projects that share a name and that an administrator said are different, so
//! that the notice about the name stops.
//!
//! The decisions are in a file of their own, `decisions/distinct-projects.json`
//! in the data directory, and not in the database. Losing the file only brings
//! the notice back. A decision is about a pair of project ids of one workspace
//! and never about a name, so a rename keeps it.
//!
//! The writer actor makes every change, between two of its other commands: two
//! decisions never read the same file, and a project is not merged, purged or
//! moved between the check that it is there and the write. A file that is there
//! and cannot be read is never written over.

use std::collections::{BTreeMap, HashSet};
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use ai_memory_core::{ProjectId, UserId, WorkspaceId};
use jiff::Timestamp;
use rusqlite::{Connection, OptionalExtension as _, params};
use serde::{Deserialize, Serialize};

use crate::notices::{admits, is_reserved};
use crate::{ProjectAccess, ReaderPool, ScopeCaller, StoreError, StoreResult, WriterHandle};

/// The folder of the file, in the data directory.
pub const DECISIONS_DIR: &str = "decisions";
const FILE: &str = "distinct-projects.json";
/// What a write that did not end leaves behind. The next one replaces it.
const UNFINISHED: &str = "distinct-projects.json.tmp";
const VERSION: u64 = 1;
/// Most pairs the file holds.
pub const MAX_DISTINCT_PAIRS: usize = 1_000;
/// Well above what [`MAX_DISTINCT_PAIRS`] take.
const MAX_BYTES: u64 = 2 * 1024 * 1024;
/// Longest name kept for someone who has no user id.
const MAX_NAME_CHARS: usize = 100;

/// Two projects of one workspace, in no order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pair {
    workspace: WorkspaceId,
    first: ProjectId,
    second: ProjectId,
}

impl Pair {
    fn new(workspace: WorkspaceId, one: ProjectId, other: ProjectId) -> Self {
        let (first, second) = if one.0 <= other.0 {
            (one, other)
        } else {
            (other, one)
        };
        Self {
            workspace,
            first,
            second,
        }
    }

    fn key(&self) -> [uuid::Uuid; 3] {
        [self.workspace.0, self.first.0, self.second.0]
    }
}

impl Ord for Pair {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key().cmp(&other.key())
    }
}

impl PartialOrd for Pair {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

fn pairs_among(workspace: WorkspaceId, projects: &[ProjectId]) -> impl Iterator<Item = Pair> + '_ {
    projects.iter().enumerate().flat_map(move |(at, one)| {
        let others = projects[at + 1..].iter();
        others.map(move |other| Pair::new(workspace, *one, *other))
    })
}

/// Who decides.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Decider {
    /// The signed-in user. Their name is read when the decisions are listed.
    pub user: Option<UserId>,
    /// What to call someone without a user id, such as the root bearer.
    pub name: Option<String>,
}

#[derive(Debug, Clone)]
struct Decision {
    by: Decider,
    at: Timestamp,
}

type Decisions = BTreeMap<Pair, Decision>;

/// The pairs decided on, to ask about.
#[derive(Debug, Clone, Default)]
pub struct DistinctPairs(HashSet<(WorkspaceId, ProjectId, ProjectId)>);

impl DistinctPairs {
    /// Whether every two of `projects` were said to be different.
    #[must_use]
    pub fn all_distinct(&self, workspace: WorkspaceId, projects: &[ProjectId]) -> bool {
        pairs_among(workspace, projects)
            .all(|pair| self.0.contains(&(pair.workspace, pair.first, pair.second)))
    }
}

/// One decision, with the names of now.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DistinctDecision {
    /// Owning workspace.
    pub workspace_id: WorkspaceId,
    /// Its name.
    pub workspace: String,
    /// The two projects.
    pub project_ids: [ProjectId; 2],
    /// Their names, in the order of the ids.
    pub projects: [String; 2],
    /// Who decided, `None` when that is not known or the user was deleted.
    pub decided_by: Option<String>,
    /// When.
    pub decided_at: String,
}

/// What to do with every pair among some projects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistinctAction {
    /// Say that they are different.
    Mark,
    /// Take that back.
    Unmark,
}

/// A change to the decisions, as asked for.
#[derive(Debug, Clone)]
pub struct DistinctChange {
    /// Mark or unmark.
    pub action: DistinctAction,
    /// The workspace the projects are said to be in.
    pub workspace_id: WorkspaceId,
    /// The projects, each one once.
    pub projects: Vec<ProjectId>,
    /// Whose access to the projects is checked.
    pub caller: ScopeCaller,
    /// Who the decision and the audit row are of.
    pub by: Decider,
}

/// How a change ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistinctOutcome {
    /// Done, with the number of pairs that were not like that before.
    Changed(usize),
    /// One of the projects does not exist, may not be read by the caller, or is
    /// a reserved scope. Which one, and why, is not told.
    ProjectNotFound,
    /// One of them is in another workspace.
    OtherWorkspace,
    /// The file would have more than [`MAX_DISTINCT_PAIRS`].
    TooMany,
}

/// The file on disk.
#[derive(Debug, Serialize, Deserialize)]
struct Document {
    version: u64,
    pairs: Vec<Entry>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Entry {
    workspace_id: WorkspaceId,
    project_ids: [ProjectId; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decided_by_user: Option<UserId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decided_by_name: Option<String>,
    decided_at: Timestamp,
}

fn unusable(why: impl std::fmt::Display) -> StoreError {
    StoreError::DistinctProjectsUnavailable(why.to_string())
}

/// Where the file is, and whether its present fault was logged.
#[derive(Debug, Clone)]
pub(crate) struct DecisionsFile(Arc<Location>);

#[derive(Debug)]
struct Location {
    folder: PathBuf,
    warned: AtomicBool,
}

impl DecisionsFile {
    fn new(data_dir: &Path) -> Self {
        Self(Arc::new(Location {
            folder: data_dir.join(DECISIONS_DIR),
            warned: AtomicBool::new(false),
        }))
    }

    fn path(&self) -> PathBuf {
        self.0.folder.join(FILE)
    }

    /// The bytes of the file, `None` when there is none. A link is not followed:
    /// neither the folder nor the file may be one.
    fn bytes(&self) -> StoreResult<Option<Vec<u8>>> {
        let kind = |path: &Path| match std::fs::symlink_metadata(path) {
            Ok(found) => Ok(Some(found.file_type())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(unusable(error)),
        };
        match kind(&self.0.folder)? {
            None => return Ok(None),
            Some(folder) if folder.is_dir() => {}
            Some(_) => return Err(unusable("its folder is not a folder")),
        }
        match kind(&self.path())? {
            None => return Ok(None),
            Some(file) if file.is_file() => {}
            Some(_) => return Err(unusable("it is not a regular file")),
        }
        let file = std::fs::File::open(self.path()).map_err(unusable)?;
        let mut bytes = Vec::new();
        let read = file.take(MAX_BYTES + 1).read_to_end(&mut bytes);
        read.map_err(unusable)?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err(unusable(format!("it has more than {MAX_BYTES} bytes")));
        }
        Ok(Some(bytes))
    }

    fn load(&self) -> StoreResult<Decisions> {
        self.bytes()?
            .map_or(Ok(Decisions::new()), |bytes| parse(&bytes))
    }

    /// [`Self::load`] for whoever goes on without the decisions. The log says so
    /// once, until the file is good again.
    fn load_or_none(&self) -> Decisions {
        match self.load() {
            Ok(decisions) => {
                self.0.warned.store(false, Ordering::Relaxed);
                decisions
            }
            Err(error) => {
                if !self.0.warned.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        %error,
                        path = %self.path().display(),
                        "no decision about projects that share a name is used until the file is \
                         repaired or removed"
                    );
                }
                Decisions::new()
            }
        }
    }

    /// Put `bytes` in the place of the file, whole or not at all.
    fn replace(&self, bytes: &[u8]) -> std::io::Result<()> {
        let folder = &self.0.folder;
        crate::create_private_dir_all(folder)?;
        // `reset` makes the folder again with the permissions of any other.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(folder, std::fs::Permissions::from_mode(0o700))?;
        }
        let unfinished = folder.join(UNFINISHED);
        remove(&unfinished)?;
        let written =
            write_new(&unfinished, bytes).and_then(|()| std::fs::rename(&unfinished, self.path()));
        if let Err(error) = written {
            let _ = remove(&unfinished);
            return Err(error);
        }
        sync_folder(folder);
        Ok(())
    }

    /// Bring back what the file was, when the change it has was not recorded.
    fn restore(&self, before: Option<&[u8]>) {
        let restored = match before {
            Some(bytes) => self.replace(bytes),
            None => remove(&self.path()),
        };
        if let Err(error) = restored {
            tracing::error!(
                %error,
                path = %self.path().display(),
                "a decision about projects stays in the file without its audit row"
            );
        }
    }
}

fn write_new(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

fn remove(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(error),
        _ => Ok(()),
    }
}

/// Best effort, as for the pages: not every system lets a folder be synced.
fn sync_folder(folder: &Path) {
    if let Ok(folder) = std::fs::File::open(folder) {
        let _ = folder.sync_all();
    }
}

fn parse(bytes: &[u8]) -> StoreResult<Decisions> {
    let document: serde_json::Value = serde_json::from_slice(bytes).map_err(unusable)?;
    // Before the rest, which a newer version may write in another way.
    match document["version"].as_u64() {
        Some(VERSION) => {}
        Some(newer) if newer > VERSION => {
            return Err(unusable(format!(
                "it has version {newer}, and this build reads {VERSION}"
            )));
        }
        _ => return Err(unusable("it has no version this build knows")),
    }
    let document: Document = serde_json::from_value(document).map_err(unusable)?;
    if document.pairs.len() > MAX_DISTINCT_PAIRS {
        return Err(unusable(format!(
            "it has more than {MAX_DISTINCT_PAIRS} pairs"
        )));
    }
    let mut decisions = Decisions::new();
    for entry in document.pairs {
        let [one, other] = entry.project_ids;
        if one == other {
            return Err(unusable("it has a pair of one project"));
        }
        let decision = Decision {
            by: Decider {
                user: entry.decided_by_user,
                name: entry.decided_by_name,
            },
            at: entry.decided_at,
        };
        decisions.insert(Pair::new(entry.workspace_id, one, other), decision);
    }
    Ok(decisions)
}

fn written(decisions: &Decisions) -> StoreResult<Vec<u8>> {
    let entries = decisions.iter().map(|(pair, decision)| Entry {
        workspace_id: pair.workspace,
        project_ids: [pair.first, pair.second],
        decided_by_user: decision.by.user,
        decided_by_name: decision.by.name.clone(),
        decided_at: decision.at,
    });
    let document = Document {
        version: VERSION,
        pairs: entries.collect(),
    };
    serde_json::to_vec_pretty(&document).map_err(unusable)
}

/// Whether both projects are still there and in that workspace.
fn holds(conn: &Connection, pair: &Pair) -> StoreResult<bool> {
    let found: i64 = conn
        .prepare_cached("SELECT COUNT(*) FROM projects WHERE workspace_id = ?1 AND id IN (?2, ?3)")?
        .query_row(
            params![
                pair.workspace.as_bytes(),
                pair.first.as_bytes(),
                pair.second.as_bytes()
            ],
            |row| row.get(0),
        )?;
    Ok(found == 2)
}

/// Why the projects of a change are refused, if they are. One that the caller
/// may not read is the same as one that does not exist, also when another one is
/// in the wrong workspace.
fn refusal(conn: &Connection, change: &DistinctChange) -> StoreResult<Option<DistinctOutcome>> {
    let mut elsewhere = false;
    for project in &change.projects {
        let found = conn
            .prepare_cached("SELECT workspace_id, name FROM projects WHERE id = ?1")?
            .query_row([project.as_bytes()], |row| {
                Ok((row.get::<_, Vec<u8>>(0)?, row.get::<_, String>(1)?))
            })
            .optional()?;
        let Some((workspace, name)) = found else {
            return Ok(Some(DistinctOutcome::ProjectNotFound));
        };
        let workspace = WorkspaceId::from_slice(&workspace)?;
        let question = (workspace, *project, ProjectAccess::Read);
        if is_reserved(&name) || !admits(conn, change.caller, question)? {
            return Ok(Some(DistinctOutcome::ProjectNotFound));
        }
        elsewhere |= workspace != change.workspace_id;
    }
    Ok(elsewhere.then_some(DistinctOutcome::OtherWorkspace))
}

/// Make a change, on the connection of the writer actor. The audit row and the
/// file go together: the row is written first and committed last, and a commit
/// that fails brings the file back to what it was.
pub(crate) fn change(
    conn: &mut Connection,
    file: &DecisionsFile,
    change: &DistinctChange,
) -> StoreResult<DistinctOutcome> {
    let tx = conn.transaction()?;
    if let Some(refused) = refusal(&tx, change)? {
        return Ok(refused);
    }
    let before = file.bytes()?;
    let mut decisions = before.as_deref().map_or(Ok(Decisions::new()), parse)?;
    let at = Timestamp::now();
    let mut changed = 0;
    for pair in pairs_among(change.workspace_id, &change.projects) {
        match change.action {
            DistinctAction::Mark => {
                decisions.entry(pair).or_insert_with(|| {
                    changed += 1;
                    Decision {
                        by: kept(&change.by),
                        at,
                    }
                });
            }
            DistinctAction::Unmark => changed += usize::from(decisions.remove(&pair).is_some()),
        }
    }
    if changed == 0 {
        return Ok(DistinctOutcome::Changed(0));
    }
    let mut gone = Vec::new();
    for pair in decisions.keys() {
        if !holds(&tx, pair)? {
            gone.push(*pair);
        }
    }
    for pair in gone {
        decisions.remove(&pair);
    }
    if decisions.len() > MAX_DISTINCT_PAIRS {
        return Ok(DistinctOutcome::TooMany);
    }
    let op = match change.action {
        DistinctAction::Mark => "mark_distinct_projects",
        DistinctAction::Unmark => "unmark_distinct_projects",
    };
    let detail = serde_json::json!({ "project_ids": change.projects, "pairs": changed });
    crate::ops::audit_with_detail(
        &tx,
        op,
        Some(change.workspace_id.as_bytes()),
        None,
        None,
        change.by.user.as_ref().map(UserId::as_bytes),
        at.as_microsecond(),
        &detail.to_string(),
    )?;
    file.replace(&written(&decisions)?).map_err(unusable)?;
    if let Err(error) = tx.commit() {
        file.restore(before.as_deref());
        return Err(error.into());
    }
    Ok(DistinctOutcome::Changed(changed))
}

/// The name only when there is no user id, which outlives a rename and says
/// nothing once the user is deleted.
fn kept(by: &Decider) -> Decider {
    let name = by.name.as_deref().filter(|_| by.user.is_none());
    Decider {
        user: by.user,
        name: name.map(|name| name.chars().take(MAX_NAME_CHARS).collect()),
    }
}

/// The decisions of one server.
#[derive(Clone)]
pub struct DistinctProjects {
    file: DecisionsFile,
    writer: WriterHandle,
}

impl DistinctProjects {
    /// Over the file of `data_dir`, which may not be there yet.
    #[must_use]
    pub fn new(data_dir: &Path, writer: WriterHandle) -> Self {
        Self {
            file: DecisionsFile::new(data_dir),
            writer,
        }
    }

    /// The pairs of now, read from the file on every call. None when the file
    /// cannot be used, which goes to the log.
    pub async fn pairs(&self) -> DistinctPairs {
        let file = self.file.clone();
        let read = tokio::task::spawn_blocking(move || file.load_or_none());
        let decisions = read.await.unwrap_or_default();
        let pairs = decisions.into_keys();
        DistinctPairs(
            pairs
                .map(|pair| (pair.workspace, pair.first, pair.second))
                .collect(),
        )
    }

    /// The decisions about projects that are still there and that `caller` may
    /// read, the newest first.
    ///
    /// # Errors
    /// [`StoreError::DistinctProjectsUnavailable`] when the file cannot be used,
    /// or any SQL or pool error.
    pub async fn list(
        &self,
        reader: &ReaderPool,
        caller: ScopeCaller,
    ) -> StoreResult<Vec<DistinctDecision>> {
        let file = self.file.clone();
        reader
            .with_conn(move |conn| {
                let mut decisions: Vec<_> = file.load()?.into_iter().collect();
                decisions.sort_by_key(|(pair, decision)| (std::cmp::Reverse(decision.at), *pair));
                let mut listed = Vec::new();
                for (pair, decision) in decisions {
                    listed.extend(shown(conn, caller, &pair, decision)?);
                }
                Ok(listed)
            })
            .await
    }

    /// Mark or unmark every pair among some projects. Doing it again changes
    /// nothing, the first decision included.
    ///
    /// # Errors
    /// [`StoreError::DistinctProjectsUnavailable`] when the file cannot be read
    /// or written, and then it is as it was; or any SQL error.
    pub async fn change(&self, change: DistinctChange) -> StoreResult<DistinctOutcome> {
        self.writer
            .change_distinct_projects(self.file.clone(), change)
            .await
    }
}

fn shown(
    conn: &Connection,
    caller: ScopeCaller,
    pair: &Pair,
    decision: Decision,
) -> StoreResult<Option<DistinctDecision>> {
    let project_ids = [pair.first, pair.second];
    let mut named = Vec::new();
    for project in project_ids {
        let found = conn
            .prepare_cached(
                "SELECT w.name, p.name FROM projects p JOIN workspaces w ON w.id = p.workspace_id \
                 WHERE p.id = ?1 AND p.workspace_id = ?2",
            )?
            .query_row(
                params![project.as_bytes(), pair.workspace.as_bytes()],
                |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
            )
            .optional()?;
        let question = (pair.workspace, project, ProjectAccess::Read);
        match found {
            Some(found) if !is_reserved(&found.1) && admits(conn, caller, question)? => {
                named.push(found);
            }
            _ => return Ok(None),
        }
    }
    let [(workspace, first), (_, second)] = <[_; 2]>::try_from(named)
        .map_err(|_| StoreError::InvalidState("a pair is of two projects".to_owned()))?;
    let decided_by = match decision.by.user {
        Some(user) => conn
            .prepare_cached("SELECT username FROM users WHERE id = ?1")?
            .query_row([user.as_bytes()], |row| row.get(0))
            .optional()?,
        None => decision.by.name,
    };
    Ok(Some(DistinctDecision {
        workspace_id: pair.workspace,
        workspace,
        project_ids,
        projects: [first, second],
        decided_by,
        decided_at: decision.at.to_string(),
    }))
}
