//! Turns of the web assistant that went wrong, kept so that somebody else can
//! understand and repeat them without asking for the question again.
//!
//! They live in a SQLite file of their own, `cases/assistant-cases.sqlite` in
//! the data directory, and not in the main database: what a person wrote must
//! not outlive its period in a replica or a backup, and the main schema stays as
//! it is. Nothing here reaches search, summaries, the profile or another turn.
//! What is kept is untrusted text, for diagnosis alone.
//!
//! Every text goes through the [`Sanitizer`] and the size limit in
//! [`CaseDraft::into_body`], the only way into the file. Erased text leaves the
//! file too: `secure_delete` writes zeros over it, and the file has a rollback
//! journal, deleted at every commit, instead of a write-ahead log that would
//! keep a copy.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ai_memory_core::{IdentityKey, Sanitizer, UserId};
use jiff::Timestamp;
use parking_lot::Mutex;
use rusqlite::{Connection, OptionalExtension as _, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use crate::{ReaderPool, StoreError, StoreResult};

/// The directory of the file, directly under the data directory. Backups leave
/// it out and a reset wipes it.
pub const CASES_DIR: &str = "cases";
const CASES_FILE: &str = "assistant-cases.sqlite";
const SCHEMA_VERSION: i64 = 1;
const DAY_US: i64 = 24 * 60 * 60 * 1_000_000;

/// The most bytes the text of one case takes, as the JSON that is stored.
pub const CASE_MAX_BYTES: usize = 256 * 1024;
/// What [`CASE_MAX_BYTES`] keeps for names, numbers and punctuation of the JSON.
const STRUCTURE_BYTES: usize = 48 * 1024;
/// The most entries of each list of a case.
const MAX_ENTRIES: usize = 64;
const NAME_BYTES: usize = 200;
const PATH_BYTES: usize = 800;
const ARGUMENTS_BYTES: usize = 8 * 1024;
const WRITTEN_BYTES: usize = 16 * 1024;
const LONG_TEXT_BYTES: usize = 48 * 1024;

const SCHEMA: &str = "
CREATE TABLE cases (
    id TEXT PRIMARY KEY,
    at_us INTEGER NOT NULL,
    owner TEXT,
    reasons TEXT NOT NULL,
    version TEXT NOT NULL,
    model TEXT NOT NULL,
    duration_ms INTEGER NOT NULL,
    model_ms INTEGER NOT NULL,
    admission_wait_ms INTEGER NOT NULL,
    analyzed_at_us INTEGER,
    body TEXT
);
CREATE INDEX cases_by_time ON cases (at_us DESC, id DESC);
CREATE INDEX cases_by_owner ON cases (owner);
CREATE TABLE days (
    day TEXT PRIMARY KEY,
    recorded INTEGER NOT NULL DEFAULT 0,
    discarded INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE removed_owners (owner TEXT PRIMARY KEY, at_us INTEGER NOT NULL);
PRAGMA user_version = 1;
";

/// `[assistant_cases]`: whether the server keeps the turns of the web assistant
/// that went wrong.
///
/// Env form: `AI_MEMORY_ASSISTANT_CASES__ENABLED=true`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CaseSettings {
    /// `false` keeps nothing and creates no file.
    pub enabled: bool,
    /// Days after which a case is deleted.
    pub retention_days: u32,
    /// The most cases one day keeps, for the whole server.
    pub max_per_day: u32,
    /// A turn that takes longer than this is a case.
    pub slow_ms: u64,
}

impl Default for CaseSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            retention_days: 30,
            max_per_day: 50,
            slow_ms: 20_000,
        }
    }
}

impl CaseSettings {
    /// Refuse a limit of zero or one that is surely a typing mistake.
    ///
    /// # Errors
    /// The message names the key and what it takes.
    pub fn validate(&self) -> Result<(), String> {
        for (key, value, max) in [
            ("retention_days", u64::from(self.retention_days), 3_650),
            ("max_per_day", u64::from(self.max_per_day), 10_000),
            ("slow_ms", self.slow_ms, 3_600_000),
        ] {
            if !(1..=max).contains(&value) {
                return Err(format!(
                    "assistant_cases.{key} must be from 1 to {max}; got {value}"
                ));
            }
        }
        Ok(())
    }
}

/// Why a turn is a case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseReason {
    /// The turn ended in an error, its time limit included.
    Error,
    /// A call to the model was cut at its token limit.
    StepCut,
    /// The turn took longer than [`CaseSettings::slow_ms`].
    Slow,
    /// The turn answered without having found what was asked.
    NotFound,
}

impl CaseReason {
    /// The name in the file and in the API.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::StepCut => "step_cut",
            Self::Slow => "slow",
            Self::NotFound => "not_found",
        }
    }
}

/// Whose a case is, as it is compared. A person of the database is their id,
/// which a new person of the same name does not have. Any other identity is a
/// digest, so that no name stays in the file once the text is erased.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseOwner(String);

impl CaseOwner {
    /// A person of the database, however they signed in.
    #[must_use]
    pub fn user(id: UserId) -> Self {
        Self(format!("id:{id}"))
    }

    /// An identity the database does not have: the one a trusted proxy asserts.
    #[must_use]
    pub fn identity(identity: &IdentityKey) -> Self {
        let digest = Sha256::digest(identity.storage_key().as_bytes());
        let digest: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        Self(format!("actor:{digest}"))
    }
}

/// Which cases a caller may read and mark.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaseAccess {
    /// An administrator: all of them.
    All,
    /// A person: their own.
    Own(CaseOwner),
    /// A caller the server cannot name: none.
    Nothing,
}

impl CaseAccess {
    /// `(all, owner)` for `?1 OR owner = ?2`, where a null owner equals nothing.
    fn bound(&self) -> (bool, Option<&str>) {
        match self {
            Self::All => (true, None),
            Self::Own(CaseOwner(owner)) => (false, Some(owner)),
            Self::Nothing => (false, None),
        }
    }
}

/// One message of the conversation that was sent.
#[derive(Debug, Clone)]
pub struct CaseMessage {
    /// `user` or `assistant`.
    pub role: &'static str,
    /// The text of the message.
    pub text: String,
    /// How many images it had. The images are never kept.
    pub images: usize,
}

/// One step of the turn, in the order they started: a call to the model or a tool.
#[derive(Debug, Clone, Default)]
pub struct CaseStep {
    /// `model` or `tool`.
    pub kind: &'static str,
    /// Which call it was, or the name of the tool.
    pub name: String,
    /// The arguments of a tool, as JSON text.
    pub arguments: Option<String>,
    /// How long it took.
    pub duration_ms: u64,
    /// How it ended.
    pub end: String,
    /// The kind of failure of a call to the model.
    pub error_class: Option<&'static str>,
    /// Tokens of the prompt, when the provider told.
    pub input_tokens: Option<u32>,
    /// Tokens written, when the provider told.
    pub output_tokens: Option<u32>,
    /// What the model had written when the call was cut or failed.
    pub written: Option<String>,
    /// The page a tool read, by name.
    pub page: Option<String>,
}

/// What a turn hands over, before any filter.
#[derive(Debug, Clone)]
pub struct CaseDraft {
    /// Whose it is. `None` for a caller the server cannot name.
    pub owner: Option<CaseOwner>,
    /// The name of who asked, for a person to read.
    pub asker: Option<String>,
    /// Workspace and project that were open.
    pub scope: Option<(String, String)>,
    /// When the turn started.
    pub at: Timestamp,
    /// Every reason, at least one.
    pub reasons: Vec<CaseReason>,
    /// The version of the engine.
    pub version: &'static str,
    /// The model of the turn.
    pub model: String,
    /// How long the turn took.
    pub duration_ms: u64,
    /// How much of that was the model.
    pub model_ms: u64,
    /// How much of that was the wait for a place to call the model.
    pub admission_wait_ms: u64,
    /// The last question.
    pub question: CaseMessage,
    /// The conversation before it.
    pub conversation: Vec<CaseMessage>,
    /// What the last question mentions with "@", by name.
    pub mentions: Vec<String>,
    /// The steps of the turn.
    pub steps: Vec<CaseStep>,
    /// The answer, when there was one.
    pub answer: Option<String>,
    /// The code of the error, when there was one.
    pub error: Option<String>,
}

/// Scrubs each text of a case and charges it to one limit.
struct Filter<'a> {
    sanitizer: &'a Sanitizer,
    left: usize,
    cut: bool,
}

impl Filter<'_> {
    /// `text` without secrets, within `max` bytes and what is left for the case.
    /// The scrub comes first: half a secret would match no pattern.
    fn text(&mut self, text: &str, max: usize) -> String {
        let mut text = self.sanitizer.scrub(text);
        let room = max.min(self.left);
        let (mut used, mut end) = (0, text.len());
        for (at, letter) in text.char_indices() {
            // What the letter takes in JSON.
            let size = match letter {
                '"' | '\\' | '\n' | '\r' | '\t' => 2,
                letter if letter.is_control() => 6,
                letter => letter.len_utf8(),
            };
            if used + size > room {
                (end, self.cut) = (at, true);
                break;
            }
            used += size;
        }
        text.truncate(end);
        self.left -= used;
        text
    }

    fn optional(&mut self, text: Option<&String>, max: usize) -> Option<String> {
        text.map(|text| self.text(text, max))
    }

    /// The first [`MAX_ENTRIES`] of a list.
    fn first<'l, T>(&mut self, list: &'l [T]) -> &'l [T] {
        self.cut |= list.len() > MAX_ENTRIES;
        &list[..list.len().min(MAX_ENTRIES)]
    }
}

impl CaseDraft {
    /// The text of the case as it is stored. What explains the failure takes its
    /// room first and the oldest message last.
    fn into_body(self, sanitizer: &Sanitizer) -> Value {
        let mut filter = Filter {
            sanitizer,
            left: CASE_MAX_BYTES - STRUCTURE_BYTES,
            cut: false,
        };
        let asker = filter.optional(self.asker.as_ref(), NAME_BYTES);
        let (workspace, project) = self.scope.unzip();
        let workspace = filter.optional(workspace.as_ref(), NAME_BYTES);
        let project = filter.optional(project.as_ref(), NAME_BYTES);
        let message = |filter: &mut Filter<'_>, message: &CaseMessage| {
            json!({
                "role": message.role,
                "text": filter.text(&message.text, LONG_TEXT_BYTES),
                "images": message.images,
            })
        };
        let question = message(&mut filter, &self.question);
        let error = filter.optional(self.error.as_ref(), NAME_BYTES);
        let mut pages: Vec<String> = Vec::new();
        let steps: Vec<Value> = filter
            .first(&self.steps)
            .iter()
            .map(|step| {
                let page = filter.optional(step.page.as_ref(), PATH_BYTES);
                if let Some(page) = page.filter(|page| !pages.contains(page)) {
                    pages.push(page);
                }
                json!({
                    "kind": step.kind,
                    "name": filter.text(&step.name, NAME_BYTES),
                    "arguments": filter.optional(step.arguments.as_ref(), ARGUMENTS_BYTES),
                    "duration_ms": step.duration_ms,
                    "end": filter.text(&step.end, NAME_BYTES),
                    "error_class": step.error_class,
                    "input_tokens": step.input_tokens,
                    "output_tokens": step.output_tokens,
                    "written": filter.optional(step.written.as_ref(), WRITTEN_BYTES),
                })
            })
            .collect();
        let answer = filter.optional(self.answer.as_ref(), LONG_TEXT_BYTES);
        let mentions: Vec<String> = filter
            .first(&self.mentions)
            .iter()
            .map(|name| filter.text(name, PATH_BYTES))
            .collect();
        let newest: Vec<CaseMessage> = self.conversation.into_iter().rev().collect();
        let mut conversation: Vec<Value> = filter
            .first(&newest)
            .iter()
            .map(|earlier| message(&mut filter, earlier))
            .collect();
        conversation.reverse();
        json!({
            "asker": asker,
            "workspace": workspace,
            "project": project,
            "question": question,
            "conversation": conversation,
            "mentions": mentions,
            "steps": steps,
            "pages_read": pages,
            "answer": answer,
            "error": error,
            "truncated": filter.cut,
        })
    }
}

/// What became of a case that was handed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaseOutcome {
    /// It is in the file.
    Recorded,
    /// The day already has [`CaseSettings::max_per_day`]; it was only counted.
    Discarded,
    /// Its person was deleted meanwhile, or the server keeps no cases.
    Refused,
}

/// A case without what was written in it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CaseSummary {
    /// The id.
    pub id: String,
    /// When the turn started, ISO-8601.
    pub at: String,
    /// Every reason.
    pub reasons: Vec<String>,
    /// The version of the engine.
    pub version: String,
    /// The model of the turn.
    pub model: String,
    /// How long the turn took.
    pub duration_ms: i64,
    /// How much of that was the model.
    pub model_ms: i64,
    /// How much of that was the wait for a place to call the model.
    pub admission_wait_ms: i64,
    /// When it was marked as analyzed, ISO-8601. Its text is gone since then.
    pub analyzed_at: Option<String>,
    /// Who asked. `None` once analyzed.
    pub asker: Option<String>,
    /// The workspace that was open. `None` once analyzed.
    pub workspace: Option<String>,
    /// The project that was open. `None` once analyzed.
    pub project: Option<String>,
}

/// One case.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CaseDetail {
    /// What the list has too.
    #[serde(flatten)]
    pub summary: CaseSummary,
    /// The text. `None` once analyzed.
    pub case: Option<Value>,
}

/// The cases of one day, for the whole server.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct CaseDay {
    /// Cases that were kept.
    pub recorded: i64,
    /// Cases over [`CaseSettings::max_per_day`], which were not.
    pub discarded: i64,
}

/// One page of the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CasePage {
    /// The newest first.
    pub cases: Vec<CaseSummary>,
    /// Where the next page starts.
    pub next_cursor: Option<String>,
    /// The count of today, in UTC.
    pub today: CaseDay,
}

/// The place of a case in the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseCursor(i64, String);

impl CaseCursor {
    /// Read the text of [`CasePage::next_cursor`]. `None` when it is not one.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let (at, id) = text.split_once('.')?;
        let id = uuid::Uuid::parse_str(id).ok()?;
        Some(Self(at.parse().ok()?, id.to_string()))
    }
}

/// The cases file, open.
pub struct AssistantCases {
    settings: CaseSettings,
    sanitizer: Sanitizer,
    conn: Mutex<Connection>,
}

impl std::fmt::Debug for AssistantCases {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssistantCases")
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}

impl AssistantCases {
    /// Where the file is.
    #[must_use]
    pub fn path(data_dir: &Path) -> PathBuf {
        data_dir.join(CASES_DIR).join(CASES_FILE)
    }

    /// Open the file, creating it when the server keeps cases. When it does not,
    /// a file left from when it did is still opened, so that its cases leave on
    /// time and with their person; without one the answer is `None` and nothing
    /// is created.
    ///
    /// # Errors
    /// The file cannot be created or read, or a newer version wrote it.
    pub fn open(
        data_dir: &Path,
        settings: CaseSettings,
        sanitizer: Sanitizer,
    ) -> StoreResult<Option<Self>> {
        let path = Self::path(data_dir);
        if settings.enabled {
            crate::create_private_dir_all(&data_dir.join(CASES_DIR))?;
            crate::create_private_file_if_missing(&path)?;
        } else if !path.exists() {
            return Ok(None);
        }
        let mut conn = Connection::open(&path)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.set_transaction_behavior(TransactionBehavior::Immediate);
        // See the module: neither a log nor a temporary file keeps a copy.
        conn.pragma_update(None, "journal_mode", "DELETE")?;
        conn.pragma_update(None, "temp_store", "MEMORY")?;
        conn.pragma_update(None, "secure_delete", "ON")?;
        let tx = conn.transaction()?;
        match tx.query_row("PRAGMA user_version", [], |row| row.get(0))? {
            0 => tx.execute_batch(SCHEMA)?,
            SCHEMA_VERSION => {}
            newer => {
                return Err(StoreError::InvalidState(format!(
                    "the assistant cases file has version {newer}, and this build reads \
                     {SCHEMA_VERSION}"
                )));
            }
        }
        tx.commit()?;
        Ok(Some(Self {
            settings,
            sanitizer,
            conn: Mutex::new(conn),
        }))
    }

    /// What the operator set.
    #[must_use]
    pub fn settings(&self) -> CaseSettings {
        self.settings
    }

    /// The oldest start a case may have.
    fn cutoff_us(&self) -> i64 {
        Timestamp::now().as_microsecond() - i64::from(self.settings.retention_days) * DAY_US
    }

    /// Keep a case. Blocks: it filters the text and writes the file.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn record(&self, draft: CaseDraft) -> StoreResult<CaseOutcome> {
        if !self.settings.enabled {
            return Ok(CaseOutcome::Refused);
        }
        let owner = draft.owner.clone().map(|CaseOwner(owner)| owner);
        let reasons: Vec<&str> = draft.reasons.iter().map(|reason| reason.as_str()).collect();
        let (at_us, version) = (draft.at.as_microsecond(), draft.version);
        let millis = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
        let (duration, model_time, wait) = (
            millis(draft.duration_ms),
            millis(draft.model_ms),
            millis(draft.admission_wait_ms),
        );
        let model = self.sanitizer.scrub(&draft.model);
        let body = draft.into_body(&self.sanitizer).to_string();

        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        let removed: bool = tx.query_row(
            "SELECT EXISTS (SELECT 1 FROM removed_owners WHERE owner = ?1)",
            params![owner],
            |row| row.get(0),
        )?;
        if removed {
            return Ok(CaseOutcome::Refused);
        }
        let today = today();
        let kept = day_of(&tx, &today)?.recorded < i64::from(self.settings.max_per_day);
        tx.execute(
            "INSERT INTO days (day, recorded, discarded) VALUES (?1, ?2, ?3) \
             ON CONFLICT (day) DO UPDATE SET recorded = recorded + ?2, \
                 discarded = discarded + ?3",
            params![today, i64::from(kept), i64::from(!kept)],
        )?;
        if kept {
            tx.execute(
                "INSERT INTO cases (id, at_us, owner, reasons, version, model, duration_ms, \
                     model_ms, admission_wait_ms, body) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![
                    uuid::Uuid::now_v7().to_string(),
                    at_us,
                    owner,
                    reasons.join(","),
                    version,
                    model,
                    duration,
                    model_time,
                    wait,
                    body
                ],
            )?;
        }
        tx.commit()?;
        Ok(if kept {
            CaseOutcome::Recorded
        } else {
            CaseOutcome::Discarded
        })
    }

    /// The cases the caller may read, the newest first, without their text.
    ///
    /// # Errors
    /// The file cannot be read.
    pub async fn list(
        self: &Arc<Self>,
        access: CaseAccess,
        after: Option<CaseCursor>,
        limit: usize,
    ) -> StoreResult<CasePage> {
        self.blocking(move |cases| {
            let conn = cases.conn.lock();
            let (all, owner) = access.bound();
            let CaseCursor(at, id) = after.unwrap_or(CaseCursor(i64::MAX, String::new()));
            let mut found = conn
                .prepare_cached(&format!(
                    "SELECT {SUMMARY}, at_us FROM cases \
                     WHERE (?1 OR owner = ?2) AND at_us >= ?3 AND (at_us, id) < (?4, ?5) \
                     ORDER BY at_us DESC, id DESC LIMIT ?6"
                ))?
                .query_map(
                    params![
                        all,
                        owner,
                        cases.cutoff_us(),
                        at,
                        id,
                        i64::try_from(limit + 1).unwrap_or(i64::MAX)
                    ],
                    |row| Ok((summary(row)?, row.get::<_, i64>(SUMMARY_COLUMNS)?)),
                )?
                .collect::<Result<Vec<_>, _>>()?;
            let more = found.len() > limit;
            found.truncate(limit);
            let last = found.last().filter(|_| more);
            Ok(CasePage {
                next_cursor: last.map(|(case, at)| format!("{at}.{}", case.id)),
                cases: found.into_iter().map(|(case, _)| case).collect(),
                today: day_of(&conn, &today())?,
            })
        })
        .await
    }

    /// One case. `None` when there is none or the caller may not read it.
    ///
    /// # Errors
    /// The file cannot be read.
    pub async fn get(
        self: &Arc<Self>,
        access: CaseAccess,
        id: String,
    ) -> StoreResult<Option<CaseDetail>> {
        self.blocking(move |cases| cases.find(&cases.conn.lock(), &access, &id))
            .await
    }

    fn find(
        &self,
        conn: &Connection,
        access: &CaseAccess,
        id: &str,
    ) -> StoreResult<Option<CaseDetail>> {
        let (all, owner) = access.bound();
        let found = conn
            .query_row(
                &format!(
                    "SELECT {SUMMARY}, body FROM cases \
                     WHERE id = ?1 AND (?2 OR owner = ?3) AND at_us >= ?4"
                ),
                params![id, all, owner, self.cutoff_us()],
                |row| {
                    Ok((
                        summary(row)?,
                        row.get::<_, Option<String>>(SUMMARY_COLUMNS)?,
                    ))
                },
            )
            .optional()?;
        Ok(found.map(|(summary, body)| CaseDetail {
            summary,
            case: body.and_then(|body| serde_json::from_str(&body).ok()),
        }))
    }

    /// Mark a case as analyzed, which erases its text. Marking it again changes
    /// nothing. `None` when there is none or the caller may not read it.
    ///
    /// # Errors
    /// The file cannot be written.
    pub async fn mark_analyzed(
        self: &Arc<Self>,
        access: CaseAccess,
        id: String,
    ) -> StoreResult<Option<CaseDetail>> {
        self.blocking(move |cases| {
            let mut conn = cases.conn.lock();
            let tx = conn.transaction()?;
            let (all, owner) = access.bound();
            tx.execute(
                "UPDATE cases SET body = NULL, analyzed_at_us = COALESCE(analyzed_at_us, ?5) \
                 WHERE id = ?1 AND (?2 OR owner = ?3) AND at_us >= ?4",
                params![
                    id,
                    all,
                    owner,
                    cases.cutoff_us(),
                    Timestamp::now().as_microsecond()
                ],
            )?;
            let marked = cases.find(&tx, &access, &id)?;
            tx.commit()?;
            Ok(marked)
        })
        .await
    }

    /// Delete the cases of a person who was deleted, also those of a turn that is
    /// still running. `username` covers what they asked through a proxy.
    ///
    /// # Errors
    /// The file cannot be written.
    pub async fn forget_user(self: &Arc<Self>, id: UserId, username: &str) -> StoreResult<()> {
        let by_name = CaseOwner::identity(&IdentityKey::User(username.to_owned()));
        self.blocking(move |cases| {
            cases.forget(&CaseOwner::user(id))?;
            // The name may be used again, so only the id stays refused.
            let conn = cases.conn.lock();
            conn.execute("DELETE FROM cases WHERE owner = ?1", params![by_name.0])?;
            Ok(())
        })
        .await
    }

    fn forget(&self, CaseOwner(owner): &CaseOwner) -> StoreResult<()> {
        let mut conn = self.conn.lock();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM cases WHERE owner = ?1", params![owner])?;
        tx.execute(
            "INSERT OR IGNORE INTO removed_owners (owner, at_us) VALUES (?1, ?2)",
            params![owner, Timestamp::now().as_microsecond()],
        )?;
        tx.commit()?;
        Ok(())
    }

    /// Delete what is past its period, and the cases of people who are not in
    /// `users` any more, whichever way they left.
    ///
    /// # Errors
    /// The file cannot be written, or the main database cannot be read.
    pub async fn sweep(self: &Arc<Self>, users: &ReaderPool) -> StoreResult<()> {
        let owners = self
            .blocking(|cases| {
                let mut conn = cases.conn.lock();
                let cutoff = cases.cutoff_us();
                let tx = conn.transaction()?;
                tx.execute("DELETE FROM cases WHERE at_us < ?1", params![cutoff])?;
                tx.execute(
                    "DELETE FROM removed_owners WHERE at_us < ?1",
                    params![cutoff],
                )?;
                let oldest = Timestamp::from_microsecond(cutoff).map_or_else(|_| today(), day);
                tx.execute("DELETE FROM days WHERE day < ?1", params![oldest])?;
                tx.commit()?;
                let owners = conn
                    .prepare("SELECT DISTINCT owner FROM cases WHERE owner LIKE 'id:%'")?
                    .query_map([], |row| row.get(0))?
                    .collect::<Result<Vec<String>, _>>()?;
                Ok(owners)
            })
            .await?;
        for owner in owners {
            let id = owner.strip_prefix("id:").and_then(|id| id.parse().ok());
            let Some(id) = id else { continue };
            if users.find_user_by_id(id).await?.is_none() {
                self.blocking(move |cases| cases.forget(&CaseOwner(owner)))
                    .await?;
            }
        }
        Ok(())
    }

    /// [`Self::sweep`] now and then every `period`, for as long as it is polled.
    pub async fn keep_swept(self: Arc<Self>, users: ReaderPool, period: Duration) {
        let mut ticks = tokio::time::interval(period);
        ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            ticks.tick().await;
            if let Err(error) = self.sweep(&users).await {
                tracing::warn!(%error, "assistant cases could not be swept; trying again later");
            }
        }
    }

    async fn blocking<T: Send + 'static>(
        self: &Arc<Self>,
        work: impl FnOnce(&Self) -> StoreResult<T> + Send + 'static,
    ) -> StoreResult<T> {
        let cases = Arc::clone(self);
        tokio::task::spawn_blocking(move || work(&cases))
            .await
            .map_err(|_| {
                StoreError::InvalidState("the assistant cases task did not finish".to_owned())
            })?
    }
}

/// The columns of a [`CaseSummary`], in the order [`summary`] reads them.
const SUMMARY: &str = "id, at_us, reasons, version, model, duration_ms, model_ms, \
     admission_wait_ms, analyzed_at_us, json_extract(body, '$.asker'), \
     json_extract(body, '$.workspace'), json_extract(body, '$.project')";
const SUMMARY_COLUMNS: usize = 12;

fn summary(row: &rusqlite::Row<'_>) -> rusqlite::Result<CaseSummary> {
    let time = |us: i64| {
        Timestamp::from_microsecond(us).map_or_else(|_| String::new(), |at| at.to_string())
    };
    let reasons: String = row.get(2)?;
    Ok(CaseSummary {
        id: row.get(0)?,
        at: time(row.get(1)?),
        reasons: reasons.split(',').map(str::to_owned).collect(),
        version: row.get(3)?,
        model: row.get(4)?,
        duration_ms: row.get(5)?,
        model_ms: row.get(6)?,
        admission_wait_ms: row.get(7)?,
        analyzed_at: row.get::<_, Option<i64>>(8)?.map(time),
        asker: row.get(9)?,
        workspace: row.get(10)?,
        project: row.get(11)?,
    })
}

fn day(at: Timestamp) -> String {
    at.strftime("%Y-%m-%d").to_string()
}

/// Today, in UTC.
fn today() -> String {
    day(Timestamp::now())
}

fn day_of(conn: &Connection, day: &str) -> StoreResult<CaseDay> {
    let found = conn
        .query_row(
            "SELECT recorded, discarded FROM days WHERE day = ?1",
            params![day],
            |row| {
                Ok(CaseDay {
                    recorded: row.get(0)?,
                    discarded: row.get(1)?,
                })
            },
        )
        .optional()?;
    Ok(found.unwrap_or_default())
}
