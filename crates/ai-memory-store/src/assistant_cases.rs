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
//! file too: `secure_delete` writes zeros over it, `auto_vacuum` leaves no free
//! page behind, and the file has a rollback journal, deleted at every commit,
//! instead of a write-ahead log that would keep a copy. A free page is not in the
//! journal: a server that fell between the write and the end of the journal would
//! undo a case and leave its text there.
//!
//! One thread has the file open and does all the work on it, so that a file that
//! somebody else holds makes nobody but that thread wait. The turns that wait for
//! it are few and counted: see [`AssistantCases::submit`].

mod page_text;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use ai_memory_core::{ActorContext, AuthLevel, Capability, IdentityKey, Sanitizer, UserId};
use jiff::Timestamp;
use parking_lot::{Condvar, Mutex};
use rusqlite::{Connection, OptionalExtension as _, TransactionBehavior, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tokio::sync::oneshot;

use self::page_text::Pages;
pub use self::page_text::left_out;
use crate::{ReaderPool, StoreError, StoreResult};

/// The directory of the file, directly under the data directory. Backups leave
/// it out and a reset wipes it.
pub const CASES_DIR: &str = "cases";
const CASES_FILE: &str = "assistant-cases.sqlite";
const SCHEMA_VERSION: i64 = 2;
/// Turns that wait for the file. The others are only counted.
const WAITING_TURNS: usize = 16;
/// Requests that wait for the file.
const WAITING_REQUESTS: usize = 32;
/// How long a request waits for its answer, and the file for whoever holds it.
const PATIENCE: Duration = Duration::from_secs(5);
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
    minor INTEGER NOT NULL DEFAULT 0,
    discarded INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE removed_owners (owner TEXT PRIMARY KEY, at_us INTEGER NOT NULL);
PRAGMA user_version = 2;
";

/// What the first version lacked.
const FROM_THE_FIRST: &str = "
ALTER TABLE days ADD COLUMN minor INTEGER NOT NULL DEFAULT 0;
PRAGMA user_version = 2;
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
    /// The most cases one day keeps, for the whole server. Those that are only
    /// slow or without what was asked take at most half, so that they do not
    /// crowd out the errors.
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

    /// Whether it leaves room for the others when the day has little.
    const fn is_minor(self) -> bool {
        matches!(self, Self::Slow | Self::NotFound)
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

    /// Whose a case is when this caller asks, from what the sign-in resolved and
    /// never from what the caller says. The root key has a name that the operator
    /// chose, and a proxy may name a person the same: its cases are nobody's, and
    /// administrators read them.
    #[must_use]
    pub fn of_caller(
        level: Option<AuthLevel>,
        user: Option<UserId>,
        actor: Option<&ActorContext>,
    ) -> Option<Self> {
        let named = actor.filter(|_| level != Some(AuthLevel::Root));
        let identity = named.and_then(ActorContext::identity_key);
        user.map(Self::user)
            .or_else(|| identity.as_ref().map(Self::identity))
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
    /// The one rule of who reads which cases, for the routes and for the MCP tool:
    /// an administrator all of them, anybody else their own, and a caller without a
    /// name none. `distinguishes_operators` is
    /// [`ReaderPool::distinguishes_operators`], read for this request.
    #[must_use]
    pub fn of_caller(
        level: AuthLevel,
        distinguishes_operators: bool,
        user: Option<UserId>,
        actor: Option<&ActorContext>,
    ) -> Self {
        if level
            .authorize(Capability::Admin, distinguishes_operators)
            .is_ok()
        {
            return Self::All;
        }
        CaseOwner::of_caller(Some(level), user, actor).map_or(Self::Nothing, Self::Own)
    }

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
    /// The pages that the turn read or was about to write. Never kept: what the
    /// model wrote is compared with them, and a copy is left out.
    pub page_texts: Vec<String>,
}

/// Scrubs each text of a case and charges it to one limit.
struct Filter<'a> {
    sanitizer: &'a Sanitizer,
    pages: Pages,
    left: usize,
    cut: bool,
}

impl Filter<'_> {
    /// `text` without secrets, within `max` bytes and what is left for the case.
    /// The scrub comes first: half a secret would match no pattern.
    fn text(&mut self, text: &str, max: usize) -> String {
        let text = self.sanitizer.scrub(text);
        self.within(text, max)
    }

    /// The same for a text of the model, which may repeat a page. The copy leaves
    /// after the scrub too, or it could take half a secret with it.
    fn of_the_model(&mut self, text: &str, max: usize) -> String {
        let text = self.pages.left_out_of(self.sanitizer.scrub(text));
        self.within(text, max)
    }

    fn within(&mut self, mut text: String, max: usize) -> String {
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

    fn optional_of_the_model(&mut self, text: Option<&String>, max: usize) -> Option<String> {
        text.map(|text| self.of_the_model(text, max))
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
            pages: Pages::of(&self.page_texts),
            left: CASE_MAX_BYTES - STRUCTURE_BYTES,
            cut: false,
        };
        let asker = filter.optional(self.asker.as_ref(), NAME_BYTES);
        let (workspace, project) = self.scope.unzip();
        let workspace = filter.optional(workspace.as_ref(), NAME_BYTES);
        let project = filter.optional(project.as_ref(), NAME_BYTES);
        let message = |filter: &mut Filter<'_>, message: &CaseMessage| {
            // What the person pasted is theirs; an earlier answer is the model's.
            let text = if message.role == "user" {
                filter.text(&message.text, LONG_TEXT_BYTES)
            } else {
                filter.of_the_model(&message.text, LONG_TEXT_BYTES)
            };
            json!({
                "role": message.role,
                "text": text,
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
                    "name": filter.of_the_model(&step.name, NAME_BYTES),
                    "arguments": filter.optional_of_the_model(step.arguments.as_ref(), ARGUMENTS_BYTES),
                    "duration_ms": step.duration_ms,
                    "end": filter.text(&step.end, NAME_BYTES),
                    "error_class": step.error_class,
                    "input_tokens": step.input_tokens,
                    "output_tokens": step.output_tokens,
                    "written": filter.optional_of_the_model(step.written.as_ref(), WRITTEN_BYTES),
                })
            })
            .collect();
        let answer = filter.optional_of_the_model(self.answer.as_ref(), LONG_TEXT_BYTES);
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
enum CaseOutcome {
    /// It is in the file.
    Recorded,
    /// The day has no room for it; it was only counted.
    Discarded,
    /// Its person was deleted meanwhile, or its period ended.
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
    /// Cases that were not: over [`CaseSettings::max_per_day`], or while the file
    /// could not take them.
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

impl CasePage {
    /// The page as the routes and the MCP tool answer it. How much everybody asked
    /// is not for everybody, so only an administrator gets the count.
    #[must_use]
    pub fn into_answer(self, access: &CaseAccess) -> Value {
        let mut answer = json!({ "cases": self.cases, "next_cursor": self.next_cursor });
        if *access == CaseAccess::All {
            answer["today"] = json!(self.today);
        }
        answer
    }
}

/// `text` as the id of a case is written, whichever way the UUID came. `None` when it
/// is not one.
#[must_use]
pub fn case_id(text: &str) -> Option<String> {
    uuid::Uuid::parse_str(text).ok().map(|id| id.to_string())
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

/// The cases of the server. The file belongs to a thread of its own, which ends
/// when this is dropped, after the turns that were waiting.
pub struct AssistantCases {
    settings: CaseSettings,
    shared: Arc<Shared>,
}

impl std::fmt::Debug for AssistantCases {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssistantCases")
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}

impl Drop for AssistantCases {
    fn drop(&mut self) {
        self.shared.waiting.lock().closed = true;
        self.shared.wake.notify_one();
    }
}

/// What waits for the thread.
#[derive(Default)]
struct Shared {
    waiting: Mutex<Waiting>,
    wake: Condvar,
}

#[derive(Default)]
struct Waiting {
    /// Before the turns: somebody waits for each of them.
    requests: VecDeque<Request>,
    turns: VecDeque<CaseDraft>,
    /// Turns that were left out and are in no day of the file yet.
    discarded: i64,
    /// Who waits for everything above to be done.
    settled: Vec<oneshot::Sender<()>>,
    closed: bool,
}

/// Work on the file, if it is open.
type Request = Box<dyn FnOnce(&mut Keeper) + Send>;

impl AssistantCases {
    /// Where the file is.
    #[must_use]
    pub fn path(data_dir: &Path) -> PathBuf {
        data_dir.join(CASES_DIR).join(CASES_FILE)
    }

    /// Start keeping cases. When the server does not, a file left from when it did
    /// is still taken care of, so that its cases leave on time and with their
    /// person; without one the answer is `None` and nothing is created.
    ///
    /// This does not wait for the file. One that does not open is tried again at
    /// every [`Self::sweep`], and until then the cases are unavailable.
    ///
    /// # Errors
    /// The thread cannot be started.
    pub fn open(
        data_dir: &Path,
        settings: CaseSettings,
        sanitizer: Sanitizer,
    ) -> StoreResult<Option<Self>> {
        let path = Self::path(data_dir);
        if !settings.enabled && !path.exists() {
            return Ok(None);
        }
        let shared = Arc::<Shared>::default();
        let mut keeper = Keeper {
            path,
            settings,
            sanitizer,
            conn: None,
            owed: Vec::new(),
            shared: Arc::clone(&shared),
        };
        std::thread::Builder::new()
            .name("assistant-cases".to_owned())
            .spawn(move || keeper.run())?;
        Ok(Some(Self { settings, shared }))
    }

    /// What the operator set.
    #[must_use]
    pub fn settings(&self) -> CaseSettings {
        self.settings
    }

    /// Hand a case over. It never waits: a turn that finds too many others
    /// waiting for the file is only counted.
    pub fn submit(&self, draft: CaseDraft) {
        if !self.settings.enabled {
            return;
        }
        let mut waiting = self.shared.waiting.lock();
        if waiting.turns.len() < WAITING_TURNS {
            waiting.turns.push_back(draft);
            drop(waiting);
            self.shared.wake.notify_one();
        } else {
            waiting.discarded += 1;
            drop(waiting);
            tracing::warn!("assistant case discarded: too many wait for the file");
        }
    }

    /// Wait until every case handed over so far is in the file or was left out.
    pub async fn settle(&self) {
        let (done, wait) = oneshot::channel();
        self.shared.waiting.lock().settled.push(done);
        self.shared.wake.notify_one();
        let _ = wait.await;
    }

    /// The cases the caller may read, the newest first, without their text.
    ///
    /// # Errors
    /// The file cannot be read.
    pub async fn list(
        &self,
        access: CaseAccess,
        after: Option<CaseCursor>,
        limit: usize,
    ) -> StoreResult<CasePage> {
        self.ask(move |conn, cutoff| {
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
                        cutoff,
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
                today: day_of(conn, &today())?.0,
            })
        })
        .await
    }

    /// One case. `None` when there is none or the caller may not read it.
    ///
    /// # Errors
    /// The file cannot be read.
    pub async fn get(&self, access: CaseAccess, id: String) -> StoreResult<Option<CaseDetail>> {
        self.ask(move |conn, cutoff| find(conn, cutoff, &access, &id))
            .await
    }

    /// Mark a case as analyzed, which erases its text. Marking it again changes
    /// nothing. `None` when there is none or the caller may not read it.
    ///
    /// # Errors
    /// The file cannot be written.
    pub async fn mark_analyzed(
        &self,
        access: CaseAccess,
        id: String,
    ) -> StoreResult<Option<CaseDetail>> {
        self.ask(move |conn, cutoff| {
            let tx = conn.transaction()?;
            let (all, owner) = access.bound();
            tx.execute(
                "UPDATE cases SET body = NULL, analyzed_at_us = COALESCE(analyzed_at_us, ?5) \
                 WHERE id = ?1 AND (?2 OR owner = ?3) AND at_us >= ?4",
                params![id, all, owner, cutoff, Timestamp::now().as_microsecond()],
            )?;
            let marked = find(&tx, cutoff, &access, &id)?;
            tx.commit()?;
            Ok(marked)
        })
        .await
    }

    /// Delete the cases of a person who was deleted, also those of a turn that is
    /// still running or waits for the file. `username` covers what they asked
    /// through a proxy.
    ///
    /// # Errors
    /// The file cannot be written now. It is done before anything else once it can.
    pub async fn forget_user(&self, id: UserId, username: &str) -> StoreResult<()> {
        let id = CaseOwner::user(id);
        let name = CaseOwner::identity(&IdentityKey::User(username.to_owned()));
        // The name may be used again, so only the id stays refused.
        self.forget(vec![(id, true), (name, false)]).await
    }

    async fn forget(&self, owners: Vec<(CaseOwner, bool)>) -> StoreResult<()> {
        let (reply, answer) = oneshot::channel();
        {
            let mut waiting = self.shared.waiting.lock();
            waiting.turns.retain(|turn| {
                let whose = turn.owner.as_ref();
                !owners.iter().any(|(owner, _)| Some(owner) == whose)
            });
            // However many wait: a deletion is not one to leave out.
            waiting.requests.push_back(Box::new(move |keeper| {
                keeper.owed.extend(owners);
                let _ = reply.send(keeper.pay().map_err(unavailable));
            }));
        }
        self.shared.wake.notify_one();
        answered(answer).await
    }

    /// Delete what is past its period, and the cases of people who are not in
    /// `users` any more, whichever way they left. A file that did not open is
    /// tried again first.
    ///
    /// # Errors
    /// The file cannot be written, or the main database cannot be read.
    pub async fn sweep(&self, users: &ReaderPool) -> StoreResult<()> {
        let (reply, answer) = oneshot::channel();
        self.request(Box::new(move |keeper: &mut Keeper| {
            if keeper.conn.is_none() {
                keeper.open();
            }
            let _ = reply.send(keeper.work(purge));
        }))?;
        for owner in answered(answer).await? {
            let id = owner.strip_prefix("id:").and_then(|id| id.parse().ok());
            let Some(id) = id else { continue };
            if users.find_user_by_id(id).await?.is_none() {
                self.forget(vec![(CaseOwner(owner), true)]).await?;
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

    /// Have the thread do `work`, with the oldest start a case may have.
    async fn ask<T: Send + 'static>(
        &self,
        work: impl FnOnce(&mut Connection, i64) -> StoreResult<T> + Send + 'static,
    ) -> StoreResult<T> {
        let (reply, answer) = oneshot::channel();
        self.request(Box::new(move |keeper: &mut Keeper| {
            // Not when nobody waits for it any more.
            if !reply.is_closed() {
                let _ = reply.send(keeper.work(work));
            }
        }))?;
        answered(answer).await
    }

    fn request(&self, request: Request) -> StoreResult<()> {
        let mut waiting = self.shared.waiting.lock();
        if waiting.requests.len() >= WAITING_REQUESTS {
            return Err(StoreError::AssistantCasesUnavailable);
        }
        waiting.requests.push_back(request);
        drop(waiting);
        self.shared.wake.notify_one();
        Ok(())
    }
}

/// The answer of the thread, for as long as [`PATIENCE`] lasts.
async fn answered<T>(answer: oneshot::Receiver<StoreResult<T>>) -> StoreResult<T> {
    match tokio::time::timeout(PATIENCE, answer).await {
        Ok(Ok(answer)) => answer,
        Ok(Err(_)) | Err(_) => Err(StoreError::AssistantCasesUnavailable),
    }
}

/// Somebody else holding the file is no failure of it.
fn unavailable(error: StoreError) -> StoreError {
    use rusqlite::ErrorCode::{DatabaseBusy, DatabaseLocked};
    match &error {
        StoreError::Sqlite(cause)
            if matches!(
                cause.sqlite_error_code(),
                Some(DatabaseBusy | DatabaseLocked)
            ) =>
        {
            StoreError::AssistantCasesUnavailable
        }
        _ => error,
    }
}

/// The thread that has the file.
struct Keeper {
    path: PathBuf,
    settings: CaseSettings,
    sanitizer: Sanitizer,
    /// `None` until the file opens.
    conn: Option<Connection>,
    /// People whose cases are still to be deleted, and whether they stay refused.
    /// Nothing else is done to the file before that.
    owed: Vec<(CaseOwner, bool)>,
    shared: Arc<Shared>,
}

impl Keeper {
    fn run(&mut self) {
        self.open();
        let shared = Arc::clone(&self.shared);
        loop {
            let mut waiting = shared.waiting.lock();
            if let Some(request) = waiting.requests.pop_front() {
                drop(waiting);
                request(self);
            } else if let Some(turn) = waiting.turns.pop_front() {
                drop(waiting);
                self.keep(turn);
            } else {
                for settled in waiting.settled.drain(..) {
                    let _ = settled.send(());
                }
                if waiting.closed {
                    return;
                }
                shared.wake.wait(&mut waiting);
            }
        }
    }

    /// Open the file, or say in the log why not.
    fn open(&mut self) {
        match open_file(&self.path, self.settings.enabled) {
            Ok(conn) => self.conn = Some(conn),
            Err(error) => tracing::error!(
                %error,
                path = %self.path.display(),
                "the assistant cases file cannot be used; no case is kept until it can"
            ),
        }
    }

    /// The oldest start a case may have.
    fn cutoff_us(&self) -> i64 {
        Timestamp::now().as_microsecond() - i64::from(self.settings.retention_days) * DAY_US
    }

    /// Delete the cases of who is owed it.
    fn pay(&mut self) -> StoreResult<()> {
        let conn = self
            .conn
            .as_mut()
            .ok_or(StoreError::AssistantCasesUnavailable)?;
        if self.owed.is_empty() {
            return Ok(());
        }
        let tx = conn.transaction()?;
        for (CaseOwner(owner), stays_refused) in &self.owed {
            tx.execute("DELETE FROM cases WHERE owner = ?1", params![owner])?;
            if *stays_refused {
                tx.execute(
                    "INSERT OR IGNORE INTO removed_owners (owner, at_us) VALUES (?1, ?2)",
                    params![owner, Timestamp::now().as_microsecond()],
                )?;
            }
        }
        tx.commit()?;
        self.owed.clear();
        Ok(())
    }

    /// Do `work` on the file once nothing is owed and the turns left out are in
    /// their day.
    fn work<T>(
        &mut self,
        work: impl FnOnce(&mut Connection, i64) -> StoreResult<T>,
    ) -> StoreResult<T> {
        self.pay().map_err(unavailable)?;
        let cutoff = self.cutoff_us();
        let conn = self
            .conn
            .as_mut()
            .ok_or(StoreError::AssistantCasesUnavailable)?;
        let discarded = std::mem::take(&mut self.shared.waiting.lock().discarded);
        if discarded > 0
            && let Err(error) = count(conn, &today(), 0, 0, discarded)
        {
            self.shared.waiting.lock().discarded += discarded;
            return Err(unavailable(error));
        }
        work(conn, cutoff).map_err(unavailable)
    }

    /// Filter a turn and write it. Nobody waits for it: a failure is a warning,
    /// which has nothing of what was said, and one more in the count.
    fn keep(&mut self, draft: CaseDraft) {
        let (settings, sanitizer) = (self.settings, self.sanitizer.clone());
        let kept = self.work(move |conn, cutoff| record(conn, cutoff, settings, &sanitizer, draft));
        match kept {
            Ok(CaseOutcome::Recorded) => tracing::info!("assistant case recorded"),
            Ok(CaseOutcome::Discarded) => {
                tracing::info!("assistant case discarded: the day has no room for it");
            }
            Ok(CaseOutcome::Refused) => {}
            Err(error) => {
                self.shared.waiting.lock().discarded += 1;
                tracing::warn!(%error, "assistant case could not be recorded");
            }
        }
    }
}

fn open_file(path: &Path, create: bool) -> StoreResult<Connection> {
    if create {
        if let Some(folder) = path.parent() {
            crate::create_private_dir_all(folder)?;
        }
        crate::create_private_file_if_missing(path)?;
    }
    let mut conn = Connection::open(path)?;
    conn.busy_timeout(PATIENCE)?;
    conn.set_transaction_behavior(TransactionBehavior::Immediate);
    // See the module: no free page, log or temporary file keeps a copy. The first
    // one only holds for a file without tables, or from its next VACUUM on.
    conn.pragma_update(None, "auto_vacuum", "FULL")?;
    conn.pragma_update(None, "journal_mode", "DELETE")?;
    conn.pragma_update(None, "temp_store", "MEMORY")?;
    conn.pragma_update(None, "secure_delete", "ON")?;
    let tx = conn.transaction()?;
    match tx.query_row("PRAGMA user_version", [], |row| row.get(0))? {
        0 => tx.execute_batch(SCHEMA)?,
        1 => tx.execute_batch(FROM_THE_FIRST)?,
        SCHEMA_VERSION => {}
        newer => {
            return Err(StoreError::InvalidState(format!(
                "the assistant cases file has version {newer}, and this build reads \
                 {SCHEMA_VERSION}"
            )));
        }
    }
    tx.commit()?;
    // Asked of the file and not of its version: a server that stopped right here
    // before finishes it now.
    let full: i64 = conn.query_row("PRAGMA auto_vacuum", [], |row| row.get(0))?;
    if full != 1 {
        conn.execute_batch("VACUUM")?;
    }
    Ok(conn)
}

fn record(
    conn: &mut Connection,
    cutoff: i64,
    settings: CaseSettings,
    sanitizer: &Sanitizer,
    draft: CaseDraft,
) -> StoreResult<CaseOutcome> {
    let at_us = draft.at.as_microsecond();
    if at_us < cutoff {
        return Ok(CaseOutcome::Refused);
    }
    let owner = draft.owner.clone().map(|CaseOwner(owner)| owner);
    let minor = draft.reasons.iter().all(|reason| reason.is_minor());
    let reasons: Vec<&str> = draft.reasons.iter().map(|reason| reason.as_str()).collect();
    let version = draft.version;
    let millis = |value: u64| i64::try_from(value).unwrap_or(i64::MAX);
    let (duration, model_time, wait) = (
        millis(draft.duration_ms),
        millis(draft.model_ms),
        millis(draft.admission_wait_ms),
    );
    let mut model = sanitizer.scrub(&draft.model);
    model.truncate(model.floor_char_boundary(NAME_BYTES));
    let body = draft.into_body(sanitizer).to_string();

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
    let (day, minors) = day_of(&tx, &today)?;
    let most = i64::from(settings.max_per_day);
    let kept = day.recorded < most && (!minor || minors < most / 2);
    count(
        &tx,
        &today,
        i64::from(kept),
        i64::from(kept && minor),
        i64::from(!kept),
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

/// Delete what is past its period. The people of the database who still have a
/// case.
fn purge(conn: &mut Connection, cutoff: i64) -> StoreResult<Vec<String>> {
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
}

fn find(
    conn: &Connection,
    cutoff: i64,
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
            params![id, all, owner, cutoff],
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

/// Add to the counts of a day.
fn count(
    conn: &Connection,
    day: &str,
    recorded: i64,
    minor: i64,
    discarded: i64,
) -> StoreResult<()> {
    conn.execute(
        "INSERT INTO days (day, recorded, minor, discarded) VALUES (?1, ?2, ?3, ?4) \
         ON CONFLICT (day) DO UPDATE SET recorded = recorded + ?2, minor = minor + ?3, \
             discarded = discarded + ?4",
        params![day, recorded, minor, discarded],
    )?;
    Ok(())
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

/// The counts of a day, and how many of those kept were only minor.
fn day_of(conn: &Connection, day: &str) -> StoreResult<(CaseDay, i64)> {
    let found = conn
        .query_row(
            "SELECT recorded, discarded, minor FROM days WHERE day = ?1",
            params![day],
            |row| {
                let counts = CaseDay {
                    recorded: row.get(0)?,
                    discarded: row.get(1)?,
                };
                Ok((counts, row.get(2)?))
            },
        )
        .optional()?;
    Ok(found.unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The name of the model is outside the text, and has a limit of its own.
    #[tokio::test]
    async fn a_long_name_of_a_model_is_cut() {
        let tmp = tempfile::tempdir().unwrap();
        let settings = CaseSettings {
            enabled: true,
            ..CaseSettings::default()
        };
        let cases = AssistantCases::open(tmp.path(), settings, Sanitizer::builtin());
        let cases = cases.unwrap().unwrap();
        cases.submit(CaseDraft {
            owner: None,
            asker: None,
            scope: None,
            at: Timestamp::now(),
            reasons: vec![CaseReason::Error],
            version: "test",
            model: format!("a{}", "é".repeat(1_000)),
            duration_ms: 1,
            model_ms: 1,
            admission_wait_ms: 0,
            question: CaseMessage {
                role: "user",
                text: "asked".into(),
                images: 0,
            },
            conversation: Vec::new(),
            mentions: Vec::new(),
            steps: Vec::new(),
            answer: None,
            error: None,
            page_texts: Vec::new(),
        });
        cases.settle().await;
        let page = cases.list(CaseAccess::All, None, 1).await.unwrap();
        assert_eq!(page.cases[0].model, format!("a{}", "é".repeat(99)));
    }
}
