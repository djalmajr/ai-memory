//! What a turn of the assistant leaves behind when it goes wrong, and the routes
//! under `/api/v1/assistant/cases` that read it.
//!
//! A [`Recorder`] exists only on a server that keeps cases. It gathers in memory
//! what the turn does, and [`Recorder::finish`] decides whether that is a case.
//! The turn writes nothing: [`save`] does, once its last event has left. The
//! filter of secrets and the size limit are of
//! [`ai_memory_store::assistant_cases`], through which every text goes.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use ai_memory_core::{ActorContext, AuthLevel, Capability, UserId};
use ai_memory_llm::{ChatMessage, LlmError, Role, Usage};
use ai_memory_store::StoreError;
use ai_memory_store::assistant_cases::{
    AssistantCases, CaseAccess, CaseCursor, CaseDetail, CaseDraft, CaseMessage, CaseOwner,
    CaseReason, CaseStep,
};
use axum::Json;
use axum::extract::{Extension, Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use super::assistant_operations::Permissions;
use super::assistant_page_text as page_text;
use crate::state::WebState;

const DEFAULT_LIMIT: usize = 20;
const MAX_LIMIT: usize = 100;

// ---------------------------------------------------------------------------
// Recording
// ---------------------------------------------------------------------------

/// Who asked: whose the case is, and the name a person reads.
#[derive(Debug, Clone, Default)]
pub(super) struct Asker {
    owner: Option<CaseOwner>,
    name: Option<String>,
}

impl Asker {
    /// The root key has a name that the operator chose, and a proxy may name a
    /// person the same: its cases are nobody's, and administrators read them.
    pub(super) fn of(
        level: Option<AuthLevel>,
        user: Option<UserId>,
        actor: Option<&ActorContext>,
    ) -> Self {
        let named = actor.filter(|_| level != Some(AuthLevel::Root));
        let identity = named.and_then(ActorContext::identity_key);
        Self {
            owner: user
                .map(CaseOwner::user)
                .or_else(|| identity.as_ref().map(CaseOwner::identity)),
            name: actor.and_then(|actor| actor.user.clone().or_else(|| actor.sub.clone())),
        }
    }
}

/// How the turn ended, as far as a case is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Ending {
    Answered,
    /// With the code the person got.
    Failed(&'static str),
    /// The person left before the end, which is no case.
    Cancelled,
}

/// The times of a turn.
#[derive(Debug, Clone, Copy)]
pub(super) struct Times {
    pub(super) total: Duration,
    pub(super) model: Duration,
    pub(super) admission_wait: Duration,
}

/// What the turn says of itself while it runs.
#[derive(Default)]
struct Told {
    steps: Vec<CaseStep>,
    cut: bool,
    not_found: bool,
    answer: Option<String>,
    /// See [`CaseDraft::page_texts`].
    pages: Vec<String>,
}

/// Gathers one turn.
pub(super) struct Recorder {
    store: Arc<AssistantCases>,
    /// What is known before the first step. Its times, reasons and steps are
    /// filled in by [`Self::finish`].
    draft: CaseDraft,
    told: Mutex<Told>,
}

impl Recorder {
    /// `None` on a server that keeps no cases, which then pays nothing.
    pub(super) fn start(
        state: &WebState,
        asker: &Asker,
        scope: Option<(&str, &str)>,
        model: &str,
        conversation: &[ChatMessage],
        mentions: impl FnOnce() -> Vec<String>,
    ) -> Option<Self> {
        let store = Arc::clone(state.assistant_cases.as_ref()?);
        let mut messages: Vec<CaseMessage> = conversation
            .iter()
            .map(|message| CaseMessage {
                role: match message.role {
                    Role::User => "user",
                    _ => "assistant",
                },
                text: message.content.clone(),
                images: message.images.len(),
            })
            .collect();
        let question = messages.pop()?;
        Some(Self {
            store,
            draft: CaseDraft {
                owner: asker.owner.clone(),
                asker: asker.name.clone(),
                scope: scope.map(|(workspace, project)| (workspace.to_owned(), project.to_owned())),
                at: jiff::Timestamp::now(),
                reasons: Vec::new(),
                version: env!("CARGO_PKG_VERSION"),
                model: model.to_owned(),
                duration_ms: 0,
                model_ms: 0,
                admission_wait_ms: 0,
                question,
                conversation: messages,
                mentions: mentions(),
                steps: Vec::new(),
                answer: None,
                error: None,
                page_texts: Vec::new(),
            },
            told: Mutex::default(),
        })
    }

    fn told(&self) -> MutexGuard<'_, Told> {
        self.told.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The turn answers without what was asked.
    pub(super) fn found_nothing(&self) {
        self.told().not_found = true;
    }

    pub(super) fn answered(&self, text: &str) {
        self.told().answer = Some(text.to_owned());
    }

    fn step(&self, step: CaseStep) -> usize {
        let mut told = self.told();
        told.steps.push(step);
        told.steps.len() - 1
    }

    /// The case of this turn, with every reason it has. `None` when it has none
    /// or the person left.
    pub(super) fn finish(self, ending: Ending, times: Times) -> Option<Case> {
        let told = self
            .told
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        let slow = Duration::from_millis(self.store.settings().slow_ms);
        let error = match ending {
            Ending::Cancelled => return None,
            Ending::Failed(code) => Some(code),
            Ending::Answered => None,
        };
        let reasons: Vec<CaseReason> = [
            (error.is_some(), CaseReason::Error),
            (told.cut, CaseReason::StepCut),
            (times.total > slow, CaseReason::Slow),
            (error.is_none() && told.not_found, CaseReason::NotFound),
        ]
        .into_iter()
        .filter_map(|(holds, reason)| holds.then_some(reason))
        .collect();
        if reasons.is_empty() {
            return None;
        }
        Some(Case {
            store: self.store,
            draft: CaseDraft {
                reasons,
                duration_ms: millis(times.total),
                model_ms: millis(times.model),
                admission_wait_ms: millis(times.admission_wait),
                steps: told.steps,
                answer: told.answer,
                error: error.map(str::to_owned),
                page_texts: told.pages,
                ..self.draft
            },
        })
    }
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

/// A turn that goes to the file.
pub(super) struct Case {
    store: Arc<AssistantCases>,
    draft: CaseDraft,
}

/// Hand a case over to the thread that writes the file. It never waits.
pub(super) fn save(case: Case) {
    case.store.submit(case.draft);
}

/// One step while it runs. Dropping it takes its time, also when the turn drops
/// the step half way.
pub(super) struct StepLog<'a>(Option<(&'a Recorder, usize, Instant)>);

impl<'a> StepLog<'a> {
    pub(super) fn model(recorder: Option<&'a Recorder>, name: &str) -> Self {
        Self::start(recorder, || CaseStep {
            kind: "model",
            name: name.to_owned(),
            ..CaseStep::default()
        })
    }

    pub(super) fn tool(recorder: Option<&'a Recorder>, name: &str, args: &Value) -> Self {
        let mut pages = Vec::new();
        let log = Self::start(recorder, || CaseStep {
            kind: "tool",
            // The model may call one that does not exist.
            name: page_text::tool_name(name),
            arguments: Some(page_text::call(args, &mut pages)),
            ..CaseStep::default()
        });
        log.change(|told, _| told.pages.append(&mut pages));
        log
    }

    fn start(recorder: Option<&'a Recorder>, step: impl FnOnce() -> CaseStep) -> Self {
        Self(recorder.map(|recorder| {
            let step = CaseStep {
                // Until something says how it ended.
                end: "interrupted".to_owned(),
                ..step()
            };
            (recorder, recorder.step(step), Instant::now())
        }))
    }

    fn change(&self, change: impl FnOnce(&mut Told, usize)) {
        if let Some((recorder, at, _)) = self.0 {
            change(&mut recorder.told(), at);
        }
    }

    pub(super) fn end(&self, how: &str) {
        self.change(|told, at| told.steps[at].end = how.to_owned());
    }

    pub(super) fn tokens(&self, usage: Option<Usage>) {
        self.change(|told, at| {
            told.steps[at].input_tokens = usage.map(|usage| usage.input_tokens);
            told.steps[at].output_tokens = usage.map(|usage| usage.output_tokens);
        });
    }

    /// The call for a step failed, or was cut at its token limit. `written` is
    /// what the model had written by then, which may be the text of a page.
    pub(super) fn failed(&self, error: &LlmError, written: &str) {
        self.change(|told, at| {
            let written = page_text::cut_step(written, &mut told.pages);
            let step = &mut told.steps[at];
            step.written = (!written.is_empty()).then_some(written);
        });
        self.stream_failed(error);
    }

    /// The call for the answer failed. What was written until here stays.
    pub(super) fn stream_failed(&self, error: &LlmError) {
        self.change(|told, at| {
            let step = &mut told.steps[at];
            step.error_class = Some(error.class());
            if let LlmError::TruncatedResponse {
                completion_tokens, ..
            } = error
            {
                step.end = "cut".to_owned();
                step.output_tokens = *completion_tokens;
                told.cut = true;
            } else {
                step.end = "failed".to_owned();
            }
        });
    }

    /// One more piece of a text that arrives in pieces. [`Self::complete`] drops
    /// them: a whole answer is kept once, as the answer.
    pub(super) fn wrote(&self, piece: &str) {
        self.change(|told, at| {
            told.steps[at]
                .written
                .get_or_insert_default()
                .push_str(piece);
        });
    }

    pub(super) fn complete(&self) {
        self.change(|told, at| {
            told.steps[at].end = "complete".to_owned();
            told.steps[at].written = None;
        });
    }

    /// The page a tool read, by name. Its text, as the model got it, only tells a
    /// copy of it in what the model writes.
    pub(super) fn read(&self, page: Option<&str>, text: &str) {
        self.change(|told, at| {
            told.steps[at].page = page.map(str::to_owned);
            let text = text.replace("&lt;", "<").replace("&gt;", ">");
            told.pages.push(text.replace("&amp;", "&"));
        });
    }
}

impl Drop for StepLog<'_> {
    fn drop(&mut self) {
        if let Some((_, _, started)) = self.0 {
            self.change(|told, at| told.steps[at].duration_ms = millis(started.elapsed()));
        }
    }
}

// ---------------------------------------------------------------------------
// Routes
// ---------------------------------------------------------------------------

/// The list as asked for. Text, so that a blank value is an absent one.
#[derive(Debug, Deserialize)]
pub(super) struct ListQuery {
    cursor: Option<String>,
    limit: Option<String>,
}

/// The cases and what this caller may see of them, or the response that ends the
/// request.
async fn opened(
    state: &WebState,
    auth: Option<Extension<AuthLevel>>,
    user: Option<Extension<UserId>>,
    actor: Option<Extension<ActorContext>>,
) -> Result<(Arc<AssistantCases>, CaseAccess), Response> {
    let Some(cases) = &state.assistant_cases else {
        return Err(not_now("disabled", "assistant cases are turned off"));
    };
    let level = auth.map(|Extension(level)| level);
    let permissions = Permissions::of(state, level)
        .await
        .map_err(|response| *response)?;
    let access = if permissions.allows(Capability::Admin) {
        CaseAccess::All
    } else {
        let actor = actor.map(|Extension(actor)| actor);
        Asker::of(level, user.map(|Extension(user)| user), actor.as_ref())
            .owner
            .map_or(CaseAccess::Nothing, CaseAccess::Own)
    };
    Ok((Arc::clone(cases), access))
}

/// The routes have nothing to answer from, with the code that says why.
fn not_now(code: &str, message: &str) -> Response {
    let body = json!({ "error": message, "code": code });
    (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response()
}

fn store_error(error: &StoreError) -> Response {
    if matches!(error, StoreError::AssistantCasesUnavailable) {
        return not_now("unavailable", "the assistant cases file cannot be used now");
    }
    tracing::error!(%error, "assistant cases could not be read or written");
    super::api::json_error(StatusCode::INTERNAL_SERVER_ERROR, "internal server error")
}

/// `GET /api/v1/assistant/cases`: the newest first, without their text.
pub(super) async fn list_handler(
    State(state): State<Arc<WebState>>,
    auth: Option<Extension<AuthLevel>>,
    user: Option<Extension<UserId>>,
    actor: Option<Extension<ActorContext>>,
    Query(query): Query<ListQuery>,
) -> Response {
    super::api::with_no_store(
        list(&state, auth, user, actor, query)
            .await
            .unwrap_or_else(|refusal| refusal),
    )
}

async fn list(
    state: &WebState,
    auth: Option<Extension<AuthLevel>>,
    user: Option<Extension<UserId>>,
    actor: Option<Extension<ActorContext>>,
    query: ListQuery,
) -> Result<Response, Response> {
    let (cases, access) = opened(state, auth, user, actor).await?;
    let given = |value: Option<String>| value.filter(|value| !value.trim().is_empty());
    let bad = |message| super::api::json_error(StatusCode::BAD_REQUEST, message);
    let limit = match given(query.limit) {
        Some(limit) => limit
            .trim()
            .parse::<usize>()
            .map_err(|_| bad("limit must be an integer"))?
            .clamp(1, MAX_LIMIT),
        None => DEFAULT_LIMIT,
    };
    let cursor = match given(query.cursor) {
        Some(cursor) => {
            Some(CaseCursor::parse(cursor.trim()).ok_or_else(|| bad("cursor is not valid"))?)
        }
        None => None,
    };
    let administrator = access == CaseAccess::All;
    let page = cases
        .list(access, cursor, limit)
        .await
        .map_err(|error| store_error(&error))?;
    let mut body = json!({ "cases": page.cases, "next_cursor": page.next_cursor });
    // How much everybody asked is not for everybody.
    if administrator {
        body["today"] = json!(page.today);
    }
    Ok(Json(body).into_response())
}

/// One answer for a case that does not exist, one that ended its period and one
/// of somebody else.
fn one_case(found: Result<Option<CaseDetail>, StoreError>) -> Response {
    match found {
        Ok(Some(case)) => Json(case).into_response(),
        Ok(None) => super::api::json_error(StatusCode::NOT_FOUND, "case not found"),
        Err(error) => store_error(&error),
    }
}

/// `GET /api/v1/assistant/cases/{id}`.
pub(super) async fn read_handler(
    State(state): State<Arc<WebState>>,
    auth: Option<Extension<AuthLevel>>,
    user: Option<Extension<UserId>>,
    actor: Option<Extension<ActorContext>>,
    Path(id): Path<String>,
) -> Response {
    super::api::with_no_store(match opened(&state, auth, user, actor).await {
        Ok((cases, access)) => one_case(cases.get(access, id).await),
        Err(refusal) => refusal,
    })
}

/// `POST /api/v1/assistant/cases/{id}/analyzed`: erases the text. Sign-in and
/// CSRF are the host's `/api/v1` layers.
pub(super) async fn analyzed_handler(
    State(state): State<Arc<WebState>>,
    auth: Option<Extension<AuthLevel>>,
    user: Option<Extension<UserId>>,
    actor: Option<Extension<ActorContext>>,
    Path(id): Path<String>,
) -> Response {
    super::api::with_no_store(match opened(&state, auth, user, actor).await {
        Ok((cases, access)) => one_case(cases.mark_analyzed(access, id).await),
        Err(refusal) => refusal,
    })
}
