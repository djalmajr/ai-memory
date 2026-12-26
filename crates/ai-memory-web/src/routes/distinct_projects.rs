//! `/api/v1/assistant/notices/distinct-projects`: an administrator says that
//! projects of one name are different, and the notice about the name stops.
//!
//! It only quiets the notice. The name is as ambiguous as before, and the
//! projects can still be merged. Who may decide is who may run
//! `/admin/merge-project`, by the same decision and with the same refusal.

use std::collections::HashSet;
use std::sync::Arc;

use ai_memory_core::{
    ActorContext, AuthLevel, AuthorizedViewer, Capability, ProjectId, UserId, WorkspaceId,
};
use ai_memory_store::distinct_projects::{
    Decider, DistinctAction, DistinctChange, DistinctOutcome, DistinctProjects, MAX_DISTINCT_PAIRS,
};
use ai_memory_store::{ScopeCaller, StoreError};
use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Extension, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::json;

use super::api::{json_error, with_no_store};
use super::assistant_cases::not_now;
use super::assistant_operations::Permissions;
use crate::state::WebState;

const MIN_PROJECTS: usize = 2;
const MAX_PROJECTS: usize = 10;

type Auth = Option<Extension<AuthLevel>>;
type Viewer = Option<Extension<AuthorizedViewer>>;
type User = Option<Extension<UserId>>;
type Actor = Option<Extension<ActorContext>>;

/// The projects, as text: an id that is not one is refused like any other
/// mistake in the request.
#[derive(Debug, Deserialize)]
pub(super) struct Projects {
    workspace_id: String,
    project_ids: Vec<String>,
}

fn unavailable() -> Response {
    not_now(
        "unavailable",
        "the file of the decisions about projects cannot be used now, and was left as it is",
    )
}

fn store_error(error: &StoreError) -> Response {
    tracing::error!(%error, "the decisions about projects could not be read or written");
    match error {
        StoreError::DistinctProjectsUnavailable(_) => unavailable(),
        _ => json_error(StatusCode::INTERNAL_SERVER_ERROR, "internal server error"),
    }
}

/// The decisions, for who may run `/admin/merge-project`.
async fn opened(state: &WebState, auth: Auth) -> Result<&DistinctProjects, Response> {
    let permissions = Permissions::of(state, auth.map(|Extension(level)| level))
        .await
        .map_err(|refused| *refused)?;
    permissions
        .level
        .authorize(Capability::Admin, permissions.distinguishes_operators)
        .map_err(|refused| {
            let status = if refused.is_authentication_required() {
                StatusCode::UNAUTHORIZED
            } else {
                StatusCode::FORBIDDEN
            };
            json_error(status, refused.message())
        })?;
    state.distinct_projects.as_ref().ok_or_else(unavailable)
}

/// The ids of a request, each one once.
fn ids(
    body: Result<Json<Projects>, JsonRejection>,
) -> Result<(WorkspaceId, Vec<ProjectId>), Response> {
    let bad = |message: &str| json_error(StatusCode::BAD_REQUEST, message);
    let Json(asked) = body.map_err(|refused| match refused {
        JsonRejection::JsonDataError(_) => {
            bad("workspace_id must be an id and project_ids a list of ids")
        }
        other => other.into_response(),
    })?;
    if !(MIN_PROJECTS..=MAX_PROJECTS).contains(&asked.project_ids.len()) {
        return Err(bad(&format!(
            "project_ids must have from {MIN_PROJECTS} to {MAX_PROJECTS} ids"
        )));
    }
    let workspace = asked.workspace_id.parse();
    let workspace: WorkspaceId = workspace.map_err(|_| bad("workspace_id is not a valid id"))?;
    let mut projects = Vec::new();
    for id in &asked.project_ids {
        let id: ProjectId = id
            .parse()
            .map_err(|_| bad("project_ids has something that is not a valid id"))?;
        projects.push(id);
    }
    if projects.iter().collect::<HashSet<_>>().len() < projects.len() {
        return Err(bad("project_ids has the same id twice"));
    }
    Ok((workspace, projects))
}

async fn list(state: &WebState, auth: Auth, caller: ScopeCaller) -> Result<Response, Response> {
    let distinct = opened(state, auth).await?;
    let decisions = distinct
        .list(&state.reader, caller)
        .await
        .map_err(|error| store_error(&error))?;
    Ok(Json(json!({ "decisions": decisions })).into_response())
}

/// `GET`: the decisions about projects that are still there, the newest first.
pub(super) async fn list_handler(
    State(state): State<Arc<WebState>>,
    auth: Auth,
    viewer: Viewer,
) -> Response {
    let caller = super::caller_from_auth(auth, viewer);
    with_no_store(
        list(&state, auth, caller)
            .await
            .unwrap_or_else(|refused| refused),
    )
}

async fn change(
    state: &WebState,
    auth: Auth,
    caller: ScopeCaller,
    by: Decider,
    action: DistinctAction,
    body: Result<Json<Projects>, JsonRejection>,
) -> Result<Response, Response> {
    let distinct = opened(state, auth).await?;
    let (workspace_id, projects) = ids(body)?;
    let change = DistinctChange {
        action,
        workspace_id,
        projects,
        caller,
        by,
    };
    let outcome = distinct
        .change(change)
        .await
        .map_err(|error| store_error(&error))?;
    match outcome {
        DistinctOutcome::Changed(pairs) => Ok(Json(json!({ "changed": pairs })).into_response()),
        DistinctOutcome::ProjectNotFound => {
            Err(json_error(StatusCode::NOT_FOUND, "project not found"))
        }
        DistinctOutcome::OtherWorkspace => Err(json_error(
            StatusCode::BAD_REQUEST,
            "the projects must be in the workspace of workspace_id",
        )),
        DistinctOutcome::TooMany => Err(json_error(
            StatusCode::CONFLICT,
            format!("at most {MAX_DISTINCT_PAIRS} pairs of projects are kept; undo some first"),
        )),
    }
}

fn decider(user: User, actor: Actor) -> Decider {
    Decider {
        user: user.map(|Extension(user)| user),
        name: actor.and_then(|Extension(actor)| actor.user.or(actor.sub)),
    }
}

/// `POST`: every two of the projects are different.
pub(super) async fn mark_handler(
    State(state): State<Arc<WebState>>,
    auth: Auth,
    viewer: Viewer,
    user: User,
    actor: Actor,
    body: Result<Json<Projects>, JsonRejection>,
) -> Response {
    let caller = super::caller_from_auth(auth, viewer);
    let by = decider(user, actor);
    with_no_store(
        change(&state, auth, caller, by, DistinctAction::Mark, body)
            .await
            .unwrap_or_else(|refused| refused),
    )
}

/// `DELETE`: take that back, for every two of the projects.
pub(super) async fn unmark_handler(
    State(state): State<Arc<WebState>>,
    auth: Auth,
    viewer: Viewer,
    user: User,
    actor: Actor,
    body: Result<Json<Projects>, JsonRejection>,
) -> Response {
    let caller = super::caller_from_auth(auth, viewer);
    let by = decider(user, actor);
    with_no_store(
        change(&state, auth, caller, by, DistinctAction::Unmark, body)
            .await
            .unwrap_or_else(|refused| refused),
    )
}
