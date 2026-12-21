//! Content-free, access-filtered inbox notifications for the shared navigation.

use std::sync::Arc;

use ai_memory_core::AuthorizedViewer;
use axum::{
    Extension, Json,
    extract::State,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Serialize;

use crate::state::WebState;

#[derive(Serialize)]
struct ProjectNotification {
    workspace: String,
    project: String,
    pending: u64,
}

#[derive(Serialize)]
struct Notifications {
    pending: u64,
    project_count: usize,
    projects: Vec<ProjectNotification>,
}

pub(crate) async fn handler(
    State(state): State<Arc<WebState>>,
    viewer: Option<Extension<AuthorizedViewer>>,
    auth: Option<Extension<ai_memory_core::AuthLevel>>,
) -> Response {
    let caller = super::scope_caller_from_extensions(auth, viewer);
    let mut read_cache = super::api::RequestReadCache::default();
    let mut counts = if caller == ai_memory_store::ScopeCaller::ProxyUser {
        Vec::new()
    } else {
        match state.reader.pending_inbox_counts(caller.user_id()).await {
            Ok(counts) => counts,
            Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        }
    };
    if caller == ai_memory_store::ScopeCaller::ProxyUser {
        let projects = match state.reader.list_projects_with_stats(None).await {
            Ok(projects) => projects,
            Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        };
        let projects = match super::api::projects_for_caller(
            &state,
            caller,
            projects,
            &mut read_cache,
        )
        .await
        {
            Ok(projects) => projects,
            Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        };
        counts = match super::inbox::proxy_counts_for_projects(&state, &projects).await {
            Ok(counts) => counts,
            Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        };
    }
    counts.sort_by(|a, b| {
        b.pending
            .cmp(&a.pending)
            .then_with(|| a.workspace_name.cmp(&b.workspace_name))
            .then_with(|| a.project_name.cmp(&b.project_name))
    });
    let notifications = Notifications {
        pending: counts
            .iter()
            .fold(0_u64, |n, c| n.saturating_add(c.pending)),
        project_count: counts.len(),
        projects: counts
            .into_iter()
            .take(5)
            .map(|c| ProjectNotification {
                workspace: c.workspace_name,
                project: c.project_name,
                pending: c.pending,
            })
            .collect(),
    };
    ([(header::CACHE_CONTROL, "no-store")], Json(notifications)).into_response()
}
