//! Browser-session page management for the assistant UI: the per-project
//! permission probe and page write/patch/delete for the logged-in person.
//!
//! Machine credentials never authenticate this surface (`require_session`
//! rejects a bearer, like `session_management`), every non-GET carries the
//! session CSRF that `load_session` already enforces, and every write runs
//! through `Wiki::write_page`/`delete_page_if_latest` — the same sanitization,
//! admission chain and git checkpoint path the MCP tools use. Authorization
//! is the MCP's own: `lookup_existing_scope_guarded` at `ProjectAccess::Write`
//! over `ProjectAuthz`, so reserved scopes (`default/_global`,
//! `<workspace>/_profile`) get no shortcut. Restore and pending-write
//! approval stay `Capability::Admin` on `/admin`; this module never offers
//! them.

use std::str::FromStr;
use std::sync::Arc;

use ai_memory_core::{
    ActorContext, AuthLevel, AuthorizedViewer, Capability, PageId, PagePath, Tier, TrustClass,
    UserId,
};
use ai_memory_store::{
    PagePrecondition, ProjectAccess, ReaderPool, ResolvedScope, ScopeResolutionError,
    lookup_existing_scope_guarded,
};
use ai_memory_wiki::{
    AdmissionContext, AdmissionOp, ConditionalWrite, Markdown, Wiki, WikiError, WritePageRequest,
    is_admission_rejected,
};
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::auth::AuthState;
use crate::human_auth::require_session;
use crate::server::{SlotDecision, page_precondition};
use crate::session_management::{no_store, ready};
use ai_memory_wiki::page_patch::{PagePatchEdit, apply};

/// The MCP body ceiling (`BATCH_WRITE_MAX_BODY_BYTES` in `server.rs`): a web
/// write above it is refused before anything is read or written.
const MAX_CONTENT_BYTES: usize = 1024 * 1024;

/// Dependencies resolved once at server startup.
#[derive(Clone)]
pub struct PageManagementState {
    /// Read pool; scope lookups and the version pre-checks stay scoped.
    pub reader: ReaderPool,
    /// Canonical disk/SQL mutation path (writer + git + admission inside).
    pub wiki: Wiki,
    /// `[slots] per_user`, the same config bit the MCP server is built with,
    /// so a slot write answers the same through either door.
    pub per_user_slots: bool,
    /// Whether the deployment runs a trusted identity proxy — the second
    /// input of the admin resolution `place_slot_decision` shares with the
    /// MCP's `require_admin_capability`.
    pub trusted_proxy_identity: bool,
}

/// Authenticated JSON routes for the opt-in management console. Browser
/// cookies and CSRF use the existing human-auth middleware. Callers mount
/// this under its own runtime switch, which `session_management` implies.
pub fn router(state: PageManagementState, auth: Arc<AuthState>) -> Router {
    Router::new()
        .route("/management/v1/access", get(access))
        .route("/management/v1/pages/write", post(write))
        .route("/management/v1/pages/patch", post(patch))
        .route("/management/v1/pages/delete", post(delete))
        .with_state(Arc::new(state))
        .layer(middleware::from_fn(ready))
        .layer(middleware::from_fn_with_state(auth, require_session))
        .layer(middleware::from_fn(no_store))
}

// ---------------------------------------------------------------------
// errors
// ---------------------------------------------------------------------

fn json_error(status: StatusCode, code: &str, message: &str) -> Response {
    (status, Json(json!({"error": code, "message": message}))).into_response()
}

fn bad_request(message: impl Into<String>) -> Response {
    json_error(StatusCode::BAD_REQUEST, "bad_request", &message.into())
}

/// A validation failure small enough to travel inside a `Result`
/// (clippy's `result_large_err`), turned into the surface's JSON body at the
/// handler boundary.
struct PageError {
    status: StatusCode,
    code: &'static str,
    message: String,
}

impl PageError {
    fn into_response(self) -> Response {
        json_error(self.status, self.code, &self.message)
    }
}

/// The one "you may not see this project" answer. A project that does not
/// exist and a project the caller may not read answer identically — same
/// status, same body — so the probe never confirms existence.
fn not_found() -> Response {
    json_error(
        StatusCode::NOT_FOUND,
        "not_found",
        "project not found or not readable",
    )
}

fn conflict(message: impl Into<String>) -> Response {
    json_error(StatusCode::CONFLICT, "conflict", &message.into())
}

/// Map a scope-resolution failure for a page route. A read refusal is
/// indistinguishable from a missing project (404, the probe's body); a
/// malformed name is caller input (400); anything else is a server fault
/// (generic 500, no internals).
fn scope_error(e: &ScopeResolutionError) -> Response {
    if e.is_not_found() || e.is_forbidden() {
        not_found()
    } else if e.is_bad_request() {
        bad_request(e.to_string())
    } else {
        tracing::warn!(error = %e, "page management scope lookup failed");
        json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "operation failed",
        )
    }
}

/// Map a `Wiki` mutation failure. An admission refusal — a `reject`-policy
/// webhook's verdict, typed by [`ai_memory_wiki::is_admission_rejected`] —
/// is a 422 with a fixed message: the refusal text carries the webhook's own
/// response, which may quote the rejected content back, so nothing of it is
/// forwarded. A webhook that was unreachable, timed out or answered 5xx is a
/// server-side problem, not a refusal: the same generic 500 as any other
/// internal failure.
fn wiki_error(e: &WikiError) -> Response {
    if matches!(
        e,
        WikiError::Store(ai_memory_store::StoreError::Forbidden(_))
    ) || matches!(
        e,
        WikiError::Store(ai_memory_store::StoreError::PageWriteForbidden { .. })
    ) {
        return json_error(
            StatusCode::FORBIDDEN,
            "no_write_access",
            "you may read this project but not write to it",
        );
    }
    if is_admission_rejected(e) {
        return json_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "rejected",
            "admission refused this write",
        );
    }
    tracing::warn!(error = %e, "page management mutation failed");
    json_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "internal_error",
        "operation failed",
    )
}

async fn checkpoint_or_warn(wiki: &Wiki, message: impl Into<String>) {
    if let Err(e) = wiki.commit_all_async(message).await {
        tracing::warn!(error = %e, "wiki checkpoint failed after page management mutation");
    }
}

// ---------------------------------------------------------------------
// scope gates
// ---------------------------------------------------------------------

fn viewer_id(viewer: Option<Extension<AuthorizedViewer>>) -> Option<UserId> {
    viewer.map(|Extension(v)| v.user())
}

fn request_write_authority(
    level: AuthLevel,
    viewer: Option<&Extension<AuthorizedViewer>>,
) -> Option<ai_memory_store::ScopeCaller> {
    ai_memory_store::ScopeCaller::from_auth(Some(level), viewer.map(|extension| extension.0))
        .write_authority()
}

/// Resolve `workspace`/`project` for a mutation: readable first (404 when it
/// is missing or unreadable, the probe's answer), then writable (403
/// `no_write_access` when readable but ungranted). Never creates a project;
/// reserved scopes go through the same `ProjectAuthz` decision, no shortcut.
async fn resolve_writable(
    state: &PageManagementState,
    workspace: &str,
    project: &str,
    viewer: Option<UserId>,
) -> Result<ResolvedScope, Response> {
    lookup_existing_scope_guarded(
        &state.reader,
        workspace,
        project,
        viewer,
        ProjectAccess::Read,
    )
    .await
    .map_err(|e| scope_error(&e))?;
    match lookup_existing_scope_guarded(
        &state.reader,
        workspace,
        project,
        viewer,
        ProjectAccess::Write,
    )
    .await
    {
        Ok(scope) => Ok(scope),
        Err(e) if e.is_forbidden() => Err(json_error(
            StatusCode::FORBIDDEN,
            "no_write_access",
            "you may read this project but not write to it",
        )),
        Err(e) => Err(scope_error(&e)),
    }
}

fn required(field: Option<&String>) -> Result<&str, PageError> {
    field
        .map(|value| value.trim())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| PageError {
            status: StatusCode::BAD_REQUEST,
            code: "bad_request",
            message: "workspace, project and path are required".into(),
        })
}

fn parse_page_id(raw: Option<&str>, field: &str) -> Result<PageId, PageError> {
    let trimmed = raw.unwrap_or("").trim();
    if trimmed.is_empty() {
        return Err(PageError {
            status: StatusCode::BAD_REQUEST,
            code: "bad_request",
            message: format!("{field} is required"),
        });
    }
    PageId::from_str(trimmed).map_err(|e| PageError {
        status: StatusCode::BAD_REQUEST,
        code: "bad_request",
        message: format!("invalid {field}: {e}"),
    })
}

fn parse_path(raw: &str) -> Result<PagePath, PageError> {
    PagePath::new(raw)
        .and_then(|path| path.ensure_portable().map(|()| path))
        .map_err(|e| PageError {
            status: StatusCode::BAD_REQUEST,
            code: "bad_request",
            message: format!("invalid path: {e}"),
        })
}

/// The MCP's slot placement on this surface: with `[slots] per_user` on, a
/// non-admin writing a generic slot name lands in their own namespace and
/// another operator's namespace is refused — the same rule the MCP write
/// tools answer through `place_slot_decision`. Admins (the session's
/// `Capability::Admin`, the same rung `require_admin_capability` resolves)
/// write the path as given. A refused write must leave nothing behind: the
/// refusal happens before any scope lookup or write.
async fn place_slot(
    state: &PageManagementState,
    actor: &ActorContext,
    level: AuthLevel,
    path: PagePath,
) -> Result<PagePath, Response> {
    match crate::server::place_slot_decision(
        &state.reader,
        state.per_user_slots,
        state.trusted_proxy_identity,
        actor,
        Some(level),
        &path,
    )
    .await
    {
        SlotDecision::AsGiven(path) => Ok(path),
        SlotDecision::Personal(personal) => PagePath::new(personal).map_err(|_| {
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                "operation failed",
            )
        }),
        SlotDecision::Foreign => Err(json_error(
            StatusCode::FORBIDDEN,
            "no_write_access",
            "that path belongs to another operator's slot namespace",
        )),
    }
}

// ---------------------------------------------------------------------
// GET /management/v1/access
// ---------------------------------------------------------------------

#[derive(Deserialize)]
struct AccessQuery {
    workspace: Option<String>,
    project: Option<String>,
}

/// What the logged-in person may do in one project. `read`/`write` come from
/// the same guarded grant decision the MCP tools run; `admin` is
/// `Capability::Admin` at the session's level, as `/auth/me` derives it.
async fn access(
    State(state): State<Arc<PageManagementState>>,
    Query(q): Query<AccessQuery>,
    viewer: Option<Extension<AuthorizedViewer>>,
    Extension(level): Extension<AuthLevel>,
) -> Response {
    let workspace = q
        .workspace
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let project = q
        .project
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let (Some(workspace), Some(project)) = (workspace, project) else {
        return bad_request("workspace and project are required");
    };
    let viewer = viewer_id(viewer);
    match lookup_existing_scope_guarded(
        &state.reader,
        workspace,
        project,
        viewer,
        ProjectAccess::Read,
    )
    .await
    {
        Ok(_) => {}
        Err(e) => return scope_error(&e),
    }
    let write = match lookup_existing_scope_guarded(
        &state.reader,
        workspace,
        project,
        viewer,
        ProjectAccess::Write,
    )
    .await
    {
        Ok(_) => true,
        // A read grant without a write grant is exactly this answer; any
        // other failure is a server fault, not a permission verdict.
        Err(e) if e.is_forbidden() => false,
        Err(e) => return scope_error(&e),
    };
    // A session level is always Root or User here (`require_session`), so
    // the deployment distinguishes operators, as `/auth/me` assumes.
    let admin = level.authorize(Capability::Admin, true).is_ok();
    Json(json!({"read": true, "write": write, "admin": admin})).into_response()
}

/// The page as it is now, when that is still the version the caller read. The
/// same pre-check `memory_patch_page` runs: a stale id never reaches the change,
/// so it cannot be applied onto a moved page.
async fn current_page(
    state: &PageManagementState,
    scope: &ResolvedScope,
    path: &PagePath,
    expected: PageId,
) -> Result<Markdown, Response> {
    let current = state
        .reader
        .latest_page_id_by_ids(scope.workspace_id, scope.project_id, path.to_string())
        .await
        .map_err(|e| {
            tracing::warn!(error = %e, "page management version read failed");
            json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                "operation failed",
            )
        })?;
    if current != Some(expected) {
        return Err(conflict(
            "the page changed since it was read; nothing was written",
        ));
    }
    state
        .wiki
        .read_page(scope.workspace_id, scope.project_id, path)
        .map_err(|e| match &e {
            WikiError::Io(io) if io.kind() == std::io::ErrorKind::NotFound => {
                bad_request(format!("page {} does not exist on disk", path.as_str()))
            }
            _ => wiki_error(&e),
        })
}

/// What a change of the text keeps from the page: the frontmatter, and the tier
/// and pin it states.
fn kept_metadata(frontmatter: Value) -> Result<(Value, Tier, bool), String> {
    let tier_name = frontmatter
        .get("tier")
        .and_then(Value::as_str)
        .unwrap_or("semantic");
    let Ok(tier) = tier_name.parse::<Tier>() else {
        return Err(format!("existing page has unknown tier '{tier_name}'"));
    };
    let pinned = frontmatter
        .get("pinned")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok((frontmatter, tier, pinned))
}

// ---------------------------------------------------------------------
// POST /management/v1/pages/write
// ---------------------------------------------------------------------

#[derive(Deserialize)]
struct WriteBody {
    workspace: Option<String>,
    project: Option<String>,
    path: Option<String>,
    content: Option<String>,
    #[serde(default)]
    create_only: bool,
    #[serde(default)]
    expected_page_id: Option<String>,
}

/// Create or replace one page, always under exactly one precondition
/// (`create_only` or `expected_page_id`), with the MCP's own `page_precondition`
/// rules. A replacement changes the text and keeps what else the page had: its
/// frontmatter (tags, kind, title), tier and pin, as a patch does. The version's
/// author and actor are the session person.
async fn write(
    State(state): State<Arc<PageManagementState>>,
    viewer: Option<Extension<AuthorizedViewer>>,
    Extension(actor): Extension<ActorContext>,
    Extension(author): Extension<UserId>,
    Extension(level): Extension<AuthLevel>,
    Json(body): Json<WriteBody>,
) -> Response {
    let workspace = match required(body.workspace.as_ref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let project = match required(body.project.as_ref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let path_raw = match required(body.path.as_ref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let Some(content) = body.content else {
        return bad_request("content is required");
    };
    if content.len() > MAX_CONTENT_BYTES {
        return json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "content_too_large",
            "content exceeds the 1 MiB limit",
        );
    }
    let scope = match resolve_writable(&state, workspace, project, viewer_id(viewer)).await {
        Ok(scope) => scope,
        Err(e) => return e.into_response(),
    };
    let path = match parse_path(path_raw) {
        Ok(path) => path,
        Err(e) => return e.into_response(),
    };
    let path = match place_slot(&state, &actor, level, path).await {
        Ok(path) => path,
        Err(r) => return r,
    };
    // This surface always demands one precondition: no precondition would
    // silently make the write unconditional, the lost update it exists to
    // stop.
    let precondition = match page_precondition(body.expected_page_id.as_deref(), body.create_only) {
        Ok(Some(precondition)) => precondition,
        Ok(None) => {
            return bad_request(
                "exactly one precondition is required: create_only or expected_page_id",
            );
        }
        Err(e) => return bad_request(e.message.to_string()),
    };
    let kept = match &precondition {
        PagePrecondition::Latest(expected) => {
            match current_page(&state, &scope, &path, *expected).await {
                Ok(page) => match kept_metadata(page.frontmatter) {
                    Ok(kept) => kept,
                    Err(why) => return bad_request(why),
                },
                Err(r) => return r,
            }
        }
        PagePrecondition::Absent => (Value::Null, Tier::Semantic, false),
    };
    let (frontmatter, tier, pinned) = kept;
    let request = WritePageRequest {
        workspace_id: scope.workspace_id,
        project_id: scope.project_id,
        path: path.clone(),
        frontmatter,
        body: content,
        tier,
        pinned,
        title: None,
        // Same loop-prevention shape as the MCP write: the actor rides in
        // `WritePageRequest::actor`, never here.
        admission_ctx: actor.has_any().then(|| AdmissionContext {
            op: AdmissionOp::WritePage,
            ..AdmissionContext::default()
        }),
        author_id: Some(author),
        actor,
        evidence: Vec::new(),
        trust_class: Some(TrustClass::OperatorAuthored),
    };
    let write_authority = request_write_authority(level, viewer.as_ref());
    match state
        .wiki
        .write_page_if_with_authority(request, precondition, write_authority)
        .await
    {
        Ok(ConditionalWrite::Written(page_id)) => {
            checkpoint_or_warn(&state.wiki, format!("page_write: {}", path.as_str())).await;
            Json(json!({"page_id": page_id.to_string(), "path": path.as_str()})).into_response()
        }
        Ok(ConditionalWrite::Mismatch { .. }) => {
            conflict("the page changed since it was read; nothing was written")
        }
        Err(e) => wiki_error(&e),
    }
}

// ---------------------------------------------------------------------
// POST /management/v1/pages/patch
// ---------------------------------------------------------------------

#[derive(Deserialize)]
struct PatchBody {
    workspace: Option<String>,
    project: Option<String>,
    path: Option<String>,
    expected_page_id: Option<String>,
    #[serde(default)]
    edits: Option<Vec<PagePatchEdit>>,
}

/// Edit a page by section with the exact `memory_patch_page` edit format
/// (`append`, `add_section`, `replace_section` with `section_sha256`) and the
/// same all-or-nothing batch semantics: `page_patch::apply` decides, and a
/// refused batch writes nothing.
async fn patch(
    State(state): State<Arc<PageManagementState>>,
    viewer: Option<Extension<AuthorizedViewer>>,
    Extension(actor): Extension<ActorContext>,
    Extension(author): Extension<UserId>,
    Extension(level): Extension<AuthLevel>,
    Json(body): Json<PatchBody>,
) -> Response {
    let workspace = match required(body.workspace.as_ref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let project = match required(body.project.as_ref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let path_raw = match required(body.path.as_ref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let expected = match parse_page_id(body.expected_page_id.as_deref(), "expected_page_id") {
        Ok(id) => id,
        Err(e) => return e.into_response(),
    };
    let Some(edits) = body.edits else {
        return bad_request("edits are required");
    };
    let scope = match resolve_writable(&state, workspace, project, viewer_id(viewer)).await {
        Ok(scope) => scope,
        Err(e) => return e.into_response(),
    };
    let path = match parse_path(path_raw) {
        Ok(path) => path,
        Err(e) => return e.into_response(),
    };
    let path = match place_slot(&state, &actor, level, path).await {
        Ok(path) => path,
        Err(r) => return r,
    };
    let page = match current_page(&state, &scope, &path, expected).await {
        Ok(page) => page,
        Err(r) => return r,
    };
    let body = match apply(&page.body, &edits) {
        Ok(body) => body,
        Err(e) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "invalid_patch",
                &format!("cannot patch {}: {e}; nothing was changed", path.as_str()),
            );
        }
    };
    let (frontmatter, tier, pinned) = match kept_metadata(page.frontmatter) {
        Ok(kept) => kept,
        Err(why) => return bad_request(why),
    };
    let request = WritePageRequest {
        workspace_id: scope.workspace_id,
        project_id: scope.project_id,
        path: path.clone(),
        frontmatter,
        body,
        tier,
        pinned,
        title: None,
        admission_ctx: actor.has_any().then(|| AdmissionContext {
            op: AdmissionOp::WritePage,
            ..AdmissionContext::default()
        }),
        author_id: Some(author),
        actor,
        evidence: Vec::new(),
        // A citationless patch inherits the superseded version's trust class,
        // as `memory_patch_page` does.
        trust_class: None,
    };
    let write_authority = request_write_authority(level, viewer.as_ref());
    match state
        .wiki
        .write_page_if_with_authority(request, PagePrecondition::Latest(expected), write_authority)
        .await
    {
        Ok(ConditionalWrite::Written(page_id)) => {
            checkpoint_or_warn(&state.wiki, format!("page_patch: {}", path.as_str())).await;
            Json(json!({"page_id": page_id.to_string()})).into_response()
        }
        Ok(ConditionalWrite::Mismatch { .. }) => {
            conflict("the page changed since it was read; nothing was written")
        }
        Err(e) => wiki_error(&e),
    }
}

// ---------------------------------------------------------------------
// POST /management/v1/pages/delete
// ---------------------------------------------------------------------

#[derive(Deserialize)]
struct DeleteBody {
    workspace: Option<String>,
    project: Option<String>,
    path: Option<String>,
    expected_page_id: Option<String>,
}

/// Delete one page under a mandatory `expected_page_id` (stricter than the
/// MCP, which allows an unconditional delete). The page stays restorable from
/// history exactly as an `/admin` or MCP delete leaves it.
async fn delete(
    State(state): State<Arc<PageManagementState>>,
    viewer: Option<Extension<AuthorizedViewer>>,
    Extension(actor): Extension<ActorContext>,
    Extension(author): Extension<UserId>,
    Extension(level): Extension<AuthLevel>,
    Json(body): Json<DeleteBody>,
) -> Response {
    let workspace = match required(body.workspace.as_ref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let project = match required(body.project.as_ref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let path_raw = match required(body.path.as_ref()) {
        Ok(v) => v,
        Err(e) => return e.into_response(),
    };
    let expected = match parse_page_id(body.expected_page_id.as_deref(), "expected_page_id") {
        Ok(id) => id,
        Err(e) => return e.into_response(),
    };
    let scope = match resolve_writable(&state, workspace, project, viewer_id(viewer)).await {
        Ok(scope) => scope,
        Err(e) => return e.into_response(),
    };
    let path = match PagePath::new(path_raw) {
        Ok(path) => path,
        Err(e) => return bad_request(format!("invalid path: {e}")),
    };
    let path = match place_slot(&state, &actor, level, path).await {
        Ok(path) => path,
        Err(r) => return r,
    };
    // A conditional delete that cannot succeed leaves no checkpoint behind.
    let current = match state
        .reader
        .latest_page_id_by_ids(scope.workspace_id, scope.project_id, path.to_string())
        .await
    {
        Ok(current) => current,
        Err(e) => {
            tracing::warn!(error = %e, "page management version read failed");
            return json_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                "operation failed",
            );
        }
    };
    if current != Some(expected) {
        return conflict("the page changed since it was read; nothing was deleted");
    }
    if let Err(e) = state
        .wiki
        .commit_all_async(format!("pre-page_delete: {}", path.as_str()))
        .await
    {
        tracing::warn!(error = %e, "pre-delete checkpoint failed");
        return json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "operation failed",
        );
    }
    // `Wiki::delete_page_if_latest` stamps `op = Delete` and re-checks the
    // expected version under the exclusive mutation lock and in the delete
    // transaction; `false` there means a write landed in between.
    let admission_ctx = actor.has_any().then(|| AdmissionContext {
        actor,
        op: AdmissionOp::Delete,
        ..AdmissionContext::default()
    });
    let write_authority = request_write_authority(level, viewer.as_ref());
    match state
        .wiki
        .delete_page_if_latest_with_authority(
            scope.workspace_id,
            scope.project_id,
            &path,
            expected,
            admission_ctx,
            Some(author),
            write_authority,
        )
        .await
    {
        Ok(true) => {
            checkpoint_or_warn(&state.wiki, format!("page_delete: {}", path.as_str())).await;
            Json(json!({"deleted": true})).into_response()
        }
        Ok(false) => conflict("the page changed since it was read; nothing was deleted"),
        Err(e) => wiki_error(&e),
    }
}
