//! Non-consuming mailbox history and an authorized browser message composer.

use crate::{
    state::WebState,
    templates::{agent_label, encode_segment, project_href},
    views::{InboxView, MessageRow, RecipientOption, ScopeOption},
};
use ai_memory_core::{
    ActorContext, AgentKind, AgentMessage, AuthLevel, Capability, MessageBox, MessageState,
    NewAgentMessage, ProjectId,
};
use ai_memory_store::{
    ProjectAccess, ScopeCaller, ScopeResolutionError, lookup_existing_scope_guarded_for_caller,
    lookup_project_id_guarded_for_caller,
};
use askama::Template;
use axum::{
    Json,
    extract::{Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use std::{collections::HashMap, sync::Arc};

#[derive(Default, Deserialize)]
pub(crate) struct InboxQuery {
    workspace: Option<String>,
    project: Option<String>,
    agent: Option<String>,
    #[serde(default)]
    offset: usize,
    #[serde(default, rename = "box")]
    mailbox: Option<String>,
    state: Option<String>,
}

fn mailbox_href(workspace: &str, project: &str, outbox: bool, offset: usize) -> String {
    format!(
        "inbox?workspace={}&project={}&box={}&offset={offset}",
        encode_segment(workspace),
        encode_segment(project),
        if outbox { "outbox" } else { "inbox" }
    )
}

pub(crate) async fn handler(
    axum::Extension(i18n): axum::Extension<ai_memory_core::i18n::Localizer>,
    State(state): State<Arc<WebState>>,
    viewer: Option<axum::Extension<ai_memory_core::AuthorizedViewer>>,
    legacy: Option<axum::Extension<ai_memory_core::LegacyBrowserAuth>>,
    level: Option<axum::Extension<AuthLevel>>,
    Query(query): Query<InboxQuery>,
) -> Response {
    let caller = super::caller_from_auth(level, viewer);
    let Listings {
        projects,
        counts,
        directory,
    } = match listings_for_caller(&state, caller).await {
        Ok(listings) => listings,
        Err(status) => return status.into_response(),
    };
    let pending: HashMap<_, _> = counts
        .into_iter()
        .map(|c| ((c.workspace_name, c.project_name), c.pending))
        .collect();
    // The default mailbox is picked from the project list, so it carries the
    // id: a name another project also answers to (a legacy key) cannot make
    // the landing page refuse for a project nobody asked for by name.
    let requested = match (query.workspace, query.project) {
        (Some(w), Some(p)) => (w, p, None),
        (None, None) => projects
            .iter()
            .find(|p| pending.contains_key(&(p.workspace_name.clone(), p.project_name.clone())))
            .or_else(|| projects.first())
            .map(|p| {
                (
                    p.workspace_name.clone(),
                    p.project_name.clone(),
                    p.project_id.parse::<ProjectId>().ok(),
                )
            })
            .unwrap_or_default(),
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                "Select both workspace and project.",
            )
                .into_response();
        }
    };
    let (workspace, project, default_project_id) = requested;
    let mailbox = match query.mailbox.as_deref() {
        None | Some("inbox") => MessageBox::Inbox,
        Some("outbox") => MessageBox::Outbox,
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };
    let inbox = mailbox == MessageBox::Inbox;
    let message_state = match query.state.as_deref() {
        None if inbox => Some(MessageState::Pending),
        None | Some("") => None,
        Some(raw) => match raw.parse::<MessageState>() {
            Ok(state) => Some(state),
            Err(_) => return StatusCode::BAD_REQUEST.into_response(),
        },
    };
    let explicit_state = query
        .state
        .as_deref()
        .map(|_| message_state.map_or("", |state| state.as_str()));
    // An ambiguous name is a data problem the operator fixes with
    // `merge-project`, not a reason to lose the whole console: keep the page,
    // show no messages and say why.
    let mut warning = String::new();
    let scope = if workspace.is_empty() && project.is_empty() {
        None
    } else {
        let resolved = match default_project_id {
            Some(id) => {
                lookup_project_id_guarded_for_caller(
                    &state.reader,
                    &workspace,
                    id,
                    caller,
                    ProjectAccess::Read,
                )
                .await
            }
            None => super::resolve_read_scope(&state, caller, &workspace, &project).await,
        };
        match resolved {
            Ok(s) => Some(s),
            Err(e @ ScopeResolutionError::ProjectNameAmbiguous { .. })
                if caller != ScopeCaller::ProxyUser =>
            {
                let reason = if i18n.tag() == "en" {
                    format!("{e}.")
                } else {
                    i18n.text("web-invalid-scope")
                };
                warning = format!("{reason} {}", i18n.text("web-mailbox-ambiguous-name"));
                None
            }
            Err(e) => {
                return super::page::localized_refusal_response_for_caller(&i18n, caller, &e);
            }
        }
    };
    let (project, link_project) = match scope {
        Some(s) => {
            let stored = match state
                .reader
                .project_name_by_id(s.workspace_id, s.project_id)
                .await
            {
                Ok(Some(name)) => name,
                Ok(None) => return StatusCode::NOT_FOUND.into_response(),
                Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            };
            // Keep the unambiguous request alias in generated links when the
            // stored display name is itself ambiguous with another project.
            let link = if stored == project {
                stored.clone()
            } else {
                match super::resolve_read_scope(&state, caller, &workspace, &stored).await {
                    Ok(by_stored)
                        if by_stored.workspace_id == s.workspace_id
                            && by_stored.project_id == s.project_id =>
                    {
                        stored.clone()
                    }
                    Ok(_) | Err(ScopeResolutionError::ProjectNameAmbiguous { .. }) => project,
                    Err(e) => return super::page::localized_refusal_response(&i18n, &e),
                }
            };
            (stored, link)
        }
        None => (project.clone(), project),
    };
    let filtered_href = |outbox, offset| {
        let mut href = mailbox_href(&workspace, &link_project, outbox, offset);
        if let Some(state) = explicit_state {
            href.push_str("&state=");
            href.push_str(state);
        }
        href
    };
    let recipients = directory
        .into_iter()
        .map(|r| {
            let is_current = r.workspace == workspace && r.project == project;
            let selected = is_current && query.agent.as_deref() == Some(r.agent.as_str());
            RecipientOption {
                label: agent_label(r.agent).into(),
                workspace: r.workspace,
                project: if is_current {
                    link_project.clone()
                } else {
                    r.project
                },
                agent: r.agent.as_str().into(),
                selected,
            }
        })
        .collect::<Vec<_>>();
    let visible = visible_project_labels(&projects);
    let (messages, more) = match &scope {
        Some(scope) if caller == ScopeCaller::ProxyUser => {
            match proxy_message_page(
                &state,
                scope,
                mailbox,
                message_state,
                query.offset,
                &visible,
            )
            .await
            {
                Ok(page) => page,
                Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            }
        }
        Some(scope) => {
            let mut messages = match state
                .reader
                .message_history_filtered(
                    scope.workspace_id,
                    scope.project_id,
                    mailbox,
                    message_state,
                    51,
                    query.offset,
                )
                .await
            {
                Ok(m) => m,
                Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            };
            let more = messages.len() > 50;
            messages.truncate(50);
            (messages, more)
        }
        None => (Vec::new(), false),
    };
    let editing_count = match (&scope, inbox) {
        (Some(scope), true) if caller == ScopeCaller::ProxyUser => {
            match proxy_message_count(
                &state,
                scope,
                MessageBox::Inbox,
                Some(MessageState::Editing),
                &visible,
            )
            .await
            {
                Ok(count) => count,
                Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
            }
        }
        (Some(scope), true) => match state
            .reader
            .editing_message_count(scope.workspace_id, scope.project_id)
            .await
        {
            Ok(count) => count,
            Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
        },
        _ => 0,
    };
    let now = jiff::Timestamp::now();
    let rows = messages
        .into_iter()
        .map(|m| {
            let from = visible
                .get(&(
                    m.origin.from_workspace_id.to_string(),
                    m.origin.from_project_id.to_string(),
                ))
                .cloned()
                .unwrap_or_else(|| i18n.text("web-unreadable-project"));
            let to = visible
                .get(&(m.to_workspace_id.to_string(), m.to_project_id.to_string()))
                .cloned()
                .unwrap_or_else(|| i18n.text("web-unreadable-project"));
            // History retains expired pending mail until the next sweep.
            // An edit already in progress can still be saved or discarded.
            let expired =
                m.state == MessageState::Pending && m.expires_at.is_some_and(|at| at <= now);
            let raw_subject = m.subject.clone().unwrap_or_default();
            MessageRow {
                id: m.id.to_string(),
                raw_subject,
                subject: m
                    .subject
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| i18n.text("web-untitled-message")),
                body: m.body,
                from,
                to,
                agent: m
                    .to_agent
                    .map(|a| agent_label(a).to_owned())
                    .unwrap_or_else(|| i18n.text("web-any-project-agent")),
                session: m.to_session.map(|s| s.to_string()).unwrap_or_default(),
                environment: m.to_environment.map(String::from).unwrap_or_default(),
                expires: m.expires_at.map(|at| at.to_string()).unwrap_or_default(),
                broadcast: m.broadcast,
                intent: m
                    .intent
                    .map(|intent| intent.as_str().to_owned())
                    .unwrap_or_default(),
                state: if expired { "expired" } else { m.state.as_str() }.into(),
                state_label: if expired {
                    i18n.text("web-expired")
                } else if i18n.tag() == "en" {
                    match m.state {
                        MessageState::Pending => "Queued",
                        MessageState::Claimed => "Collected",
                        MessageState::Cancelled => "Cancelled",
                        MessageState::Editing => "Editing",
                    }
                    .to_owned()
                } else {
                    i18n.status(m.state.as_str())
                },
                when: i18n.relative(&m.created_at.to_string()),
            }
        })
        .collect();
    let scopes: Vec<_> = projects
        .into_iter()
        .map(|p| {
            let selected = scope.is_some_and(|s| {
                p.workspace_id == s.workspace_id.to_string()
                    && p.project_id == s.project_id.to_string()
            });
            let route_project = if selected {
                link_project.clone()
            } else {
                p.project_name.clone()
            };
            ScopeOption {
                pending: pending
                    .get(&(p.workspace_name.clone(), p.project_name.clone()))
                    .copied()
                    .unwrap_or(0),
                inbox_href: format!(
                    "{}&state=pending",
                    mailbox_href(&p.workspace_name, &route_project, false, 0)
                ),
                selected,
                workspace: p.workspace_name,
                project: p.project_name,
                route_project,
            }
        })
        .collect();
    let view = InboxView {
        i18n: i18n.clone(),
        pending_total: scopes
            .iter()
            .fold(0_u64, |total, s| total.saturating_add(s.pending)),
        pending_projects: scopes.iter().filter(|s| s.pending > 0).count(),
        scopes,
        editing_count,
        editing_href: format!(
            "{}&state=editing",
            mailbox_href(&workspace, &link_project, false, 0)
        ),
        inbox_href: filtered_href(false, 0),
        outbox_href: filtered_href(true, 0),
        state: message_state.map_or("", |s| s.as_str()).into(),
        previous: if query.offset > 0 {
            filtered_href(!inbox, query.offset.saturating_sub(50))
        } else {
            String::new()
        },
        next: if more {
            filtered_href(!inbox, query.offset.saturating_add(50))
        } else {
            String::new()
        },
        can_send: scope.is_some()
            && recipients
                .iter()
                .any(|r| r.workspace == workspace && r.project == link_project),
        needs_write_token: legacy.is_some(),
        warning,
        project_href: project_href(&workspace, &link_project),
        workspace,
        project,
        link_project,
        recipients,
        rows,
        inbox,
    };
    match view.render() {
        Ok(html) => super::private_page(html),
        Err(_) => StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    }
}

/// The projects, pending mail and registered agents a listing page shows.
pub(super) struct Listings {
    pub(super) projects: Vec<ai_memory_store::ProjectSummary>,
    pub(super) counts: Vec<ai_memory_store::InboxCount>,
    pub(super) directory: Vec<ai_memory_store::RegisteredAgent>,
}

/// Read [`Listings`] for `caller`; the store filters each query by it.
///
/// A trusted-proxy caller gets a second pass here: a name two projects answer
/// to is left out, as opening it by name answers not-found, and mail with an
/// endpoint it cannot read is not counted.
pub(super) async fn listings_for_caller(
    state: &WebState,
    caller: ScopeCaller,
) -> Result<Listings, StatusCode> {
    let failed = |_| StatusCode::INTERNAL_SERVER_ERROR;
    let (projects, counts, directory) = tokio::try_join!(
        state.reader.list_projects_with_stats(caller),
        // One grouped query for every card; the badge shows only where mail waits.
        state.reader.pending_inbox_counts(caller),
        state.reader.registered_agents(caller),
    )
    .map_err(failed)?;
    if caller != ScopeCaller::ProxyUser {
        return Ok(Listings {
            projects,
            counts,
            directory,
        });
    }
    let mut cache = super::api::RequestReadCache::default();
    let projects = super::api::projects_for_caller(state, caller, projects, &mut cache)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let counts = proxy_counts_for_projects(state, &projects).await?;
    let mut readable = Vec::with_capacity(directory.len());
    for agent in directory {
        if super::api::caller_can_read(state, caller, &agent.workspace, &agent.project, &mut cache)
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
        {
            readable.push(agent);
        }
    }
    Ok(Listings {
        projects,
        counts,
        directory: readable,
    })
}

fn visible_project_labels(
    projects: &[ai_memory_store::ProjectSummary],
) -> HashMap<(String, String), String> {
    projects
        .iter()
        .map(|project| {
            (
                (project.workspace_id.clone(), project.project_id.clone()),
                format!("{} / {}", project.workspace_name, project.project_name),
            )
        })
        .collect()
}

fn proxy_message_visible(
    message: &AgentMessage,
    visible: &HashMap<(String, String), String>,
) -> bool {
    let from = (
        message.origin.from_workspace_id.to_string(),
        message.origin.from_project_id.to_string(),
    );
    let to = (
        message.to_workspace_id.to_string(),
        message.to_project_id.to_string(),
    );
    visible.contains_key(&from) && visible.contains_key(&to)
}

/// Fetch a page only after removing messages with an unreadable endpoint.
/// Batches are scanned until the requested page is full or the history is
/// exhausted, so unreadable rows cannot consume the page's limit.
async fn proxy_message_page(
    state: &WebState,
    scope: &ai_memory_store::ResolvedScope,
    mailbox: MessageBox,
    message_state: Option<MessageState>,
    offset: usize,
    visible: &HashMap<(String, String), String>,
) -> Result<(Vec<AgentMessage>, bool), StatusCode> {
    let mut found = Vec::new();
    let mut after = None;
    #[cfg(test)]
    let batch_size = super::test_batch::batch_size(scope.project_id);
    #[cfg(not(test))]
    let batch_size = 100;
    loop {
        let batch = state
            .reader
            .message_history_filtered_after(
                scope.workspace_id,
                scope.project_id,
                mailbox,
                message_state,
                batch_size,
                after,
            )
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let batch_len = batch.len();
        let next_after = batch
            .last()
            .map(|message| (message.created_at.as_microsecond(), message.id));
        for message in batch {
            if proxy_message_visible(&message, visible) {
                found.push(message);
            }
        }
        #[cfg(test)]
        super::test_batch::pause(scope.project_id).await;
        if batch_len < batch_size || found.len() >= offset.saturating_add(51) {
            break;
        }
        after = next_after;
    }
    let more = found.len() > offset.saturating_add(50);
    let messages = found.into_iter().skip(offset).take(50).collect();
    Ok((messages, more))
}

async fn proxy_message_count(
    state: &WebState,
    scope: &ai_memory_store::ResolvedScope,
    mailbox: MessageBox,
    message_state: Option<MessageState>,
    visible: &HashMap<(String, String), String>,
) -> Result<usize, StatusCode> {
    let mut total = 0_usize;
    let mut after = None;
    #[cfg(test)]
    let batch_size = super::test_batch::batch_size(scope.project_id);
    #[cfg(not(test))]
    let batch_size = 100;
    loop {
        let batch = state
            .reader
            .message_history_filtered_after(
                scope.workspace_id,
                scope.project_id,
                mailbox,
                message_state,
                batch_size,
                after,
            )
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let batch_len = batch.len();
        let next_after = batch
            .last()
            .map(|message| (message.created_at.as_microsecond(), message.id));
        total += batch
            .iter()
            .filter(|message| proxy_message_visible(message, visible))
            .count();
        if batch_len < batch_size {
            break;
        }
        after = next_after;
    }
    Ok(total)
}

/// Count pending mail for already-filtered projects, applying the same
/// sender and recipient visibility gate as the project mailbox.
async fn proxy_counts_for_projects(
    state: &WebState,
    projects: &[ai_memory_store::ProjectSummary],
) -> Result<Vec<ai_memory_store::InboxCount>, StatusCode> {
    let visible = visible_project_labels(projects);
    let mut counts = Vec::new();
    for project in projects {
        let workspace_id = match project.workspace_id.parse::<ai_memory_core::WorkspaceId>() {
            Ok(id) => id,
            Err(_) => continue,
        };
        let project_id = match project.project_id.parse::<ProjectId>() {
            Ok(id) => id,
            Err(_) => continue,
        };
        let scope = ai_memory_store::ResolvedScope {
            workspace_id,
            project_id,
        };
        let pending = proxy_message_count(
            state,
            &scope,
            MessageBox::Inbox,
            Some(MessageState::Pending),
            &visible,
        )
        .await?;
        if pending > 0 {
            counts.push(ai_memory_store::InboxCount {
                workspace_name: project.workspace_name.clone(),
                project_name: project.project_name.clone(),
                pending: pending as u64,
            });
        }
    }
    Ok(counts)
}

#[derive(Deserialize)]
pub(crate) struct ComposeMessage {
    from_workspace: String,
    from_project: String,
    to_workspace: String,
    to_project: String,
    to_agent: String,
    subject: String,
    body: String,
}

fn error(status: StatusCode, message: &str) -> Response {
    (status, Json(serde_json::json!({"error":message}))).into_response()
}

/// What a browser write needs after the checks every write shares.
struct BrowserWriter {
    caller: ScopeCaller,
    distinguishes: bool,
}

/// The checks every browser write to the mailbox shares: the UI header, the
/// same-origin check, a signed-in operator when operators are distinguished,
/// and the normal-write capability.
async fn authorize_browser_write(
    state: &WebState,
    viewer: Option<axum::Extension<ai_memory_core::AuthorizedViewer>>,
    level: Option<axum::Extension<AuthLevel>>,
    headers: &HeaderMap,
) -> Result<BrowserWriter, Response> {
    let caller = super::caller_from_auth(level, viewer);
    // A custom header plus JSON prevents a cross-site form from using cached
    // Basic credentials. Cookie sessions additionally pass dual-auth CSRF.
    if headers.get("x-ai-memory-ui").and_then(|h| h.to_str().ok()) != Some("1") {
        return Err(error(
            StatusCode::FORBIDDEN,
            "Refresh the inbox and try again.",
        ));
    }
    if let Some(origin) = headers.get("origin").and_then(|h| h.to_str().ok()) {
        let authority = origin
            .parse::<axum::http::Uri>()
            .ok()
            .and_then(|u| u.authority().map(|a| a.as_str().to_owned()));
        if authority.as_deref() != headers.get("host").and_then(|h| h.to_str().ok()) {
            return Err(error(
                StatusCode::FORBIDDEN,
                "Messages must be sent from this dashboard.",
            ));
        }
    }
    let distinguishes = state
        .reader
        .distinguishes_operators(state.trusted_proxy_identity)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())?;
    let level = level.map_or(AuthLevel::Anonymous, |l| l.0);
    if distinguishes && level == AuthLevel::Anonymous {
        return Err(error(
            StatusCode::UNAUTHORIZED,
            "Sign in to send a message.",
        ));
    }
    if level
        .authorize(Capability::NormalWrite, distinguishes)
        .is_err()
    {
        return Err(StatusCode::FORBIDDEN.into_response());
    }
    Ok(BrowserWriter {
        caller,
        distinguishes,
    })
}

pub(crate) async fn send(
    State(state): State<Arc<WebState>>,
    viewer: Option<axum::Extension<ai_memory_core::AuthorizedViewer>>,
    actor: Option<axum::Extension<ActorContext>>,
    level: Option<axum::Extension<AuthLevel>>,
    headers: HeaderMap,
    Json(input): Json<ComposeMessage>,
) -> Response {
    let BrowserWriter {
        caller,
        distinguishes,
    } = match authorize_browser_write(&state, viewer, level, &headers).await {
        Ok(writer) => writer,
        Err(refusal) => return refusal,
    };
    let source = match lookup_existing_scope_guarded_for_caller(
        &state.reader,
        &input.from_workspace,
        &input.from_project,
        caller,
        ProjectAccess::Write,
    )
    .await
    {
        Ok(s) => s,
        Err(e) => return super::page::refusal_response(&e),
    };
    let target = match lookup_existing_scope_guarded_for_caller(
        &state.reader,
        &input.to_workspace,
        &input.to_project,
        caller,
        ProjectAccess::Write,
    )
    .await
    {
        Ok(s) => s,
        Err(e) => return super::page::refusal_response(&e),
    };
    let agent = AgentKind::from_wire(&input.to_agent);
    if agent.as_str() != input.to_agent {
        return error(StatusCode::BAD_REQUEST, "Select a registered agent.");
    }
    let known = match state
        .reader
        .agent_usage(
            target.workspace_id,
            target.project_id,
            ai_memory_core::OwnerFilter::Any,
        )
        .await
    {
        Ok(rows) => rows.iter().any(|r| r.agent == input.to_agent),
        Err(_) => return StatusCode::INTERNAL_SERVER_ERROR.into_response(),
    };
    if !known {
        return error(
            StatusCode::BAD_REQUEST,
            "That agent has no registered session in the recipient project.",
        );
    }
    if input.body.trim().is_empty()
        || input.body.chars().count() > 8_000
        || input.subject.chars().count() > 200
    {
        return error(
            StatusCode::BAD_REQUEST,
            "Enter a message up to 8,000 characters and a subject up to 200 characters.",
        );
    }
    let actor = actor.map_or_else(ActorContext::anonymous, |a| a.0);
    let message = NewAgentMessage {
        from_workspace_id: source.workspace_id,
        from_project_id: source.project_id,
        from_agent: AgentKind::Other,
        from_session_id: None,
        from_owner_user: ai_memory_core::owner_stamp(actor.identity_key().as_ref(), distinguishes),
        to_workspace_id: target.workspace_id,
        to_project_id: target.project_id,
        to_agent: Some(agent),
        to_session: None,
        subject: Some(input.subject.trim().to_owned()),
        body: input.body.trim().to_owned(),
        nature: ai_memory_core::MessageNature::Unknown,
        intent: None,
        to_environment: None,
        evidence: None,
        expires_at: None,
        broadcast: false,
    };
    // Both grants checked above are checked again as the message is queued
    // (GHSA-4574-3j4v-5v5f).
    let wiki = state.wiki.for_caller(
        caller,
        &[
            (source.workspace_id, source.project_id, ProjectAccess::Write),
            (target.workspace_id, target.project_id, ProjectAccess::Write),
        ],
    );
    match wiki.send_agent_message(message, actor).await {
        Ok(id) => (
            StatusCode::CREATED,
            Json(serde_json::json!({"message_id":id.to_string(),"state":"pending"})),
        )
            .into_response(),
        Err(ai_memory_wiki::WikiError::Store(ai_memory_store::StoreError::InvalidState(_))) => {
            error(
                StatusCode::CONFLICT,
                "This inbox is full. An agent must collect pending mail first.",
            )
        }
        Err(e) => {
            tracing::warn!(error=%e,"browser message refused");
            error(
                StatusCode::FORBIDDEN,
                "The message could not be queued. Check project access and message admission policy.",
            )
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct EditMessage {
    workspace: String,
    project: String,
    #[serde(default)]
    subject: Option<String>,
    #[serde(default)]
    body: Option<String>,
}

/// Resolve the message a browser edit targets, and refuse unless the caller
/// could have sent it: write access to the recipient mailbox it sits in and to
/// the project it came from. Without the second check, anyone who can write to
/// a project could rewrite what another project's agent asked it to do.
///
/// Also returns the wiki the edit must go through: it re-checks both grants as
/// the edit runs, so one revoked after this check still stops it
/// (GHSA-4574-3j4v-5v5f).
async fn editable_message(
    state: &WebState,
    writer: &BrowserWriter,
    raw_id: &str,
    input: &EditMessage,
) -> Result<
    (
        ai_memory_core::WorkspaceId,
        ai_memory_core::ProjectId,
        ai_memory_core::MessageId,
        ai_memory_wiki::Wiki,
    ),
    Response,
> {
    let id = raw_id
        .parse::<ai_memory_core::MessageId>()
        .map_err(|_| error(StatusCode::BAD_REQUEST, "That is not a message id."))?;
    let target = lookup_existing_scope_guarded_for_caller(
        &state.reader,
        &input.workspace,
        &input.project,
        writer.caller,
        ProjectAccess::Write,
    )
    .await
    .map_err(|e| super::page::refusal_response(&e))?;
    let message = state
        .reader
        .message_in_mailbox(target.workspace_id, target.project_id, id)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())?
        .ok_or_else(|| {
            error(
                StatusCode::NOT_FOUND,
                "That message is not in this mailbox.",
            )
        })?;
    let visible = state
        .reader
        .list_projects_with_stats(writer.caller)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())?;
    let Some(origin) = visible.into_iter().find(|p| {
        p.workspace_id == message.origin.from_workspace_id.to_string()
            && p.project_id == message.origin.from_project_id.to_string()
    }) else {
        return Err(error(
            StatusCode::FORBIDDEN,
            "You cannot edit mail sent from a project you cannot write to.",
        ));
    };
    lookup_project_id_guarded_for_caller(
        &state.reader,
        &origin.workspace_name,
        message.origin.from_project_id,
        writer.caller,
        ProjectAccess::Write,
    )
    .await
    .map_err(|e| super::page::refusal_response(&e))?;
    let wiki = state.wiki.for_caller(
        writer.caller,
        &[
            (target.workspace_id, target.project_id, ProjectAccess::Write),
            (
                message.origin.from_workspace_id,
                message.origin.from_project_id,
                ProjectAccess::Write,
            ),
        ],
    );
    Ok((target.workspace_id, target.project_id, id, wiki))
}

/// A failed hold or release: a grant revoked mid-request is a refusal.
fn edit_hold_error(e: &ai_memory_wiki::WikiError) -> Response {
    if matches!(
        e,
        ai_memory_wiki::WikiError::Store(ai_memory_store::StoreError::Forbidden(_))
    ) {
        return error(
            StatusCode::FORBIDDEN,
            "The message could not be changed. Check project access.",
        );
    }
    StatusCode::INTERNAL_SERVER_ERROR.into_response()
}

/// Take a queued message out of the queue so it can be edited.
pub(crate) async fn begin_edit(
    State(state): State<Arc<WebState>>,
    viewer: Option<axum::Extension<ai_memory_core::AuthorizedViewer>>,
    level: Option<axum::Extension<AuthLevel>>,
    headers: HeaderMap,
    axum::extract::Path(raw_id): axum::extract::Path<String>,
    Json(input): Json<EditMessage>,
) -> Response {
    let writer = match authorize_browser_write(&state, viewer, level, &headers).await {
        Ok(writer) => writer,
        Err(refusal) => return refusal,
    };
    let (workspace_id, project_id, id, wiki) =
        match editable_message(&state, &writer, &raw_id, &input).await {
            Ok(target) => target,
            Err(refusal) => return refusal,
        };
    match wiki
        .begin_agent_message_edit(workspace_id, project_id, id)
        .await
    {
        Ok(Some(message)) => Json(serde_json::json!({
            "message_id": message.id.to_string(),
            "state": message.state.as_str(),
            "subject": message.subject.unwrap_or_default(),
            "body": message.body,
        }))
        .into_response(),
        Ok(None) => error(
            StatusCode::CONFLICT,
            "An agent already collected this message, or it is no longer queued.",
        ),
        Err(e) => edit_hold_error(&e),
    }
}

/// Save new text for a held message and return it to the queue.
pub(crate) async fn save_edit(
    State(state): State<Arc<WebState>>,
    viewer: Option<axum::Extension<ai_memory_core::AuthorizedViewer>>,
    actor: Option<axum::Extension<ActorContext>>,
    level: Option<axum::Extension<AuthLevel>>,
    headers: HeaderMap,
    axum::extract::Path(raw_id): axum::extract::Path<String>,
    Json(input): Json<EditMessage>,
) -> Response {
    let writer = match authorize_browser_write(&state, viewer, level, &headers).await {
        Ok(writer) => writer,
        Err(refusal) => return refusal,
    };
    let (workspace_id, project_id, id, wiki) =
        match editable_message(&state, &writer, &raw_id, &input).await {
            Ok(target) => target,
            Err(refusal) => return refusal,
        };
    let body = input.body.clone().unwrap_or_default();
    let subject = input.subject.clone().unwrap_or_default();
    if body.trim().is_empty() || body.chars().count() > 8_000 || subject.chars().count() > 200 {
        return error(
            StatusCode::BAD_REQUEST,
            "Enter a message up to 8,000 characters and a subject up to 200 characters.",
        );
    }
    let actor = actor.map_or_else(ActorContext::anonymous, |a| a.0);
    match wiki
        .save_agent_message_edit(
            workspace_id,
            project_id,
            id,
            Some(subject.trim().to_owned()),
            body.trim().to_owned(),
            actor,
        )
        .await
    {
        Ok(true) => Json(serde_json::json!({"message_id": id.to_string(), "state": "pending"}))
            .into_response(),
        Ok(false) => error(
            StatusCode::CONFLICT,
            "This message is no longer being edited.",
        ),
        Err(e) => {
            tracing::warn!(error=%e,"browser message edit refused");
            error(
                StatusCode::FORBIDDEN,
                "The message could not be saved. Check project access and message admission policy.",
            )
        }
    }
}

/// Return a held message to the queue without changing it.
pub(crate) async fn release_edit(
    State(state): State<Arc<WebState>>,
    viewer: Option<axum::Extension<ai_memory_core::AuthorizedViewer>>,
    level: Option<axum::Extension<AuthLevel>>,
    headers: HeaderMap,
    axum::extract::Path(raw_id): axum::extract::Path<String>,
    Json(input): Json<EditMessage>,
) -> Response {
    let writer = match authorize_browser_write(&state, viewer, level, &headers).await {
        Ok(writer) => writer,
        Err(refusal) => return refusal,
    };
    let (workspace_id, project_id, id, wiki) =
        match editable_message(&state, &writer, &raw_id, &input).await {
            Ok(target) => target,
            Err(refusal) => return refusal,
        };
    match wiki
        .release_agent_message_edit(workspace_id, project_id, id)
        .await
    {
        Ok(true) => Json(serde_json::json!({"message_id": id.to_string(), "state": "pending"}))
            .into_response(),
        Ok(false) => error(
            StatusCode::CONFLICT,
            "This message is no longer being edited.",
        ),
        Err(e) => edit_hold_error(&e),
    }
}
