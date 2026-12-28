//! Adversarial tests for the `/management/v1` page routes: the permission
//! probe and write/patch/delete under a human session with CSRF.
//!
//! Every refusal is asserted against the real wiki or store state (no file,
//! no new version), never only the status code. The deployment is
//! multi-user: a root session, a user with a read grant and a user with a
//! write grant on one restricted project, a user with no grant, and one with
//! a workspace-only grant for the reserved-scope case.

use std::sync::{Arc, Mutex};

use ai_memory_core::{
    ActorContext, AuthLevel, NewUser, ProjectId, Tier, UserId, UserRole, WorkspaceId,
};
use ai_memory_mcp::{
    HumanAuthRuntime,
    auth::AuthState,
    human_auth::LoginLimiter,
    page_management::{PageManagementState, router},
    server::{SlotDecision, place_slot_decision},
};
use ai_memory_store::{AccessMode, GrantLevel, Store, hash_session_secret};
use ai_memory_wiki::{
    AdmissionChain, AdmissionOp, FailurePolicy, WebhookConfig, Wiki, WritePageRequest,
};
use axum::{
    Router,
    body::Body,
    http::{Request, StatusCode},
    routing::post,
};
use serde_json::{Value, json};
use tempfile::TempDir;
use tower::ServiceExt;

const SECRET_MARKER: &str = "TOPSECRET-LEAK-CHECK-9f3";
/// The probe phrase that makes the guard webhook answer 500 (unavailable).
const UNAVAILABLE_PROBE: &str = "UNAVAILABLE-PROBE-7c1";
const WRITE_URI: &str = "/management/v1/pages/write";
const PATCH_URI: &str = "/management/v1/pages/patch";
const DELETE_URI: &str = "/management/v1/pages/delete";

struct Browser {
    cookie: String,
    csrf: String,
    user: UserId,
}

struct Harness {
    _tmp: TempDir,
    store: Store,
    wiki: Wiki,
    router: Router,
    root: Browser,
    writer: Browser,
    reader: Browser,
    carol: Browser,
    wsuser: Browser,
    ws: WorkspaceId,
    secret: ProjectId,
    profile: ProjectId,
}

async fn browser(store: &Store, name: &str, role: UserRole) -> Browser {
    let phc = ai_memory_store::password::hash_password("password-for-test".into())
        .await
        .unwrap();
    let user = store
        .writer
        .create_human_user(
            NewUser {
                username: name.into(),
                name: None,
                email: None,
            },
            role,
            Some(phc.clone()),
            false,
        )
        .await
        .unwrap();
    let secret = ai_memory_store::web_sessions::generate_session_secret().unwrap();
    let csrf = ai_memory_store::web_sessions::generate_csrf_secret().unwrap();
    store
        .writer
        .issue_web_session(
            user,
            phc,
            role,
            false,
            hash_session_secret(&secret),
            hash_session_secret(&csrf),
        )
        .await
        .unwrap();
    Browser {
        user,
        cookie: format!("ai_memory_session={secret}; ai_memory_csrf={csrf}"),
        csrf,
    }
}

async fn harness_with_chain(chain: Option<AdmissionChain>, per_user_slots: bool) -> Harness {
    let tmp = TempDir::new().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let mut wiki = Wiki::new(tmp.path(), store.writer.clone())
        .unwrap()
        .with_store_reader(store.reader.clone());
    if let Some(chain) = chain {
        wiki = wiki.with_admission_chain(chain);
    }
    let root = browser(&store, "root", UserRole::Root).await;
    let writer = browser(&store, "writer", UserRole::User).await;
    let reader = browser(&store, "reader", UserRole::User).await;
    let carol = browser(&store, "carol", UserRole::User).await;
    let wsuser = browser(&store, "wsuser", UserRole::User).await;
    let ws = store
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    // The open project the probe reports read+write for everyone.
    store
        .writer
        .get_or_create_project(ws, "app", None)
        .await
        .unwrap();
    let secret = store
        .writer
        .get_or_create_project(ws, "secret", None)
        .await
        .unwrap();
    store
        .writer
        .set_access_mode(secret, AccessMode::Restricted)
        .await
        .unwrap();
    let profile = store
        .writer
        .get_or_create_project(ws, "_profile", None)
        .await
        .unwrap();
    store
        .writer
        .grant_memory(reader.user, secret, GrantLevel::Read, None)
        .await
        .unwrap();
    store
        .writer
        .grant_memory(writer.user, secret, GrantLevel::Write, None)
        .await
        .unwrap();
    store
        .writer
        .grant_workspace(wsuser.user, ws, GrantLevel::Write, None)
        .await
        .unwrap();
    let auth = Arc::new(
        AuthState::new(Some("root-bearer".into())).with_human(HumanAuthRuntime {
            reader: store.reader.clone(),
            writer: store.writer.clone(),
            recovery_token_hash: None,
            root_username: "root".into(),
            root_name: None,
            root_email: None,
            reserved_passwords: vec![],
            trusted_proxy_cidrs: vec![],
            limiter: Arc::new(LoginLimiter::default()),
        }),
    );
    let router = router(
        PageManagementState {
            reader: store.reader.clone(),
            wiki: wiki.clone(),
            // The same config bit the MCP server is built with; the slot
            // tests below turn it on.
            per_user_slots,
            trusted_proxy_identity: false,
        },
        auth,
    );
    Harness {
        _tmp: tmp,
        store,
        wiki,
        router,
        root,
        writer,
        reader,
        carol,
        wsuser,
        ws,
        secret,
        profile,
    }
}

async fn harness() -> Harness {
    harness_with_chain(None, false).await
}

async fn call(
    h: &Harness,
    browser: Option<&Browser>,
    method: &str,
    uri: &str,
    body: Value,
    csrf: bool,
) -> (StatusCode, Value, String) {
    let mut request = Request::builder()
        .method(method)
        .uri(uri)
        .header("content-type", "application/json");
    if let Some(browser) = browser {
        request = request.header("cookie", &browser.cookie);
        if csrf {
            request = request.header("x-csrf-token", &browser.csrf);
        }
    }
    let response = h
        .router
        .clone()
        .oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    assert_eq!(response.headers()["cache-control"], "private, no-store");
    let status = response.status();
    let text = String::from_utf8(
        axum::body::to_bytes(response.into_body(), 1_000_000)
            .await
            .unwrap()
            .to_vec(),
    )
    .unwrap();
    (
        status,
        serde_json::from_str(&text).unwrap_or(Value::Null),
        text,
    )
}

fn probe_uri(workspace: &str, project: &str) -> String {
    format!("/management/v1/access?workspace={workspace}&project={project}")
}

fn write_body(_h: &Harness, project: &str, path: &str, content: &str) -> Value {
    json!({
        "workspace": "default",
        "project": project,
        "path": path,
        "content": content,
        "create_only": true,
    })
}

#[tokio::test]
async fn a_conflict_in_a_project_without_pages_creates_nothing_on_disk() {
    let h = harness().await;
    let project = h.wiki.project_root(h.ws, h.secret);
    let checkpoints = h.wiki.git().recent_checkpoints(10).unwrap().len();
    for uri in [WRITE_URI, DELETE_URI] {
        let body = json!({
            "workspace": "default", "project": "secret", "path": "notes/a.md",
            "content": "x", "expected_page_id": "01234567-0123-4123-8123-012345678901",
        });
        let (status, _, text) = call(&h, Some(&h.writer), "POST", uri, body, true).await;
        assert_eq!(status, StatusCode::CONFLICT, "{uri}: {text}");
        assert!(!project.exists(), "{uri} created {}", project.display());
        let now = h.wiki.git().recent_checkpoints(10).unwrap().len();
        assert_eq!(now, checkpoints, "{uri}");
    }
    let body = write_body(&h, "secret", "notes/a.md", "x");
    let (status, _, text) = call(&h, Some(&h.writer), "POST", WRITE_URI, body, true).await;
    assert_eq!(status, StatusCode::OK, "{text}");
    assert!(project.join("_meta.md").is_file());
}

async fn latest(h: &Harness, project: ProjectId, path: &str) -> Option<ai_memory_core::PageId> {
    h.store
        .reader
        .latest_page_id_by_ids(h.ws, project, path.to_string())
        .await
        .unwrap()
}

fn page_path(path: &str) -> ai_memory_core::PagePath {
    ai_memory_core::PagePath::new(path).unwrap()
}

// ---------------------------------------------------------------------
// access and authentication
// ---------------------------------------------------------------------

#[tokio::test]
async fn anonymous_and_machine_bearer_get_401() {
    let h = harness().await;
    let uri = probe_uri("default", "secret");
    assert_eq!(
        call(&h, None, "GET", &uri, Value::Null, false).await.0,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        call(
            &h,
            None,
            "POST",
            WRITE_URI,
            write_body(&h, "secret", "a.md", "x"),
            true
        )
        .await
        .0,
        StatusCode::UNAUTHORIZED
    );
    // A valid machine key is still not a browser session here.
    for (method, uri) in [
        ("GET", probe_uri("default", "secret")),
        ("POST", WRITE_URI.to_string()),
    ] {
        let response = h
            .router
            .clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(&uri)
                    .header("authorization", "Bearer root-bearer")
                    .body(Body::from(Value::Null.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::UNAUTHORIZED,
            "machine bearer cannot authenticate browser page management"
        );
    }
    assert!(!h.wiki.abs_path(h.ws, h.secret, &page_path("a.md")).exists());
}

#[tokio::test]
async fn post_without_csrf_is_refused_and_writes_nothing() {
    let h = harness().await;
    let (status, body, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        write_body(&h, "secret", "notes/nocsrf.md", "no csrf here"),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(body["error"], "csrf required");
    let (status, _, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        DELETE_URI,
        json!({"workspace": "default", "project": "secret", "path": "notes/nocsrf.md",
               "expected_page_id": "01234567-0123-4123-8123-012345678901"}),
        false,
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert!(
        !h.wiki
            .abs_path(h.ws, h.secret, &page_path("notes/nocsrf.md"))
            .exists()
    );
    assert!(latest(&h, h.secret, "notes/nocsrf.md").await.is_none());
}

#[tokio::test]
async fn probe_reports_read_write_admin_per_grant() {
    let h = harness().await;
    let uri = probe_uri("default", "secret");
    let (status, body, _) = call(&h, Some(&h.reader), "GET", &uri, Value::Null, false).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"read": true, "write": false, "admin": false}));
    let (_, body, _) = call(&h, Some(&h.writer), "GET", &uri, Value::Null, false).await;
    assert_eq!(body, json!({"read": true, "write": true, "admin": false}));
    let (_, body, _) = call(&h, Some(&h.root), "GET", &uri, Value::Null, false).await;
    assert_eq!(body, json!({"read": true, "write": true, "admin": true}));
    // The open project admits everyone to read and write, as ProjectAuthz
    // decides it — the probe reports the same decision the routes run.
    let open = probe_uri("default", "app");
    let (_, body, _) = call(&h, Some(&h.carol), "GET", &open, Value::Null, false).await;
    assert_eq!(body, json!({"read": true, "write": true, "admin": false}));
}

#[tokio::test]
async fn probe_requires_both_coordinates() {
    let h = harness().await;
    for uri in [
        "/management/v1/access",
        "/management/v1/access?workspace=default",
        "/management/v1/access?project=secret",
        "/management/v1/access?workspace=&project=secret",
    ] {
        let (status, _, _) = call(&h, Some(&h.root), "GET", uri, Value::Null, false).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "for {uri}");
    }
}

#[tokio::test]
async fn unreadable_and_missing_projects_answer_identically() {
    let h = harness().await;
    // A project that exists but carol may not read, and one that does not
    // exist at all: same status, byte-identical body, on the probe and on
    // every page route — existence never leaks.
    let (_, _, forbidden) = call(
        &h,
        Some(&h.carol),
        "GET",
        &probe_uri("default", "secret"),
        Value::Null,
        false,
    )
    .await;
    let (_, _, missing) = call(
        &h,
        Some(&h.carol),
        "GET",
        &probe_uri("default", "ghost"),
        Value::Null,
        false,
    )
    .await;
    assert!(forbidden.contains("\"not_found\""));
    assert_eq!(forbidden, missing);
    let status = call(
        &h,
        Some(&h.carol),
        "GET",
        &probe_uri("default", "secret"),
        Value::Null,
        false,
    )
    .await
    .0;
    assert_eq!(status, StatusCode::NOT_FOUND);
    for (uri, body) in [
        (
            WRITE_URI.to_string(),
            write_body(&h, "secret", "notes/x.md", "x"),
        ),
        (
            PATCH_URI.to_string(),
            json!({"workspace": "default", "project": "secret", "path": "notes/x.md",
                   "expected_page_id": "01234567-0123-4123-8123-012345678901", "edits": []}),
        ),
        (
            DELETE_URI.to_string(),
            json!({"workspace": "default", "project": "secret", "path": "notes/x.md",
                   "expected_page_id": "01234567-0123-4123-8123-012345678901"}),
        ),
    ] {
        let (status, _, text) = call(&h, Some(&h.carol), "POST", &uri, body, true).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "for {uri}");
        assert_eq!(text, missing, "page routes answer like the probe");
    }
    assert!(
        !h.wiki
            .abs_path(h.ws, h.secret, &page_path("notes/x.md"))
            .exists()
    );
}

#[tokio::test]
async fn reader_is_refused_write_patch_and_delete() {
    let h = harness().await;
    // The page exists first, written by its writer; every reader attempt
    // must leave the real state untouched.
    let (status, _, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        write_body(&h, "secret", "notes/ro.md", "# Locked\n\nOriginal.\n"),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let before = h
        .wiki
        .read_page(h.ws, h.secret, &page_path("notes/ro.md"))
        .unwrap();
    let page_id = latest(&h, h.secret, "notes/ro.md").await.unwrap();
    let attempts: [(&str, Value); 3] = [
        (
            WRITE_URI,
            json!({"workspace": "default", "project": "secret", "path": "notes/ro.md",
                   "content": " overwritten", "create_only": true}),
        ),
        (
            PATCH_URI,
            json!({"workspace": "default", "project": "secret", "path": "notes/ro.md",
                   "expected_page_id": page_id.to_string(), "edits": []}),
        ),
        (
            DELETE_URI,
            json!({"workspace": "default", "project": "secret", "path": "notes/ro.md",
                   "expected_page_id": page_id.to_string()}),
        ),
    ];
    for (uri, body) in attempts {
        let (status, body_out, _) = call(&h, Some(&h.reader), "POST", uri, body, true).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "for {uri}");
        assert_eq!(body_out["error"], "no_write_access", "for {uri}");
    }
    let after = h
        .wiki
        .read_page(h.ws, h.secret, &page_path("notes/ro.md"))
        .unwrap();
    assert_eq!(after.body, before.body);
    assert_eq!(after.frontmatter, before.frontmatter);
    assert_eq!(latest(&h, h.secret, "notes/ro.md").await.unwrap(), page_id);
}

#[tokio::test]
async fn workspace_grant_does_not_reach_the_reserved_profile() {
    let h = harness().await;
    // wsuser holds a write grant on the whole workspace; the shared profile
    // scope is reserved, so ProjectAuthz still refuses it — no shortcut.
    let body = json!({
        "workspace": "default",
        "project": "_profile",
        "path": "notes/sneaky.md",
        "content": "# Sneaky\n\nShould not land.\n",
        "create_only": true,
    });
    let (status, out, _) = call(&h, Some(&h.wsuser), "POST", WRITE_URI, body, true).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(out["error"], "no_write_access");
    assert!(
        !h.wiki
            .abs_path(h.ws, h.profile, &page_path("notes/sneaky.md"))
            .exists()
    );
    assert!(latest(&h, h.profile, "notes/sneaky.md").await.is_none());
    // Control: root, the operator, reaches the same reserved scope.
    let (status, _, _) = call(
        &h,
        Some(&h.root),
        "POST",
        WRITE_URI,
        json!({
            "workspace": "default",
            "project": "_profile",
            "path": "notes/root-ok.md",
            "content": "# Root\n\nAllowed.\n",
            "create_only": true,
        }),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

// ---------------------------------------------------------------------
// write
// ---------------------------------------------------------------------

#[tokio::test]
async fn write_create_only_stamps_the_session_person() {
    let h = harness().await;
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        write_body(
            &h,
            "secret",
            "notes/who.md",
            "# Who\n\nWritten by the writer.\n",
        ),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let page_id = out["page_id"].as_str().unwrap();
    assert_eq!(out["path"], "notes/who.md");
    let path = page_path("notes/who.md");
    assert!(h.wiki.abs_path(h.ws, h.secret, &path).exists());
    let md = h.wiki.read_page(h.ws, h.secret, &path).unwrap();
    assert!(md.body.contains("Written by the writer."));
    // The version's actor is the session person, through the same path the
    // MCP uses (the middleware-injected ActorContext/UserId).
    assert_eq!(md.frontmatter["last_modified_by"]["username"], "writer");
    assert_eq!(
        latest(&h, h.secret, "notes/who.md")
            .await
            .unwrap()
            .to_string(),
        page_id
    );
}

#[tokio::test]
async fn create_only_twice_conflicts() {
    let h = harness().await;
    let body = write_body(&h, "secret", "notes/twice.md", "# Twice\n\nFirst.\n");
    assert_eq!(
        call(&h, Some(&h.writer), "POST", WRITE_URI, body.clone(), true)
            .await
            .0,
        StatusCode::OK
    );
    let first = latest(&h, h.secret, "notes/twice.md").await.unwrap();
    let (status, out, _) = call(&h, Some(&h.writer), "POST", WRITE_URI, body, true).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(out["error"], "conflict");
    assert_eq!(latest(&h, h.secret, "notes/twice.md").await.unwrap(), first);
    let versions = h
        .store
        .reader
        .page_versions(h.ws, h.secret, "notes/twice.md".to_string(), 10, 0)
        .await
        .unwrap();
    assert_eq!(versions.total, 1);
}

/// The assistant corrects a sentence by sending the page again: only the text
/// may change. The body carries no metadata, so what the page had stays.
#[tokio::test]
async fn a_replacement_keeps_the_metadata_of_the_page() {
    let h = harness().await;
    let path = "decisions/kept.md";
    let before = json!({
        "kind": "decision",
        "title": "Kept title",
        "tags": ["alpha", "beta"],
        "abstract": "What it says.",
        "tier": "procedural",
        "pinned": true,
    });
    h.wiki
        .write_page(WritePageRequest {
            workspace_id: h.ws,
            project_id: h.secret,
            path: page_path(path),
            frontmatter: before.clone(),
            body: "# Kept\n\nThe board is white.\n".into(),
            tier: Tier::Procedural,
            pinned: true,
            title: None,
            admission_ctx: None,
            author_id: None,
            actor: ActorContext::anonymous(),
            evidence: Vec::new(),
            trust_class: None,
        })
        .await
        .unwrap();
    let current = latest(&h, h.secret, path).await.unwrap();
    let (status, _, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        json!({"workspace": "default", "project": "secret", "path": path,
               "content": "# Kept\n\nThe board is green.\n",
               "expected_page_id": current.to_string()}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let page = h.wiki.read_page(h.ws, h.secret, &page_path(path)).unwrap();
    assert!(page.body.contains("green") && !page.body.contains("white"));
    for (key, value) in before.as_object().unwrap() {
        assert_eq!(&page.frontmatter[key], value, "{key}");
    }
    let meta = h.store.reader.page_meta("default", "secret", path);
    let meta = meta.await.unwrap().unwrap();
    assert_eq!((meta.tier.as_str(), meta.pinned), ("procedural", true));
    assert_eq!(meta.kind, "decision");
}

#[tokio::test]
async fn replace_needs_the_current_version() {
    let h = harness().await;
    let path = "notes/replace.md";
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        write_body(&h, "secret", path, "# Replace\n\nVersion one.\n"),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let v1 = out["page_id"].as_str().unwrap().to_string();
    // Replace with the current id lands a new version.
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        json!({"workspace": "default", "project": "secret", "path": path,
               "content": "# Replace\n\nVersion two.\n", "expected_page_id": v1}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let v2 = out["page_id"].as_str().unwrap().to_string();
    assert_ne!(v1, v2);
    assert!(
        h.wiki
            .read_page(h.ws, h.secret, &page_path(path))
            .unwrap()
            .body
            .contains("Version two.")
    );
    // The stale id is refused and lands no version.
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        json!({"workspace": "default", "project": "secret", "path": path,
               "content": "# Replace\n\nVersion three.\n", "expected_page_id": v1}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(out["error"], "conflict");
    assert!(
        h.wiki
            .read_page(h.ws, h.secret, &page_path(path))
            .unwrap()
            .body
            .contains("Version two.")
    );
    let versions = h
        .store
        .reader
        .page_versions(h.ws, h.secret, path.to_string(), 10, 0)
        .await
        .unwrap();
    assert_eq!(versions.total, 2);
}

#[tokio::test]
async fn write_requires_exactly_one_precondition() {
    let h = harness().await;
    let path = "notes/pre.md";
    let base = json!({"workspace": "default", "project": "secret", "path": path,
                      "content": "# Pre\n\nx\n"});
    let cases = [
        // Neither precondition.
        base.clone(),
        // Both preconditions.
        {
            let mut v = base.as_object().unwrap().clone();
            v.insert(
                "expected_page_id".into(),
                Value::String("01234567-0123-4123-8123-012345678901".into()),
            );
            v.insert("create_only".into(), Value::Bool(true));
            Value::Object(v)
        },
        // Blank and malformed expected_page_id.
        {
            let mut v = base.as_object().unwrap().clone();
            v.insert("expected_page_id".into(), Value::String("".into()));
            Value::Object(v)
        },
        {
            let mut v = base.as_object().unwrap().clone();
            v.insert(
                "expected_page_id".into(),
                Value::String("not-a-page-id".into()),
            );
            Value::Object(v)
        },
    ];
    for body in cases {
        let (status, _, _) = call(&h, Some(&h.writer), "POST", WRITE_URI, body, true).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    assert!(!h.wiki.abs_path(h.ws, h.secret, &page_path(path)).exists());
    assert!(latest(&h, h.secret, path).await.is_none());
}

#[tokio::test]
async fn oversized_content_is_refused_without_writing() {
    let h = harness().await;
    let content = "x".repeat(1024 * 1024 + 1);
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        write_body(&h, "secret", "notes/big.md", &content),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(out["error"], "content_too_large");
    assert!(
        !h.wiki
            .abs_path(h.ws, h.secret, &page_path("notes/big.md"))
            .exists()
    );
}

// ---------------------------------------------------------------------
// patch and delete
// ---------------------------------------------------------------------

const TWO_SECTIONS: &str =
    "# Two\n\nIntro text.\n\n## Alpha\n\nAlpha content.\n\n## Beta\n\nBeta content.\n";

fn section_sha(body: &str, anchor: &str) -> String {
    let (hashes, _) = ai_memory_mcp::page_patch::section_hashes(body);
    hashes
        .into_iter()
        .find(|hash| hash.anchor == anchor)
        .unwrap_or_else(|| panic!("section {anchor}"))
        .sha256
}

#[tokio::test]
async fn patch_replaces_one_section_and_refuses_stale_hashes() {
    let h = harness().await;
    let path = "notes/patch.md";
    assert_eq!(
        call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", path, TWO_SECTIONS),
            true,
        )
        .await
        .0,
        StatusCode::OK
    );
    let current = latest(&h, h.secret, path).await.unwrap();
    let replace = |anchor: &str, sha: &str, content: &str| {
        json!({"op": "replace_section", "anchor": anchor, "section_sha256": sha,
               "content": content})
    };
    // A stale section hash writes nothing.
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        PATCH_URI,
        json!({"workspace": "default", "project": "secret", "path": path,
               "expected_page_id": current.to_string(),
               "edits": [replace("Alpha", &"0".repeat(64), "Alpha v2.")]}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(out["error"], "invalid_patch");
    // The whole batch stands or falls: one good edit plus one bad one lands
    // nothing at all.
    let (status, _, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        PATCH_URI,
        json!({"workspace": "default", "project": "secret", "path": path,
        "expected_page_id": current.to_string(),
        "edits": [
            replace("Beta", &section_sha(TWO_SECTIONS, "Beta"), "Beta v2."),
            replace("Alpha", &"0".repeat(64), "Alpha v2."),
        ]}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(latest(&h, h.secret, path).await.unwrap(), current);
    // The good batch replaces only its section.
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        PATCH_URI,
        json!({"workspace": "default", "project": "secret", "path": path,
               "expected_page_id": current.to_string(),
               "edits": [replace("Beta", &section_sha(TWO_SECTIONS, "Beta"), "Beta v2.")]}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        out["page_id"].as_str().unwrap(),
        latest(&h, h.secret, path).await.unwrap().to_string()
    );
    let md = h.wiki.read_page(h.ws, h.secret, &page_path(path)).unwrap();
    assert!(md.body.contains("Beta v2."));
    assert!(md.body.contains("Alpha content."));
    assert!(md.body.contains("Intro text."));
    assert!(!md.body.contains("Beta content."));
}

#[tokio::test]
async fn delete_needs_the_current_version_and_keeps_history() {
    let h = harness().await;
    let path = "notes/doomed.md";
    assert_eq!(
        call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", path, "# Doomed\n\nVersion one.\n"),
            true,
        )
        .await
        .0,
        StatusCode::OK
    );
    let v1 = latest(&h, h.secret, path).await.unwrap();
    let (_, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        json!({"workspace": "default", "project": "secret", "path": path,
               "content": "# Doomed\n\nVersion two.\n", "expected_page_id": v1.to_string()}),
        true,
    )
    .await;
    let v2 = out["page_id"].as_str().unwrap().to_string();
    // A stale expected_page_id deletes nothing.
    let (status, _, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        DELETE_URI,
        json!({"workspace": "default", "project": "secret", "path": path,
               "expected_page_id": v1.to_string()}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(h.wiki.abs_path(h.ws, h.secret, &page_path(path)).exists());
    // The current id deletes it.
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        DELETE_URI,
        json!({"workspace": "default", "project": "secret", "path": path,
               "expected_page_id": v2}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(out, json!({"deleted": true}));
    assert!(!h.wiki.abs_path(h.ws, h.secret, &page_path(path)).exists());
    assert!(h.wiki.read_page(h.ws, h.secret, &page_path(path)).is_err());
    assert!(latest(&h, h.secret, path).await.is_none());
    // The page stays restorable from history exactly like an MCP/admin
    // delete leaves it: the wiki git history keeps every version it ever
    // committed, and `/admin/restore-page` reads that history.
    let checkpoints = h
        .wiki
        .page_checkpoints(h.ws, h.secret, &page_path(path), 20)
        .await
        .unwrap();
    assert!(
        !checkpoints.is_empty(),
        "the delete must leave git checkpoints behind"
    );
    let mut v1_survives = false;
    for checkpoint in &checkpoints {
        if let Ok(md) = h
            .wiki
            .page_at_checkpoint(h.ws, h.secret, &page_path(path), &checkpoint.oid)
            .await
            && md.body.contains("Version one.")
        {
            v1_survives = true;
            break;
        }
    }
    assert!(
        v1_survives,
        "the deleted version's content must stay restorable from git history"
    );
}

#[tokio::test]
async fn delete_requires_a_well_formed_expected_page_id() {
    let h = harness().await;
    let path = "notes/keep.md";
    assert_eq!(
        call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", path, "# Keep\n\nStays.\n"),
            true,
        )
        .await
        .0,
        StatusCode::OK
    );
    for expected in [
        Value::Null,
        Value::String("".into()),
        Value::String("junk".into()),
    ] {
        let mut body = json!({"workspace": "default", "project": "secret", "path": path});
        if !expected.is_null() {
            body["expected_page_id"] = expected;
        }
        let (status, _, _) = call(&h, Some(&h.writer), "POST", DELETE_URI, body, true).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }
    assert!(h.wiki.abs_path(h.ws, h.secret, &page_path(path)).exists());
}

// ---------------------------------------------------------------------
// admission
// ---------------------------------------------------------------------

/// A local `reject`-policy webhook with two faces: a page carrying the test
/// secret gets a refusal verdict that echoes the refused content back — the
/// strongest form of the leak this route must not forward — and a page
/// carrying the unavailability probe answers 500, the webhook-unavailable
/// shape that must NOT read as a refusal. Everything else passes (204).
async fn secret_guard() -> (std::net::SocketAddr, Arc<Mutex<Vec<String>>>) {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let log = calls.clone();
    let app = Router::new().route(
        "/guard",
        post(move |body: String| {
            let log = log.clone();
            async move {
                if body.contains(SECRET_MARKER) || body.contains(UNAVAILABLE_PROBE) {
                    log.lock().unwrap().push(body.clone());
                }
                if body.contains(SECRET_MARKER) {
                    (
                        StatusCode::UNPROCESSABLE_ENTITY,
                        format!("refused, secret seen in page: {body}"),
                    )
                } else if body.contains(UNAVAILABLE_PROBE) {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "webhook unavailable".to_string(),
                    )
                } else {
                    (StatusCode::NO_CONTENT, String::new())
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, calls)
}

#[tokio::test]
async fn admission_refusal_is_422_without_echoing_the_secret() {
    let (addr, calls) = secret_guard().await;
    let chain = AdmissionChain::new(vec![WebhookConfig {
        name: "guard".into(),
        url: format!("http://{addr}/guard"),
        timeout_ms: 2_000,
        failure_policy: FailurePolicy::Reject,
        events: vec![AdmissionOp::WritePage],
        blocking: true,
        projects: Vec::new(),
        headers: Vec::new(),
    }])
    .unwrap();
    let h = harness_with_chain(Some(chain), false).await;
    let body = json!({
        "workspace": "default",
        "project": "secret",
        "path": "notes/leak.md",
        "content": format!("# Leak\n\nCarries {SECRET_MARKER} inside.\n"),
        "create_only": true,
    });
    let (status, out, text) = call(&h, Some(&h.writer), "POST", WRITE_URI, body, true).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(out["error"], "rejected");
    assert!(
        !text.contains(SECRET_MARKER),
        "the refusal must not echo the rejected content: {text}"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        1,
        "the webhook must have seen the write"
    );
    assert!(
        !h.wiki
            .abs_path(h.ws, h.secret, &page_path("notes/leak.md"))
            .exists()
    );
    assert!(latest(&h, h.secret, "notes/leak.md").await.is_none());
}

#[tokio::test]
async fn admission_unavailable_webhook_is_a_generic_500() {
    let (addr, calls) = secret_guard().await;
    let chain = AdmissionChain::new(vec![WebhookConfig {
        name: "guard".into(),
        url: format!("http://{addr}/guard"),
        timeout_ms: 2_000,
        failure_policy: FailurePolicy::Reject,
        events: vec![AdmissionOp::WritePage],
        blocking: true,
        projects: Vec::new(),
        headers: Vec::new(),
    }])
    .unwrap();
    let h = harness_with_chain(Some(chain), false).await;
    // No secret in the content: the probe makes the webhook answer 500,
    // which is unavailability, not a refusal verdict.
    let body = json!({
        "workspace": "default",
        "project": "secret",
        "path": "notes/unavailable.md",
        "content": format!("# Down\n\nCarries {UNAVAILABLE_PROBE} and no secret.\n"),
        "create_only": true,
    });
    let (status, out, text) = call(&h, Some(&h.writer), "POST", WRITE_URI, body, true).await;
    assert_eq!(
        status,
        StatusCode::INTERNAL_SERVER_ERROR,
        "an unavailable webhook is a server-side problem, not a refusal: {text}"
    );
    assert_eq!(out["error"], "internal_error");
    assert!(
        !text.contains(UNAVAILABLE_PROBE) && !text.contains("webhook unavailable"),
        "the 500 carries neither the content nor the webhook's text: {text}"
    );
    assert_eq!(
        calls.lock().unwrap().len(),
        1,
        "the webhook must have been tried"
    );
    assert!(
        !h.wiki
            .abs_path(h.ws, h.secret, &page_path("notes/unavailable.md"))
            .exists()
    );
    assert!(latest(&h, h.secret, "notes/unavailable.md").await.is_none());
}

#[tokio::test]
async fn admission_refusal_on_patch_is_422_without_writing() {
    let (addr, _calls) = secret_guard().await;
    let chain = AdmissionChain::new(vec![WebhookConfig {
        name: "guard".into(),
        url: format!("http://{addr}/guard"),
        timeout_ms: 2_000,
        failure_policy: FailurePolicy::Reject,
        events: vec![AdmissionOp::WritePage],
        blocking: true,
        projects: Vec::new(),
        headers: Vec::new(),
    }])
    .unwrap();
    let h = harness_with_chain(Some(chain), false).await;
    let path = "notes/patchad.md";
    let clean = "# P\n\n## A\n\nClean.\n";
    assert_eq!(
        call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", path, clean),
            true,
        )
        .await
        .0,
        StatusCode::OK
    );
    let current = latest(&h, h.secret, path).await.unwrap();
    let (status, out, text) = call(
        &h,
        Some(&h.writer),
        "POST",
        PATCH_URI,
        json!({
            "workspace": "default", "project": "secret", "path": path,
            "expected_page_id": current.to_string(),
            "edits": [{
                "op": "replace_section", "anchor": "A",
                "section_sha256": section_sha(clean, "A"),
                "content": format!("Leak {SECRET_MARKER}"),
            }],
        }),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(out["error"], "rejected");
    assert!(
        !text.contains(SECRET_MARKER),
        "the refusal must not echo: {text}"
    );
    let md = h.wiki.read_page(h.ws, h.secret, &page_path(path)).unwrap();
    assert!(md.body.contains("Clean."));
    assert!(!md.body.contains(SECRET_MARKER));
    assert_eq!(latest(&h, h.secret, path).await.unwrap(), current);
}

// ---------------------------------------------------------------------
// per-user slots ([slots] per_user), the MCP's placement on this surface
// ---------------------------------------------------------------------

async fn slot_harness() -> Harness {
    harness_with_chain(None, true).await
}

#[tokio::test]
async fn foreign_slot_namespace_is_refused_on_all_three_methods() {
    let h = slot_harness().await;
    let foreign = "_slots/u-reader/current-focus.md";
    let attempts: [(&str, Value); 3] = [
        (
            WRITE_URI,
            json!({"workspace": "default", "project": "secret", "path": foreign,
                   "content": "# Injected\n\nInto somebody's brief.\n",
                   "create_only": true}),
        ),
        (
            PATCH_URI,
            json!({"workspace": "default", "project": "secret", "path": foreign,
                   "expected_page_id": "01234567-0123-4123-8123-012345678901",
                   "edits": [{"op": "append", "target": "end_of_page", "content": "x"}]}),
        ),
        (
            DELETE_URI,
            json!({"workspace": "default", "project": "secret", "path": foreign,
                   "expected_page_id": "01234567-0123-4123-8123-012345678901"}),
        ),
    ];
    for (uri, body) in attempts {
        let (status, out, _) = call(&h, Some(&h.writer), "POST", uri, body, true).await;
        assert_eq!(status, StatusCode::FORBIDDEN, "for {uri}");
        assert_eq!(out["error"], "no_write_access", "for {uri}");
    }
    // Nothing written anywhere: not the foreign namespace, not the writer's
    // own slot either — the refusal precedes every write.
    assert!(
        !h.wiki
            .abs_path(h.ws, h.secret, &page_path(foreign))
            .exists()
    );
    assert!(
        !h.wiki
            .abs_path(
                h.ws,
                h.secret,
                &page_path("_slots/u-writer/current-focus.md")
            )
            .exists()
    );
    assert!(latest(&h, h.secret, foreign).await.is_none());
}

#[tokio::test]
async fn generic_slot_name_lands_in_the_writers_own_namespace() {
    let h = slot_harness().await;
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        json!({"workspace": "default", "project": "secret",
               "path": "_slots/current-focus.md",
               "content": "# Focus\n\nMine alone.\n", "create_only": true}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let placed = "_slots/u-writer/current-focus.md";
    assert_eq!(
        out["path"], placed,
        "the response names the path actually written"
    );
    assert!(h.wiki.abs_path(h.ws, h.secret, &page_path(placed)).exists());
    assert!(
        !h.wiki
            .abs_path(h.ws, h.secret, &page_path("_slots/current-focus.md"))
            .exists(),
        "the shared slot must stay untouched"
    );
    assert_eq!(
        latest(&h, h.secret, placed).await.unwrap().to_string(),
        out["page_id"].as_str().unwrap()
    );
}

#[tokio::test]
async fn admin_writes_another_operators_slot_as_given() {
    let h = slot_harness().await;
    let foreign = "_slots/u-reader/current-focus.md";
    let (status, out, _) = call(
        &h,
        Some(&h.root),
        "POST",
        WRITE_URI,
        json!({"workspace": "default", "project": "secret", "path": foreign,
               "content": "# Curated\n\nAdmin may curate any namespace.\n",
               "create_only": true}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(out["path"], foreign, "an admin writes the path as given");
    assert!(
        h.wiki
            .abs_path(h.ws, h.secret, &page_path(foreign))
            .exists()
    );
}

// ---------------------------------------------------------------------
// admission on delete (the notify path), slot coverage for patch/delete,
// and the admin-lookup failure rule
// ---------------------------------------------------------------------

/// A `reject`-policy webhook for the delete tests: it refuses any DELETE op
/// whose page path carries `DELETE-REFUSE` (echoing the payload — the leak
/// shape the route must not forward) and answers 500 for `DELETE-UNAVAILABLE`.
/// Writes pass, so the pages can be created through the same chain.
async fn delete_guard() -> std::net::SocketAddr {
    let app = Router::new().route(
        "/guard",
        post(|body: String| async move {
            if body.contains("DELETE-REFUSE") && body.contains("delete") {
                (
                    StatusCode::FORBIDDEN,
                    format!("refused with webhook text: {body}"),
                )
            } else if body.contains("DELETE-UNAVAILABLE") && body.contains("delete") {
                (StatusCode::INTERNAL_SERVER_ERROR, "unavailable".to_string())
            } else {
                (StatusCode::NO_CONTENT, String::new())
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

fn chain_with_delete(addr: std::net::SocketAddr) -> AdmissionChain {
    AdmissionChain::new(vec![WebhookConfig {
        name: "delete-guard".into(),
        url: format!("http://{addr}/guard"),
        timeout_ms: 2_000,
        failure_policy: FailurePolicy::Reject,
        events: vec![AdmissionOp::WritePage, AdmissionOp::Delete],
        blocking: true,
        projects: Vec::new(),
        headers: Vec::new(),
    }])
    .unwrap()
}

#[tokio::test]
async fn delete_admission_refusal_is_422_and_unavailable_is_500() {
    for (marker, expected) in [
        ("DELETE-REFUSE", StatusCode::UNPROCESSABLE_ENTITY),
        ("DELETE-UNAVAILABLE", StatusCode::INTERNAL_SERVER_ERROR),
    ] {
        let addr = delete_guard().await;
        let h = harness_with_chain(Some(chain_with_delete(addr)), false).await;
        let path = format!("notes/{marker}.md");
        let created = call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", &path, "# Created\n"),
            true,
        )
        .await;
        assert_eq!(created.0, StatusCode::OK, "create: {created:?}");
        let current = latest(&h, h.secret, &path).await.unwrap();
        let (status, _, text) = call(
            &h,
            Some(&h.writer),
            "POST",
            DELETE_URI,
            json!({
                "workspace": "default", "project": "secret", "path": path,
                "expected_page_id": current.to_string()
            }),
            true,
        )
        .await;
        assert_eq!(status, expected, "marker {marker}: {text}");
        assert!(
            !text.contains(marker) && !text.contains("webhook text"),
            "the response carries neither the marker nor the webhook's text: {text}"
        );
        // The page survives either way: a refusal writes nothing, and an
        // unavailable webhook never decided.
        assert!(h.wiki.abs_path(h.ws, h.secret, &page_path(&path)).exists());
        assert_eq!(latest(&h, h.secret, &path).await, Some(current));
    }
}

#[tokio::test]
async fn patch_admission_unavailable_is_a_generic_500() {
    let (addr, _calls) = secret_guard().await;
    let h = harness_with_chain(
        Some(
            AdmissionChain::new(vec![WebhookConfig {
                name: "guard".into(),
                url: format!("http://{addr}/guard"),
                timeout_ms: 2_000,
                failure_policy: FailurePolicy::Reject,
                events: vec![AdmissionOp::WritePage],
                blocking: true,
                projects: Vec::new(),
                headers: Vec::new(),
            }])
            .unwrap(),
        ),
        false,
    )
    .await;
    let path = "notes/patchdown.md";
    let clean = "# P\n\n## A\n\nClean.\n";
    assert_eq!(
        call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", path, clean),
            true,
        )
        .await
        .0,
        StatusCode::OK
    );
    let current = latest(&h, h.secret, path).await.unwrap();
    let (status, out, text) = call(
        &h,
        Some(&h.writer),
        "POST",
        PATCH_URI,
        json!({
            "workspace": "default", "project": "secret", "path": path,
            "expected_page_id": current.to_string(),
            "edits": [{
                "op": "replace_section", "anchor": "A",
                "section_sha256": section_sha(clean, "A"),
                "content": format!("Down {UNAVAILABLE_PROBE}"),
            }],
        }),
        true,
    )
    .await;
    assert_eq!(
        status,
        StatusCode::INTERNAL_SERVER_ERROR,
        "an unavailable webhook is not a refusal: {text}"
    );
    assert_eq!(out["error"], "internal_error");
    assert!(!text.contains(UNAVAILABLE_PROBE));
    let md = h.wiki.read_page(h.ws, h.secret, &page_path(path)).unwrap();
    assert!(md.body.contains("Clean."));
    assert_eq!(latest(&h, h.secret, path).await.unwrap(), current);
}

#[tokio::test]
async fn generic_slot_patch_and_delete_stay_in_the_writers_namespace() {
    let h = slot_harness().await;
    let generic = "_slots/current-focus.md";
    let placed = "_slots/u-writer/current-focus.md";
    // Root curates the shared slot first: the writer's generic calls must
    // never touch it.
    assert_eq!(
        call(
            &h,
            Some(&h.root),
            "POST",
            WRITE_URI,
            json!({"workspace": "default", "project": "secret", "path": generic,
                   "content": "# Shared\n\nRoot's.\n", "create_only": true}),
            true,
        )
        .await
        .0,
        StatusCode::OK
    );
    // The writer's generic write lands in the personal slot.
    assert_eq!(
        call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", generic, "# Focus\n\n## A\n\nMine.\n"),
            true,
        )
        .await
        .0,
        StatusCode::OK
    );
    // A generic patch edits the personal page, not the shared one.
    let current = latest(&h, h.secret, placed).await.unwrap();
    let (status, _, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        PATCH_URI,
        json!({
            "workspace": "default", "project": "secret", "path": generic,
            "expected_page_id": current.to_string(),
            "edits": [{"op": "append", "target": "end_of_page", "content": "Patched"}]
        }),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let patched = h
        .wiki
        .read_page(h.ws, h.secret, &page_path(placed))
        .unwrap();
    assert!(patched.body.contains("Patched"));
    let shared = h
        .wiki
        .read_page(h.ws, h.secret, &page_path(generic))
        .unwrap();
    assert!(shared.body.contains("Root's."));
    // A generic delete removes the personal page, not the shared one.
    let current = latest(&h, h.secret, placed).await.unwrap();
    let (status, out, _) = call(
        &h,
        Some(&h.writer),
        "POST",
        DELETE_URI,
        json!({"workspace": "default", "project": "secret", "path": generic,
               "expected_page_id": current.to_string()}),
        true,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(out, json!({"deleted": true}));
    assert!(!h.wiki.abs_path(h.ws, h.secret, &page_path(placed)).exists());
    assert!(latest(&h, h.secret, placed).await.is_none());
    let shared = h
        .wiki
        .read_page(h.ws, h.secret, &page_path(generic))
        .unwrap();
    assert!(
        shared.body.contains("Root's."),
        "the shared slot must survive"
    );
}

#[tokio::test]
async fn slot_admin_store_failure_reads_as_not_admin() {
    let h = slot_harness().await;
    // A closed reader pool: the admin resolution's store lookup fails. The
    // pre-extraction rule (`require_admin_capability(...).await.is_ok()`)
    // read that as "not admin", and the shared decision must keep doing so
    // for the MCP and the web routes alike.
    h.store.reader.close();
    let root_actor = ActorContext {
        user: Some("root".into()),
        ..ActorContext::default()
    };
    let foreign = page_path("_slots/u-reader/current-focus.md");
    assert!(
        matches!(
            place_slot_decision(
                &h.store.reader,
                true,
                false,
                &root_actor,
                Some(AuthLevel::Root),
                &foreign,
            )
            .await,
            SlotDecision::Foreign
        ),
        "a failed admin lookup must not grant the admin override"
    );
    let generic = page_path("_slots/current-focus.md");
    match place_slot_decision(
        &h.store.reader,
        true,
        false,
        &root_actor,
        Some(AuthLevel::Root),
        &generic,
    )
    .await
    {
        SlotDecision::Personal(personal) => assert_eq!(personal, "_slots/u-root/current-focus.md"),
        other => panic!("a failed admin lookup must follow the non-admin rule, got {other:?}"),
    }
}

#[tokio::test]
async fn admission_network_and_timeout_failures_are_generic_500() {
    // A closed loopback port: the request never lands (network failure).
    let closed = {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        addr
    };
    // A server that outlives the hook's 200 ms budget (timeout).
    let slow_app = Router::new().route(
        "/guard",
        post(|| async {
            tokio::time::sleep(std::time::Duration::from_secs(5)).await;
            StatusCode::NO_CONTENT
        }),
    );
    let slow_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let slow_addr = slow_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(slow_listener, slow_app).await.unwrap();
    });
    for (name, url) in [
        ("closed-port", format!("http://{closed}/guard")),
        ("slow-hook", format!("http://{slow_addr}/guard")),
    ] {
        let chain = AdmissionChain::new(vec![WebhookConfig {
            name: name.into(),
            url,
            timeout_ms: 200,
            failure_policy: FailurePolicy::Reject,
            events: vec![AdmissionOp::WritePage],
            blocking: true,
            projects: Vec::new(),
            headers: Vec::new(),
        }])
        .unwrap();
        let h = harness_with_chain(Some(chain), false).await;
        let (status, out, text) = call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", "notes/netfail.md", "# Net\n\nx\n"),
            true,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::INTERNAL_SERVER_ERROR,
            "{name}: an unreachable or timed-out webhook is unavailability, not a refusal: {text}"
        );
        assert_eq!(out["error"], "internal_error");
        assert!(
            !h.wiki
                .abs_path(h.ws, h.secret, &page_path("notes/netfail.md"))
                .exists()
        );
    }
}

#[tokio::test]
async fn delete_admission_transport_and_status_failures_are_generic_500() {
    // A closed loopback port: the request never lands (network failure).
    let closed = {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        addr
    };
    // A server outliving the hook's timeout budget, plus the two statuses
    // the chain must treat as unavailability rather than a refusal.
    let app = Router::new()
        .route(
            "/slow",
            post(|| async {
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                StatusCode::NO_CONTENT
            }),
        )
        .route(
            "/408",
            post(|| async move { (StatusCode::REQUEST_TIMEOUT, "slow down".to_string()) }),
        )
        .route(
            "/429",
            post(|| async move { (StatusCode::TOO_MANY_REQUESTS, "slow down".to_string()) }),
        );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    for (name, url, timeout_ms) in [
        ("closed-port", format!("http://{closed}/guard"), 2_000),
        ("timeout", format!("http://{addr}/slow"), 200),
        ("408", format!("http://{addr}/408"), 2_000),
        ("429", format!("http://{addr}/429"), 2_000),
    ] {
        // Subscribed to Delete only: the page is created untouched, and the
        // delete is where the transport/status failure lands.
        let chain = AdmissionChain::new(vec![WebhookConfig {
            name: name.into(),
            url,
            timeout_ms,
            failure_policy: FailurePolicy::Reject,
            events: vec![AdmissionOp::Delete],
            blocking: true,
            projects: Vec::new(),
            headers: Vec::new(),
        }])
        .unwrap();
        let h = harness_with_chain(Some(chain), false).await;
        let path = "notes/transport.md";
        let created = call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", path, "# Keep\n\nStays.\n"),
            true,
        )
        .await;
        assert_eq!(created.0, StatusCode::OK, "{name}: create {created:?}");
        let current = latest(&h, h.secret, path).await.unwrap();
        let (status, out, text) = call(
            &h,
            Some(&h.writer),
            "POST",
            DELETE_URI,
            json!({
                "workspace": "default", "project": "secret", "path": path,
                "expected_page_id": current.to_string()
            }),
            true,
        )
        .await;
        assert_eq!(
            status,
            StatusCode::INTERNAL_SERVER_ERROR,
            "{name}: an unreachable, timed-out or 408/429 webhook is unavailability, not a refusal: {text}"
        );
        assert_eq!(out["error"], "internal_error", "{name}: {text}");
        assert!(
            !text.contains("slow down"),
            "{name}: the response carries no webhook text: {text}"
        );
        // The page and its version survive: nothing was decided.
        assert!(
            h.wiki.abs_path(h.ws, h.secret, &page_path(path)).exists(),
            "{name}"
        );
        assert_eq!(latest(&h, h.secret, path).await, Some(current), "{name}");
    }
}

/// A webhook that pauses after the admission precheck until the test revokes
/// the caller's grant. The two barriers make the race deterministic without a
/// sleep.
async fn race_guard() -> (
    std::net::SocketAddr,
    Arc<tokio::sync::Barrier>,
    Arc<tokio::sync::Barrier>,
) {
    let entered = Arc::new(tokio::sync::Barrier::new(2));
    let release = Arc::new(tokio::sync::Barrier::new(2));
    let app = Router::new().route(
        "/guard",
        post({
            let entered = entered.clone();
            let release = release.clone();
            move |headers: axum::http::HeaderMap, body: String| {
                let entered = entered.clone();
                let release = release.clone();
                let pause = body.contains("PAUSE")
                    || headers
                        .get("x-memory-op")
                        .and_then(|value| value.to_str().ok())
                        == Some("delete");
                async move {
                    if pause {
                        entered.wait().await;
                        release.wait().await;
                    }
                    StatusCode::NO_CONTENT
                }
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (addr, entered, release)
}

#[tokio::test]
async fn management_write_rechecks_revoked_grant_and_restores_disk() {
    let (addr, entered, release) = race_guard().await;
    let chain = AdmissionChain::new(vec![WebhookConfig {
        name: "race".into(),
        url: format!("http://{addr}/guard"),
        timeout_ms: 2_000,
        failure_policy: FailurePolicy::Reject,
        events: vec![AdmissionOp::WritePage],
        blocking: true,
        projects: Vec::new(),
        headers: Vec::new(),
    }])
    .unwrap();
    let h = harness_with_chain(Some(chain), false).await;
    let path = "notes/race.md";
    let race = async {
        entered.wait().await;
        assert!(
            h.store
                .writer
                .revoke_memory(h.writer.user, h.secret, None)
                .await
                .unwrap()
        );
        // Downgrade to read instead of leaving no grant: a final check that
        // accidentally asks for Read would admit this write.
        h.store
            .writer
            .grant_memory(h.writer.user, h.secret, GrantLevel::Read, None)
            .await
            .unwrap();
        release.wait().await;
    };
    let (result, _) = tokio::join!(
        call(
            &h,
            Some(&h.writer),
            "POST",
            WRITE_URI,
            write_body(&h, "secret", path, "# PAUSE\n"),
            true,
        ),
        race
    );
    assert_eq!(result.0, StatusCode::FORBIDDEN, "{result:?}");
    assert_eq!(result.1["error"], "no_write_access");
    assert_eq!(
        result.1["message"],
        "you may read this project but not write to it"
    );
    let control = call(
        &h,
        Some(&h.reader),
        "POST",
        WRITE_URI,
        write_body(&h, "secret", path, "# PAUSE\n"),
        true,
    )
    .await;
    assert_eq!(control.0, result.0);
    assert_eq!(control.1, result.1);
    let workspace_manifest = h
        ._tmp
        .path()
        .join("wiki")
        .join(h.ws.to_string())
        .join("_meta.md");
    let project_manifest = h.wiki.project_root(h.ws, h.secret).join("_meta.md");
    // The gate refuses before any write, so the manifests may never have
    // been created; when they exist (created by an earlier write), their
    // contents must stay coherent with the scope.
    assert_eq!(
        workspace_manifest.exists(),
        project_manifest.exists(),
        "refused write left incoherent manifests"
    );
    if workspace_manifest.exists() {
        let workspace = std::fs::read_to_string(&workspace_manifest).unwrap();
        let project = std::fs::read_to_string(&project_manifest).unwrap();
        assert!(workspace.contains("workspace: default"), "{workspace}");
        assert!(project.contains("project: secret"), "{project}");
    }
    h.wiki.reindex_all().await.unwrap();
    assert!(!h.wiki.abs_path(h.ws, h.secret, &page_path(path)).exists());
    assert!(latest(&h, h.secret, path).await.is_none());
}

#[tokio::test]
async fn management_patch_rechecks_revoked_grant_and_restores_page() {
    let (addr, entered, release) = race_guard().await;
    let chain = AdmissionChain::new(vec![WebhookConfig {
        name: "race".into(),
        url: format!("http://{addr}/guard"),
        timeout_ms: 2_000,
        failure_policy: FailurePolicy::Reject,
        events: vec![AdmissionOp::WritePage, AdmissionOp::Delete],
        blocking: true,
        projects: Vec::new(),
        headers: Vec::new(),
    }])
    .unwrap();
    let h = harness_with_chain(Some(chain), false).await;
    let path = "notes/race-patch.md";
    let created = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        write_body(&h, "secret", path, "# Seed\n\nOriginal.\n"),
        true,
    )
    .await;
    assert_eq!(created.0, StatusCode::OK, "{created:?}");
    let current = latest(&h, h.secret, path).await.unwrap();
    let before = h.wiki.read_page(h.ws, h.secret, &page_path(path)).unwrap();
    let race = async {
        entered.wait().await;
        assert!(
            h.store
                .writer
                .revoke_memory(h.writer.user, h.secret, None)
                .await
                .unwrap()
        );
        release.wait().await;
    };
    let (result, _) = tokio::join!(
        call(
            &h,
            Some(&h.writer),
            "POST",
            PATCH_URI,
            json!({
                "workspace": "default", "project": "secret", "path": path,
                "expected_page_id": current.to_string(),
                "edits": [{"op": "append", "target": "end_of_page", "content": "PAUSE"}]
            }),
            true,
        ),
        race
    );
    assert_eq!(result.0, StatusCode::FORBIDDEN, "{result:?}");
    assert_eq!(result.1["error"], "no_write_access");
    assert_eq!(
        result.1["message"],
        "you may read this project but not write to it"
    );
    let control = call(
        &h,
        Some(&h.reader),
        "POST",
        PATCH_URI,
        json!({
            "workspace": "default", "project": "secret", "path": path,
            "expected_page_id": current.to_string(),
            "edits": [{"op": "append", "target": "end_of_page", "content": "PAUSE"}]
        }),
        true,
    )
    .await;
    assert_eq!(control.0, result.0);
    assert_eq!(control.1, result.1);
    let after = h.wiki.read_page(h.ws, h.secret, &page_path(path)).unwrap();
    assert_eq!(after.body, before.body);
    assert_eq!(after.frontmatter, before.frontmatter);
    assert_eq!(latest(&h, h.secret, path).await, Some(current));
}

#[tokio::test]
async fn management_delete_rechecks_revoked_grant_and_restores_file() {
    let (addr, entered, release) = race_guard().await;
    let chain = AdmissionChain::new(vec![WebhookConfig {
        name: "race".into(),
        url: format!("http://{addr}/guard"),
        timeout_ms: 2_000,
        failure_policy: FailurePolicy::Reject,
        events: vec![AdmissionOp::WritePage, AdmissionOp::Delete],
        blocking: true,
        projects: Vec::new(),
        headers: Vec::new(),
    }])
    .unwrap();
    let h = harness_with_chain(Some(chain), false).await;
    let path = "notes/race-delete.md";
    let created = call(
        &h,
        Some(&h.writer),
        "POST",
        WRITE_URI,
        write_body(&h, "secret", path, "# Seed\n\nOriginal.\n"),
        true,
    )
    .await;
    assert_eq!(created.0, StatusCode::OK, "{created:?}");
    let current = latest(&h, h.secret, path).await.unwrap();
    let before = std::fs::read(h.wiki.abs_path(h.ws, h.secret, &page_path(path))).unwrap();
    let race = async {
        entered.wait().await;
        assert!(
            h.store
                .writer
                .revoke_memory(h.writer.user, h.secret, None)
                .await
                .unwrap()
        );
        release.wait().await;
    };
    let (result, _) = tokio::join!(
        call(
            &h,
            Some(&h.writer),
            "POST",
            DELETE_URI,
            json!({
                "workspace": "default", "project": "secret", "path": path,
                "expected_page_id": current.to_string()
            }),
            true,
        ),
        race
    );
    assert_eq!(result.0, StatusCode::FORBIDDEN, "{result:?}");
    assert_eq!(result.1["error"], "no_write_access");
    assert_eq!(
        result.1["message"],
        "you may read this project but not write to it"
    );
    let control = call(
        &h,
        Some(&h.reader),
        "POST",
        DELETE_URI,
        json!({
            "workspace": "default", "project": "secret", "path": path,
            "expected_page_id": current.to_string()
        }),
        true,
    )
    .await;
    assert_eq!(control.0, result.0);
    assert_eq!(control.1, result.1);
    assert_eq!(
        std::fs::read(h.wiki.abs_path(h.ws, h.secret, &page_path(path))).unwrap(),
        before
    );
    assert_eq!(latest(&h, h.secret, path).await, Some(current));
}
