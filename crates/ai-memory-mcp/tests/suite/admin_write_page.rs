//! Integration tests for `POST /admin/write-page`.
//!
//! Exercises the route through the axum router: post a synthetic page,
//! verify it appears in `/admin/search` results. Also tests that an
//! unknown tier returns 422.

use ai_memory_core::repository_identity::{IdentitySource, IdentityStyle, RepositoryIdentity};
use ai_memory_mcp::{AdminState, admin_router};
use ai_memory_store::{DecayParams, Store};
use ai_memory_wiki::Wiki;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::json;
use tempfile::TempDir;
use tower::ServiceExt;

async fn make_state(tmp: &TempDir) -> AdminState {
    let store = Store::open(tmp.path()).unwrap();
    let wiki = Wiki::new(tmp.path(), store.writer.clone())
        .unwrap()
        .with_store_reader(store.reader.clone());
    let db_path = store.db_path().to_path_buf();
    AdminState {
        compact_jobs: Default::default(),
        ingest_metrics: std::sync::Arc::new(ai_memory_core::IngestMetrics::default()),
        mcp_metrics: std::sync::Arc::new(ai_memory_mcp::McpMetrics::default()),
        writer: store.writer.clone(),
        reader: store.reader.clone(),
        wiki,
        llm_providers: ai_memory_llm::LlmProviders {
            default: None,
            overrides: Default::default(),
        },
        auto_improve_require_approval: false,
        auto_improve_require_approval_prefixes: Vec::new(),
        auto_improve_review_config: Default::default(),
        embedder: None,
        provider_health: ai_memory_llm::ProviderHealth::default(),
        decay_params: DecayParams::default(),
        contradiction_band_min: ai_memory_consolidate::DEFAULT_CONTRADICTION_SIM_LOW,
        contradiction_band_max: ai_memory_consolidate::DEFAULT_CONTRADICTION_SIM_HIGH,
        data_dir: tmp.path().to_path_buf(),
        db_path,
        bind: "127.0.0.1:0".to_string(),
        home_dir: None,
        bootstrap_gate: ai_memory_mcp::BootstrapGate::default(),
        token_pepper: None,
        active_project: ai_memory_core::ActiveProject::new(),
        scope_invalidator: None,
        trusted_proxy_identity: false,
    }
}

async fn post_json(
    state: AdminState,
    uri: &str,
    body: serde_json::Value,
) -> axum::response::Response {
    let router = admin_router(state);
    let req = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    router.oneshot(req).await.unwrap()
}

async fn body_json(resp: axum::response::Response) -> serde_json::Value {
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null)
}

async fn seed_identity_project(
    state: &AdminState,
) -> (ai_memory_core::WorkspaceId, ai_memory_core::ProjectId) {
    let workspace = state
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let (project, _) = state
        .writer
        .resolve_project_by_identity(
            workspace,
            RepositoryIdentity {
                identity: "github.com/acme/api".into(),
                source: IdentitySource::GitRemote,
            },
            IdentityStyle::HostPath,
            "api",
            None,
            None,
            None,
        )
        .await
        .unwrap();
    (workspace, project)
}

#[tokio::test]
async fn write_page_returns_page_id_and_path() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;

    let resp = post_json(
        state,
        "/admin/write-page",
        json!({
            "workspace": "default",
            "project": "scratch",
            "path": "notes/test-write.md",
            "body": "This is a test page written via the admin route.",
            "tier": "semantic",
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK, "write-page must succeed");

    let body = body_json(resp).await;
    assert!(
        body["page_id"].is_string(),
        "response must have page_id: {body}"
    );
    assert_eq!(
        body["path"].as_str().unwrap(),
        "notes/test-write.md",
        "response path must match request: {body}"
    );
}

#[tokio::test]
async fn write_page_surfaces_manifest_failure_after_promotion() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let (workspace, project) = seed_identity_project(&state).await;
    state.wiki.backfill_scope_manifests().await.unwrap();
    let manifest = tmp
        .path()
        .join("wiki")
        .join(workspace.to_string())
        .join(project.to_string())
        .join("_meta.md");
    std::fs::remove_file(&manifest).unwrap();
    std::fs::create_dir(&manifest).unwrap();

    let resp = post_json(
        state,
        "/admin/write-page",
        json!({
            "workspace": "default",
            "project": "acme-api",
            "path": "notes/promoted.md",
            "body": "survives the manifest failure",
            "tier": "semantic",
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_json(resp).await;
    assert!(
        body["manifest_warning"]
            .as_str()
            .is_some_and(|warning| warning.contains("committed")),
        "{body}"
    );
}

#[tokio::test]
async fn write_page_appears_in_search() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;

    // Write a page with a distinctive term.
    let write_resp = post_json(
        state.clone(),
        "/admin/write-page",
        json!({
            "workspace": "default",
            "project": "scratch",
            "path": "notes/unique-term.md",
            "body": "The xyloquartz pattern enables distributed widget fusion.",
            "tier": "semantic",
        }),
    )
    .await;
    assert_eq!(write_resp.status(), StatusCode::OK);

    // Now search for the distinctive term.
    let router = admin_router(state);
    let search_req = Request::builder()
        .method("GET")
        .uri("/admin/search?q=xyloquartz&limit=10")
        .body(Body::empty())
        .unwrap();
    let search_resp = router.oneshot(search_req).await.unwrap();
    assert_eq!(search_resp.status(), StatusCode::OK);

    let hits: Vec<serde_json::Value> = serde_json::from_slice(
        &axum::body::to_bytes(search_resp.into_body(), usize::MAX)
            .await
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        hits.len(),
        1,
        "written page must appear in search results: {hits:?}"
    );
    assert_eq!(hits[0]["path"].as_str().unwrap(), "notes/unique-term.md");
}

#[tokio::test]
async fn write_page_invalid_tier_returns_422() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;

    let resp = post_json(
        state,
        "/admin/write-page",
        json!({
            "workspace": "default",
            "project": "scratch",
            "path": "notes/bad-tier.md",
            "body": "Some content.",
            "tier": "legendary",
        }),
    )
    .await;
    assert_eq!(
        resp.status(),
        StatusCode::UNPROCESSABLE_ENTITY,
        "unknown tier must return 422"
    );

    let body = body_json(resp).await;
    assert!(
        body["error"].as_str().unwrap_or("").contains("legendary"),
        "error must mention the unknown tier name: {body}"
    );
}

#[tokio::test]
async fn write_page_two_projects_same_path_no_collision() {
    // Two projects can hold pages with the same `pages.path` without
    // colliding on disk — the per-project UUID-keyed layout (CLAUDE.md
    // §15) guarantees structural isolation. The wiki crate already
    // exercises this at the `Wiki::write_page` level; this test makes
    // sure the invariant survives through the full
    // `POST /admin/write-page` handler path.
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;

    // Body 1: alpha project.
    let resp = post_json(
        state.clone(),
        "/admin/write-page",
        json!({
            "workspace": "default",
            "project": "alpha",
            "path": "decisions/0001.md",
            "body": "Page from project alpha — fingerprint AAAA-alpha.",
            "tier": "semantic",
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let alpha_id = body_json(resp).await["page_id"]
        .as_str()
        .expect("alpha page_id")
        .to_string();

    // Body 2: beta project, SAME page path.
    let resp = post_json(
        state.clone(),
        "/admin/write-page",
        json!({
            "workspace": "default",
            "project": "beta",
            "path": "decisions/0001.md",
            "body": "Page from project beta — fingerprint BBBB-beta.",
            "tier": "semantic",
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let beta_id = body_json(resp).await["page_id"]
        .as_str()
        .expect("beta page_id")
        .to_string();

    // Distinct page rows.
    assert_ne!(
        alpha_id, beta_id,
        "the two writes must produce distinct page_ids"
    );

    // FTS5 search: both fingerprints findable, exactly one hit each.
    let resp = post_json(state.clone(), "/admin/search?q=AAAA-alpha", json!(null)).await;
    // /admin/search is a GET, not POST — re-route via the router.
    drop(resp);
    let router = admin_router(state.clone());
    let resp = router
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/admin/search?q=fingerprint")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let hits: serde_json::Value = body_json(resp).await;
    let hits_arr = hits.as_array().expect("array");
    assert_eq!(
        hits_arr.len(),
        2,
        "both projects' pages must be searchable: {hits}"
    );
    // Same wiki path appears on both hits.
    assert!(
        hits_arr
            .iter()
            .all(|h| h["path"].as_str() == Some("decisions/0001.md")),
        "both hits should share the same relative path: {hits}"
    );

    // Files on disk: both exist at their per-project namespaced paths.
    // The two project_id UUIDs differ, so two distinct files live on
    // disk even though pages.path is identical. Recursive walk via
    // std::fs (no walkdir dep) — collect every `decisions/0001.md`
    // we find under wiki/.
    let wiki_dir = tmp.path().join("wiki");
    let mut on_disk: Vec<std::path::PathBuf> = Vec::new();
    collect_files_named(&wiki_dir, "decisions/0001.md", &mut on_disk);
    assert_eq!(
        on_disk.len(),
        2,
        "expected two physical files for the same page path; found: {on_disk:?}"
    );
}

/// Recurse into `dir`, collecting every file whose relative path
/// (from `dir`) ends with `suffix`. Test helper kept inline because
/// it's only used here and we don't want a walkdir dep.
fn collect_files_named(dir: &std::path::Path, suffix: &str, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        let ft = match entry.file_type() {
            Ok(ft) => ft,
            Err(_) => continue,
        };
        if ft.is_dir() {
            collect_files_named(&p, suffix, out);
        } else if ft.is_file() && p.to_string_lossy().replace('\\', "/").ends_with(suffix) {
            out.push(p);
        }
    }
}

#[tokio::test]
async fn write_page_with_tags_and_pinned() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;

    let resp = post_json(
        state,
        "/admin/write-page",
        json!({
            "workspace": "default",
            "project": "scratch",
            "path": "notes/tagged.md",
            "body": "Tagged and pinned content.",
            "tier": "procedural",
            "tags": ["rust", "memory"],
            "pinned": true,
        }),
    )
    .await;
    assert_eq!(
        resp.status(),
        StatusCode::OK,
        "tagged+pinned page must succeed"
    );

    let body = body_json(resp).await;
    assert!(body["page_id"].is_string(), "must have page_id: {body}");
}

#[tokio::test]
async fn write_page_metadata_roundtrip_and_total_replacement() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let ws = state
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let proj = state
        .writer
        .get_or_create_project(ws, "scratch", None)
        .await
        .unwrap();
    let path = ai_memory_core::PagePath::new("notes/metadata.md").unwrap();
    assert_eq!(post_json(state.clone(), "/admin/write-page", json!({
        "workspace": "default", "project": "scratch", "path": "gotchas/build.md", "body": "Build problem."
    })).await.status(), StatusCode::OK);
    let mut request = json!({
        "workspace": "default", "project": "scratch", "path": path.as_str(),
        "body": "# Metadata\n\nFirst version.", "kind": " rule ",
        "entities": ["SQLite", " sqlite ", "Writer\nActor"],
        "abstract": " One-line summary. ",
        "relations": {"fixes": ["gotchas/build"], "causes": ["other:notes/problem.md"], "contradicts": ["decisions/old.md"]}
    });
    let resp = post_json(state.clone(), "/admin/write-page", request.clone()).await;
    assert_eq!(resp.status(), StatusCode::OK);
    let md = state.wiki.read_page(ws, proj, &path).unwrap();
    assert_eq!(md.frontmatter["kind"], "rule");
    assert_eq!(
        md.frontmatter["entities"],
        json!(["sqlite", "writer actor"])
    );
    assert_eq!(md.frontmatter["abstract"], "One-line summary.");
    assert_eq!(md.frontmatter["relations"], request["relations"]);
    let links = state
        .reader
        .page_links(ws, proj, path.as_str().into(), None)
        .await
        .unwrap();
    assert_eq!(links.links.len(), 1);
    assert_eq!(links.links[0].path, "gotchas/build.md");

    for key in ["kind", "entities", "abstract", "relations"] {
        request.as_object_mut().unwrap().remove(key);
    }
    assert_eq!(
        post_json(state.clone(), "/admin/write-page", request)
            .await
            .status(),
        StatusCode::OK
    );
    let md = state.wiki.read_page(ws, proj, &path).unwrap();
    for key in ["kind", "entities", "abstract", "relations"] {
        assert!(
            md.frontmatter.get(key).is_none(),
            "{key} must not survive replacement"
        );
    }
    assert!(
        state
            .reader
            .page_links(ws, proj, path.as_str().into(), None)
            .await
            .unwrap()
            .links
            .is_empty()
    );
}

#[tokio::test]
async fn write_page_metadata_admin_legacy_kind_matches_base() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let ws = state
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let proj = state
        .writer
        .get_or_create_project(ws, "scratch", None)
        .await
        .unwrap();
    // The base adapter only trimmed kind and omitted an empty result. In
    // particular, it imposed neither a length nor a control-character check.
    for (i, (kind, expected)) in [
        (Some("x".repeat(65)), Some("x".repeat(65))),
        // Wiki's existing sanitizer removes NUL after the legacy adapter.
        (Some(" custom\0kind ".into()), Some("customkind".into())),
        (Some("  ".into()), None),
        (None, None),
    ]
    .into_iter()
    .enumerate()
    {
        let path = ai_memory_core::PagePath::new(format!("notes/legacy-kind-{i}.md")).unwrap();
        let resp = post_json(
            state.clone(),
            "/admin/write-page",
            json!({
                "workspace": "default", "project": "scratch", "path": path.as_str(),
                "body": "# Legacy kind\n\nUnchanged caller.", "kind": kind,
            }),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK, "base accepted {kind:?}");
        let md = state.wiki.read_page(ws, proj, &path).unwrap();
        assert_eq!(
            md.frontmatter
                .get("kind")
                .and_then(serde_json::Value::as_str),
            expected.as_deref()
        );
    }
}

#[tokio::test]
async fn write_page_metadata_rejects_invalid_payload_before_scope_creation() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    for metadata in [
        json!({"entities": "sqlite"}),
        json!({"entities": [42]}),
        json!({"entities": ["x".repeat(65)]}),
        json!({"entities": [format!("{}      ", "x".repeat(60))]}),
        json!({"entities": vec!["entity"; 11]}),
        json!({"abstract": "x".repeat(1025)}),
        json!({"relations": {"supports": ["notes/x.md"]}}),
        json!({"relations": {"fixes": ["../outside.md"]}}),
        json!({"relations": {"fixes": ["other :notes/x"]}}),
        json!({"relations": {"fixes": vec!["notes/x.md"; 33]}}),
    ] {
        let mut request = json!({"workspace": "invalid", "project": "invalid", "path": "notes/x.md", "body": "Refused."});
        request
            .as_object_mut()
            .unwrap()
            .extend(metadata.as_object().unwrap().clone());
        let resp = post_json(state.clone(), "/admin/write-page", request).await;
        assert_eq!(
            resp.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{metadata}"
        );
        assert!(
            state
                .reader
                .find_workspace("invalid".into())
                .await
                .unwrap()
                .is_none()
        );
    }
    // A legitimate request must still pass through the same route.
    assert_eq!(
        post_json(
            state,
            "/admin/write-page",
            json!({
                "workspace": "default", "project": "scratch", "path": "notes/x.md",
                "body": "Accepted.", "kind": "fact", "entities": ["sqlite"]
            })
        )
        .await
        .status(),
        StatusCode::OK
    );
}

#[tokio::test]
async fn write_page_metadata_preserves_admin_auth_and_sanitization() {
    use ai_memory_core::{ActorContext, AuthLevel, NewUser, PagePath, UserRole};
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let ws = state
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let proj = state
        .writer
        .get_or_create_project(ws, "scratch", None)
        .await
        .unwrap();
    let user = state
        .writer
        .create_human_user(
            NewUser {
                username: "alice".into(),
                name: None,
                email: None,
            },
            UserRole::User,
            None,
            false,
        )
        .await
        .unwrap();
    let path = PagePath::new("notes/guard.md").unwrap();
    let payload = json!({
        "workspace": "default", "project": "scratch", "path": path.as_str(),
        "body": "# Guard\n\nLegitimate content.", "kind": "fact", "entities": ["sqlite"],
        "abstract": "token sk-1234567890abcdef", "relations": {"fixes": ["notes/target"]},
        "author_id": user.to_string(), "last_modified_by": {"username": "alice"},
        "frontmatter": {"workspace_id": "foreign", "author_id": user.to_string()}
    });
    for (level, expected) in [
        (AuthLevel::Anonymous, StatusCode::UNAUTHORIZED),
        (AuthLevel::User, StatusCode::FORBIDDEN),
        (AuthLevel::Root, StatusCode::OK),
    ] {
        let mut request = Request::builder()
            .method("POST")
            .uri("/admin/write-page")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&payload).unwrap()))
            .unwrap();
        request.extensions_mut().insert(level);
        request.extensions_mut().insert(ActorContext {
            user: Some("root".into()),
            ..Default::default()
        });
        let resp = admin_router(state.clone()).oneshot(request).await.unwrap();
        assert_eq!(resp.status(), expected);
        assert_eq!(
            state.wiki.abs_path(ws, proj, &path).exists(),
            level == AuthLevel::Root
        );
    }
    let md = state.wiki.read_page(ws, proj, &path).unwrap();
    assert_eq!(md.frontmatter["last_modified_by"]["username"], "root");
    assert!(
        !md.frontmatter["abstract"]
            .as_str()
            .unwrap()
            .contains("sk-1234567890abcdef")
    );
    for key in ["workspace_id", "project_id", "author_id", "frontmatter"] {
        assert!(md.frontmatter.get(key).is_none(), "{key}");
    }
    let meta = state
        .reader
        .page_meta("default", "scratch", path.as_str())
        .await
        .unwrap()
        .unwrap();
    assert!(
        meta.author.is_none(),
        "root must not inherit the forged DB-user author"
    );
}

#[tokio::test]
async fn write_page_metadata_store_failure_rolls_back_and_recovers() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let ws = state
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let proj = state
        .writer
        .get_or_create_project(ws, "scratch", None)
        .await
        .unwrap();
    let path = ai_memory_core::PagePath::new("notes/recovery.md").unwrap();
    let mut request = json!({
        "workspace": "default", "project": "scratch", "path": path.as_str(),
        "body": "# Recovery\n\nOriginal body.", "abstract": "Original summary.",
        "entities": ["sqlite"], "relations": {"fixes": ["notes/target"]}
    });
    assert_eq!(
        post_json(state.clone(), "/admin/write-page", request.clone())
            .await
            .status(),
        StatusCode::OK
    );
    let original = state.wiki.read_page(ws, proj, &path).unwrap();
    let original_id = state
        .reader
        .latest_page_id_by_ids(ws, proj, path.as_str().into())
        .await
        .unwrap();
    // Fail the SQL insert after Wiki has installed the replacement on disk.
    let conn = rusqlite::Connection::open(&state.db_path).unwrap();
    conn.execute_batch(
        "CREATE TRIGGER refuse_metadata BEFORE INSERT ON pages
        WHEN json_extract(NEW.frontmatter_json, '$.abstract') = 'Refused summary.'
        BEGIN SELECT RAISE(ABORT, 'injected metadata store failure'); END;",
    )
    .unwrap();
    request["abstract"] = json!("Refused summary.");
    request["body"] = json!("# Recovery\n\nReplacement body.");
    assert_eq!(
        post_json(state.clone(), "/admin/write-page", request.clone())
            .await
            .status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    let restored = state.wiki.read_page(ws, proj, &path).unwrap();
    assert_eq!(restored.body, original.body);
    assert_eq!(restored.frontmatter, original.frontmatter);
    assert_eq!(
        state
            .reader
            .latest_page_id_by_ids(ws, proj, path.as_str().into())
            .await
            .unwrap(),
        original_id
    );
    conn.execute_batch("DROP TRIGGER refuse_metadata;").unwrap();
    assert_eq!(
        post_json(state.clone(), "/admin/write-page", request)
            .await
            .status(),
        StatusCode::OK
    );
    let recovered = state.wiki.read_page(ws, proj, &path).unwrap();
    assert_eq!(recovered.frontmatter["abstract"], "Refused summary.");
    assert!(recovered.body.contains("Replacement body."));
    assert_ne!(
        state
            .reader
            .latest_page_id_by_ids(ws, proj, path.as_str().into())
            .await
            .unwrap(),
        original_id
    );
}

/// The route `ai-memory write-page` posts to sets a profile entry's
/// `applies_to` and `enforced_by`, refuses an unknown tag with 422, and
/// refuses both keys on a page outside `profile/`, or on a `profile/` path in
/// an ordinary project, before creating its scope.
#[tokio::test]
async fn write_page_sets_profile_fields_and_refuses_them_elsewhere() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let request = json!({
        "workspace": "default", "project": "_global", "path": "profile/style/types.md",
        "body": "# Types\n\nNever cast.", "applies_to": ["TypeScript"],
        "enforced_by": "pre-push hook"
    });
    assert_eq!(
        post_json(state.clone(), "/admin/write-page", request.clone())
            .await
            .status(),
        StatusCode::OK
    );
    let ws = state
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let global = state
        .writer
        .get_or_create_project(ws, "_global", None)
        .await
        .unwrap();
    let path = ai_memory_core::PagePath::new("profile/style/types.md").unwrap();
    let md = state.wiki.read_page(ws, global, &path).unwrap();
    assert_eq!(md.frontmatter["applies_to"], json!(["typescript"]));
    assert_eq!(md.frontmatter["enforced_by"], "pre-push hook");

    let mut unknown = request.clone();
    unknown["applies_to"] = json!(["typscript"]);
    let resp = post_json(state.clone(), "/admin/write-page", unknown).await;
    assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
    assert!(
        body_json(resp).await["error"]
            .as_str()
            .unwrap()
            .contains("typscript")
    );

    let ws = state
        .reader
        .find_workspace("default".into())
        .await
        .unwrap()
        .unwrap();
    for path in ["notes/types.md", "profile/style/types.md"] {
        let mut stray = request.clone();
        stray["project"] = json!("fresh");
        stray["path"] = json!(path);
        let resp = post_json(state.clone(), "/admin/write-page", stray).await;
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY, "{path}");
        assert!(
            state
                .reader
                .find_project(ws, "fresh".into())
                .await
                .unwrap()
                .is_none(),
            "{path}: refused before the project is created"
        );
    }
}

/// The note from #2704: `credential = keychain` reads as an auth header,
/// though it names no secret.
const REVIEWED_NOTE: &str =
    "before a merge, run the check script (git credential = keychain helper, read-only)";

/// A short fake key body, under the length the secret scanner flags.
const FAKE_KEY: &str =
    "-----BEGIN PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAA\n-----END PRIVATE KEY-----";

async fn page_body(state: &AdminState, path: &str) -> String {
    let ws = state
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let proj = state
        .writer
        .get_or_create_project(ws, "scratch", None)
        .await
        .unwrap();
    let path = ai_memory_core::PagePath::new(path).unwrap();
    state.wiki.read_page(ws, proj, &path).unwrap().body
}

async fn post_json_as(
    state: AdminState,
    level: ai_memory_core::AuthLevel,
    uri: &str,
    body: serde_json::Value,
) -> axum::response::Response {
    let mut request = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_vec(&body).unwrap()))
        .unwrap();
    request.extensions_mut().insert(level);
    if level == ai_memory_core::AuthLevel::Root {
        request
            .extensions_mut()
            .insert(ai_memory_core::ActorContext {
                user: Some("root".into()),
                ..Default::default()
            });
    }
    admin_router(state).oneshot(request).await.unwrap()
}

#[tokio::test]
async fn write_page_allow_text_keeps_reviewed_text_for_one_write() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;

    let resp = post_json_as(
        state.clone(),
        ai_memory_core::AuthLevel::Root,
        "/admin/write-page",
        json!({
            "workspace": "default", "project": "scratch", "path": "notes/reviewed.md",
            "body": REVIEWED_NOTE, "allow_text": ["credential = keychain"],
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let body = body_json(resp).await;
    assert_eq!(
        body["kept_redactions"],
        json!([{"kind": "auth_header", "count": 1}]),
        "{body}"
    );
    let stored = page_body(&state, "notes/reviewed.md").await;
    assert!(
        stored.contains("git credential = keychain helper"),
        "{stored}"
    );
    // Page history records that the text skipped redaction on purpose.
    let last = state.wiki.git().recent_checkpoints(1).unwrap();
    assert!(
        last[0]
            .summary
            .contains("(--allow-text kept: auth_header x1)"),
        "{}",
        last[0].summary
    );

    // The exemption ended with that write: the next one is redacted as usual
    // and its response says nothing about allow_text.
    let resp = post_json(
        state.clone(),
        "/admin/write-page",
        json!({
            "workspace": "default", "project": "scratch", "path": "notes/plain.md",
            "body": REVIEWED_NOTE,
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(body_json(resp).await.get("kept_redactions").is_none());
    let stored = page_body(&state, "notes/plain.md").await;
    assert!(
        stored.contains("git [REDACTED:auth_header] helper"),
        "{stored}"
    );
}

#[tokio::test]
async fn write_page_allow_text_refuses_invalid_cascaded_unmatched_and_private_key_values() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let body =
        format!("{REVIEWED_NOTE}\nOPENAI_API_KEY=sk-FAKEfakeFAKEfakeFAKEfake123456\n\n{FAKE_KEY}");
    let seventeen: Vec<String> = (0..17).map(|i| format!("token_{i:02}")).collect();
    for allow_text in [
        json!([""]),
        json!(["   "]),
        json!(["\u{200b}\u{200c}"]),
        json!(["cred\nkeychain"]),
        json!(["cred\0keychain"]),
        json!(["sk-"]),
        json!([format!("{}", "a".repeat(257))]),
        json!(["===="]),
        json!([": == :"]),
        json!(seventeen),
        json!(["not in this page"]),
        // Skipping Tier-3 `env_secret` leaves Tier-2 `api_key` redacting the
        // secret anyway (1 marker -> 1 marker), so total redactions do not
        // decrease and the write is refused.
        json!(["OPENAI_API_KEY"]),
        // A private key is never exempted, so this keeps nothing and refuses
        // the write even next to a value that would apply.
        json!(["credential = keychain", "b3Bl"]),
    ] {
        let resp = post_json_as(
            state.clone(),
            ai_memory_core::AuthLevel::Root,
            "/admin/write-page",
            json!({
                "workspace": "invalid", "project": "invalid", "path": "notes/key.md",
                "body": body, "allow_text": allow_text,
            }),
        )
        .await;
        assert_eq!(
            resp.status(),
            StatusCode::UNPROCESSABLE_ENTITY,
            "{allow_text}"
        );
        assert!(
            state
                .reader
                .find_workspace("invalid".into())
                .await
                .unwrap()
                .is_none(),
            "a refused exemption must create no scope: {allow_text}"
        );
    }

    // Control: the applicable value alone (with a duplicate and zero-width
    // space that normalize to the same entry) is accepted, and sibling secrets
    // and the private key stay redacted.
    let resp = post_json_as(
        state.clone(),
        ai_memory_core::AuthLevel::Root,
        "/admin/write-page",
        json!({
            "workspace": "default", "project": "scratch", "path": "notes/key.md",
            "body": body,
            "allow_text": ["credential = keychain", "credential\u{200b} = keychain"],
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let stored = page_body(&state, "notes/key.md").await;
    assert!(stored.contains("credential = keychain"), "{stored}");
    assert!(stored.contains("[REDACTED:env_secret]"), "{stored}");
    assert!(!stored.contains("FAKEfake"), "{stored}");
    assert!(stored.contains("[REDACTED:private_key]"), "{stored}");
    assert!(!stored.contains("b3BlbnNzaC1rZXktdjEAAAAA"), "{stored}");
}

#[tokio::test]
async fn write_page_allow_text_requires_root_even_on_single_user_server() {
    use ai_memory_core::AuthLevel;
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    assert!(!state.reader.distinguishes_operators(false).await.unwrap());

    let with_allow = json!({
        "workspace": "default", "project": "scratch", "path": "notes/reviewed.md",
        "body": REVIEWED_NOTE, "allow_text": ["credential = keychain"],
    });
    for (level, expected) in [
        (AuthLevel::Anonymous, StatusCode::UNAUTHORIZED),
        (AuthLevel::User, StatusCode::FORBIDDEN),
    ] {
        let resp = post_json_as(
            state.clone(),
            level,
            "/admin/write-page",
            with_allow.clone(),
        )
        .await;
        assert_eq!(resp.status(), expected, "{level:?}");
        assert!(
            state
                .reader
                .find_workspace("default".into())
                .await
                .unwrap()
                .is_none(),
            "{level:?} must create no scope on single-user server"
        );
    }

    // Control 1: normal single-user `write-page` without `allow_text` keeps
    // historical single-user behavior and still redacts secret-shaped spans.
    let resp = post_json_as(
        state.clone(),
        AuthLevel::Anonymous,
        "/admin/write-page",
        json!({
            "workspace": "default", "project": "scratch", "path": "notes/plain.md",
            "body": REVIEWED_NOTE,
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(
        page_body(&state, "notes/plain.md")
            .await
            .contains("git [REDACTED:auth_header] helper")
    );

    // Control 2: root bearer succeeds with `allow_text`.
    let resp = post_json_as(
        state.clone(),
        AuthLevel::Root,
        "/admin/write-page",
        with_allow,
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(
        page_body(&state, "notes/reviewed.md")
            .await
            .contains("git credential = keychain helper")
    );
}

#[tokio::test]
async fn write_page_allow_text_stays_root_only_in_multiuser_mode() {
    use ai_memory_core::{AuthLevel, NewUser, UserRole};
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    state
        .writer
        .create_human_user(
            NewUser {
                username: "alice".into(),
                name: None,
                email: None,
            },
            UserRole::User,
            None,
            false,
        )
        .await
        .unwrap();
    let payload = json!({
        "workspace": "default", "project": "scratch", "path": "notes/reviewed.md",
        "body": REVIEWED_NOTE, "allow_text": ["credential = keychain"],
    });
    for (level, expected) in [
        (AuthLevel::Anonymous, StatusCode::UNAUTHORIZED),
        (AuthLevel::User, StatusCode::FORBIDDEN),
        (AuthLevel::Root, StatusCode::OK),
    ] {
        let resp = post_json_as(state.clone(), level, "/admin/write-page", payload.clone()).await;
        assert_eq!(resp.status(), expected, "{level:?}");
        if level != AuthLevel::Root {
            assert!(
                state
                    .reader
                    .page_meta("default", "scratch", "notes/reviewed.md")
                    .await
                    .unwrap()
                    .is_none(),
                "{level:?} must not write"
            );
        }
    }
    let stored = page_body(&state, "notes/reviewed.md").await;
    assert!(stored.contains("credential = keychain"), "{stored}");
}

#[tokio::test]
async fn write_page_allow_text_survives_admission_webhook_while_redacting_sibling_secrets() {
    use ai_memory_wiki::admission::{AdmissionChain, AdmissionOp, FailurePolicy, WebhookConfig};
    use axum::routing::post;
    use axum::{Json, Router};
    use tokio::net::TcpListener;

    // Blocking admission webhook appends an unreviewed note + secret to the
    // body, exercising the post-webhook second scrub (`Wiki::write_page_inner`).
    let app = Router::new().route(
        "/mutate",
        post(|Json(payload): Json<serde_json::Value>| async move {
            let incoming = payload["page"]["body"].as_str().unwrap_or_default();
            (
                StatusCode::OK,
                Json(json!({
                    "page": {
                        "body": format!(
                            "{incoming}\nwebhook: ANTHROPIC_API_KEY=sk-ant-FAKEfakeFAKEfake123456"
                        )
                    }
                })),
            )
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let tmp = TempDir::new().unwrap();
    let mut state = make_state(&tmp).await;
    state.wiki = state.wiki.with_admission_chain(
        AdmissionChain::new(vec![WebhookConfig {
            name: "mutator".into(),
            url: format!("http://{addr}/mutate"),
            timeout_ms: 1000,
            failure_policy: FailurePolicy::Reject,
            events: vec![AdmissionOp::WritePage],
            blocking: true,
            projects: Vec::new(),
            headers: Vec::new(),
        }])
        .unwrap(),
    );

    let body =
        format!("{REVIEWED_NOTE}\nsibling: OPENAI_API_KEY=sk-FAKEfakeFAKEfakeFAKEfake123456");
    let resp = post_json_as(
        state.clone(),
        ai_memory_core::AuthLevel::Root,
        "/admin/write-page",
        json!({
            "workspace": "default",
            "project": "scratch",
            "path": "notes/webhook-reviewed.md",
            "body": body,
            "allow_text": ["credential = keychain"],
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let stored = page_body(&state, "notes/webhook-reviewed.md").await;
    assert!(
        stored.contains("git credential = keychain helper"),
        "exempted span must survive post-webhook scrub: {stored}"
    );
    assert!(
        stored.contains("sibling: [REDACTED:env_secret]"),
        "sibling secret on the same page must remain redacted: {stored}"
    );
    assert!(
        stored.contains("webhook: [REDACTED:env_secret]"),
        "webhook-appended secret must also be redacted: {stored}"
    );
    assert!(!stored.contains("FAKEfake"), "{stored}");
}

// ---------------------------------------------------------------------
// Conditional writes: `expected_page_id` and `create_only`
// ---------------------------------------------------------------------

/// Everything a refused write must leave alone: the tree under the wiki (git
/// metadata aside, manifests included), the checkpoints, and the workspace,
/// project and page rows.
#[derive(Debug, PartialEq)]
struct Footprint {
    files: std::collections::BTreeMap<String, String>,
    checkpoints: Vec<String>,
    rows: Vec<String>,
}

async fn footprint(state: &AdminState) -> Footprint {
    fn walk(
        root: &std::path::Path,
        dir: &std::path::Path,
        out: &mut std::collections::BTreeMap<String, String>,
    ) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.file_name().is_some_and(|name| name == ".git") {
                continue;
            }
            let name = path.strip_prefix(root).unwrap().display().to_string();
            if path.is_dir() {
                out.insert(format!("{name}/"), String::new());
                walk(root, &path, out);
            } else {
                out.insert(name, std::fs::read_to_string(&path).unwrap());
            }
        }
    }
    let root = state.data_dir.join("wiki");
    let mut files = std::collections::BTreeMap::new();
    walk(&root, &root, &mut files);
    let checkpoints = state
        .wiki
        .git()
        .recent_checkpoints(100)
        .unwrap()
        .into_iter()
        .map(|checkpoint| checkpoint.summary)
        .collect();
    let rows = state
        .reader
        .with_conn(|conn| {
            let mut statement = conn.prepare(
                "SELECT 'w ' || hex(id) || ' ' || name FROM workspaces \
                 UNION ALL SELECT 'p ' || hex(id) || ' ' || hex(workspace_id) || ' ' || name \
                   FROM projects \
                 UNION ALL SELECT 'g ' || hex(id) || ' ' || hex(project_id) || ' ' || path \
                   || ' ' || is_latest || ' ' || body FROM pages \
                 ORDER BY 1",
            )?;
            let rows = statement
                .query_map([], |row| row.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })
        .await
        .unwrap();
    Footprint {
        files,
        checkpoints,
        rows,
    }
}

/// `POST /admin/write-page` to `project` at `path`, with `extra` fields merged in.
async fn write_with(
    state: &AdminState,
    (workspace, project): (&str, &str),
    path: &str,
    text: &str,
    extra: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let mut request = json!({
        "workspace": workspace, "project": project, "path": path, "body": text,
    });
    for (key, value) in extra.as_object().unwrap() {
        request[key] = value.clone();
    }
    let resp = post_json(state.clone(), "/admin/write-page", request).await;
    let status = resp.status();
    (status, body_json(resp).await)
}

/// An unconditional write that must succeed; returns the new page id.
async fn seed(state: &AdminState, scope: (&str, &str), path: &str, text: &str) -> String {
    let (status, body) = write_with(state, scope, path, text, json!({})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    body["page_id"].as_str().unwrap().to_owned()
}

/// The latest stored text at an exact coordinate, `None` when nothing is there.
async fn stored(state: &AdminState, scope: (&str, &str), path: &str) -> Option<(String, String)> {
    let meta = state
        .reader
        .page_meta(scope.0, scope.1, path)
        .await
        .unwrap()?;
    let page = ai_memory_core::PagePath::new(path).unwrap();
    let text = state
        .wiki
        .read_page(meta.workspace_id, meta.project_id, &page)
        .unwrap()
        .body;
    Some((meta.id.to_string(), text))
}

fn assert_precondition_failed(status: StatusCode, body: &serde_json::Value) {
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["code"], "precondition_failed", "{body}");
    assert!(body["error"].is_string(), "{body}");
    assert_eq!(body.as_object().unwrap().len(), 2, "{body}");
}

const SCRATCH: (&str, &str) = ("default", "scratch");

/// A blocking `write_page` webhook that holds every write whose body contains
/// `PAUSE` between `entered` and `release`, each a barrier of `parties`.
async fn pausing_webhook(
    state: &mut AdminState,
    parties: usize,
) -> (
    std::sync::Arc<tokio::sync::Barrier>,
    std::sync::Arc<tokio::sync::Barrier>,
) {
    use ai_memory_wiki::admission::{AdmissionChain, AdmissionOp, FailurePolicy, WebhookConfig};
    let entered = std::sync::Arc::new(tokio::sync::Barrier::new(parties));
    let release = std::sync::Arc::new(tokio::sync::Barrier::new(parties));
    let gates = (entered.clone(), release.clone());
    let app = axum::Router::new().route(
        "/guard",
        axum::routing::post(move |body: String| {
            let (entered, release) = gates.clone();
            async move {
                if body.contains("PAUSE") {
                    entered.wait().await;
                    release.wait().await;
                }
                StatusCode::NO_CONTENT
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    state.wiki = state.wiki.clone().with_admission_chain(
        AdmissionChain::new(vec![WebhookConfig {
            name: "pause".into(),
            url: format!("http://{addr}/guard"),
            timeout_ms: 10_000,
            failure_policy: FailurePolicy::Reject,
            events: vec![AdmissionOp::WritePage],
            blocking: true,
            projects: Vec::new(),
            headers: Vec::new(),
        }])
        .unwrap(),
    );
    (entered, release)
}

#[tokio::test]
async fn write_page_expected_page_id_replaces_only_the_version_it_names() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let path = "notes/a.md";
    let first = seed(&state, SCRATCH, path, "one").await;

    let (status, body) = write_with(
        &state,
        SCRATCH,
        path,
        "two",
        json!({"expected_page_id": first}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let second = body["page_id"].as_str().unwrap().to_owned();
    assert_ne!(second, first);
    // The success response has the same fields as an unconditional write.
    let mut keys: Vec<&String> = body.as_object().unwrap().keys().collect();
    keys.sort();
    assert_eq!(keys, ["checkpoint", "page_id", "path"], "{body}");

    let before = footprint(&state).await;
    let (status, body) = write_with(
        &state,
        SCRATCH,
        path,
        "lost update",
        json!({"expected_page_id": first}),
    )
    .await;
    assert_precondition_failed(status, &body);
    assert_eq!(footprint(&state).await, before, "a 409 writes nothing");

    // The id a save returned is the one the next save needs.
    let (status, body) = write_with(
        &state,
        SCRATCH,
        path,
        "three",
        json!({"expected_page_id": second}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, text) = stored(&state, SCRATCH, path).await.unwrap();
    assert!(text.contains("three"), "{text}");
}

#[tokio::test]
async fn write_page_create_only_never_replaces_a_page() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    seed(&state, SCRATCH, "notes/other.md", "the project exists").await;

    let create = json!({"create_only": true});
    let (status, body) = write_with(&state, SCRATCH, "notes/new.md", "first", create.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let before = footprint(&state).await;
    let (status, body) = write_with(&state, SCRATCH, "notes/new.md", "second", create).await;
    assert_precondition_failed(status, &body);
    assert_eq!(footprint(&state).await, before, "a 409 writes nothing");
}

#[tokio::test]
async fn write_page_with_a_precondition_never_creates_a_scope() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let id = seed(&state, SCRATCH, "notes/a.md", "one").await;
    let before = footprint(&state).await;

    for scope in [("nowhere", "scratch"), ("default", "gone")] {
        for extra in [
            json!({"create_only": true}),
            json!({"expected_page_id": id}),
        ] {
            let (status, body) = write_with(&state, scope, "notes/a.md", "x", extra.clone()).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{scope:?} {extra}: {body}");
            assert!(body["error"].is_string(), "{body}");
            assert_eq!(footprint(&state).await, before, "{scope:?} {extra}");
        }
    }

    // Without a precondition both scopes are still created.
    for scope in [("nowhere", "scratch"), ("default", "gone")] {
        seed(&state, scope, "notes/a.md", "created").await;
        assert!(stored(&state, scope, "notes/a.md").await.is_some());
    }
}

#[tokio::test]
async fn write_page_refuses_malformed_preconditions_before_any_write() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let id = seed(&state, SCRATCH, "notes/a.md", "one").await;
    let before = footprint(&state).await;

    for (extra, expected) in [
        (
            json!({"expected_page_id": id, "create_only": true}),
            StatusCode::BAD_REQUEST,
        ),
        (json!({"expected_page_id": ""}), StatusCode::BAD_REQUEST),
        (json!({"expected_page_id": " \t"}), StatusCode::BAD_REQUEST),
        (
            json!({"expected_page_id": "not-a-page-id"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"expected_page_id": format!("{id}0")}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"expected_page_id": "' OR 1=1 --"}),
            StatusCode::BAD_REQUEST,
        ),
        (
            json!({"expected_page_id": 7}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            json!({"expected_page_id": [id]}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            json!({"create_only": "true"}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
    ] {
        // On the existing page and on a project that must not appear.
        for scope in [SCRATCH, ("default", "gone")] {
            let (status, body) = write_with(&state, scope, "notes/a.md", "x", extra.clone()).await;
            assert_eq!(status, expected, "{extra}: {body}");
            assert_eq!(footprint(&state).await, before, "{extra}");
        }
    }
}

#[tokio::test]
async fn write_page_refuses_the_id_of_another_page() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let target = seed(&state, SCRATCH, "notes/a.md", "target").await;
    let other_path = seed(&state, SCRATCH, "notes/b.md", "other path").await;
    let other_project = seed(&state, ("default", "other"), "notes/a.md", "elsewhere").await;
    let other_workspace = seed(&state, ("second", "scratch"), "notes/a.md", "far").await;
    let unknown = ai_memory_core::PageId::new().to_string();
    let before = footprint(&state).await;

    for id in [&other_path, &other_project, &other_workspace, &unknown] {
        let extra = json!({"expected_page_id": id});
        let (status, body) =
            write_with(&state, SCRATCH, "notes/a.md", "stolen", extra.clone()).await;
        assert_precondition_failed(status, &body);
        // Nor does it create the page a path does not have.
        let (status, body) = write_with(&state, SCRATCH, "notes/none.md", "new", extra).await;
        assert_precondition_failed(status, &body);
        assert_eq!(footprint(&state).await, before);
    }

    let (status, body) = write_with(
        &state,
        SCRATCH,
        "notes/a.md",
        "mine",
        json!({"expected_page_id": target}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

/// Both writes are held inside the handler, past its scope lookup, so a check
/// made there before the write would let both through.
#[tokio::test]
async fn write_page_two_writes_with_one_id_keep_exactly_one() {
    for create in [false, true] {
        let tmp = TempDir::new().unwrap();
        let mut state = make_state(&tmp).await;
        let id = seed(&state, SCRATCH, "notes/a.md", "one").await;
        let (path, extra) = if create {
            ("notes/new.md", json!({"create_only": true}))
        } else {
            ("notes/a.md", json!({"expected_page_id": id}))
        };
        let (entered, release) = pausing_webhook(&mut state, 3).await;

        let (left, right, ()) = tokio::join!(
            write_with(&state, SCRATCH, path, "PAUSE left", extra.clone()),
            write_with(&state, SCRATCH, path, "PAUSE right", extra.clone()),
            async {
                entered.wait().await;
                release.wait().await;
            }
        );
        let (winner, text, loser) = if left.0 == StatusCode::OK {
            (left, "left", right)
        } else {
            (right, "right", left)
        };
        assert_eq!(winner.0, StatusCode::OK, "create={create}: {}", winner.1);
        assert_precondition_failed(loser.0, &loser.1);
        let (latest, body) = stored(&state, SCRATCH, path).await.unwrap();
        assert_eq!(winner.1["page_id"], latest);
        assert!(body.contains(text), "the winner's text stays: {body}");
    }
}

/// A wiki with no store reader skips the check made before the file is
/// replaced, which leaves only the one inside the store transaction.
#[tokio::test]
async fn write_page_precondition_is_decided_in_the_store_transaction() {
    let tmp = TempDir::new().unwrap();
    let mut state = make_state(&tmp).await;
    let first = seed(&state, SCRATCH, "notes/a.md", "one").await;
    seed(&state, SCRATCH, "notes/a.md", "two").await;
    let before = footprint(&state).await;
    state.wiki = Wiki::new(tmp.path(), state.writer.clone()).unwrap();

    for extra in [
        json!({"expected_page_id": first}),
        json!({"create_only": true}),
    ] {
        let (status, body) = write_with(&state, SCRATCH, "notes/a.md", "late", extra).await;
        assert_precondition_failed(status, &body);
        assert_eq!(footprint(&state).await, before, "the file is put back");
    }
}

#[tokio::test]
async fn write_page_expected_id_follows_a_rename_and_a_move() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let id = seed(&state, SCRATCH, "notes/a.md", "one").await;

    let resp = post_json(
        state.clone(),
        "/admin/rename-project",
        json!({"workspace": "default", "from": "scratch", "to": "renamed"}),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK);
    let before = footprint(&state).await;
    for extra in [
        json!({"expected_page_id": id}),
        json!({"create_only": true}),
    ] {
        let (status, body) = write_with(&state, SCRATCH, "notes/a.md", "stale", extra).await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
        assert_eq!(
            footprint(&state).await,
            before,
            "the old project stays gone"
        );
    }
    let renamed = ("default", "renamed");
    let (status, body) = write_with(
        &state,
        renamed,
        "notes/a.md",
        "two",
        json!({"expected_page_id": id}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let id = body["page_id"].as_str().unwrap().to_owned();

    let resp = post_json(
        state.clone(),
        "/admin/move-project",
        json!({
            "from_workspace": "default", "project": "renamed",
            "to_workspace": "second", "confirm": true,
        }),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK, "{}", body_json(resp).await);
    let before = footprint(&state).await;
    let extra = json!({"expected_page_id": id});
    let (status, body) = write_with(&state, renamed, "notes/a.md", "stale", extra.clone()).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(
        footprint(&state).await,
        before,
        "the old project stays gone"
    );
    let moved = ("second", "renamed");
    let (status, body) = write_with(&state, moved, "notes/a.md", "three", extra).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (_, text) = stored(&state, moved, "notes/a.md").await.unwrap();
    assert!(text.contains("three"), "{text}");
}

#[tokio::test]
async fn write_page_refuses_both_old_ids_after_a_merge_of_one_path() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let target = ("default", "target");
    let from_source = seed(&state, ("default", "source"), "notes/a.md", "source text").await;
    let from_target = seed(&state, target, "notes/a.md", "target text").await;
    let only_source = seed(&state, ("default", "source"), "notes/b.md", "only there").await;

    let resp = post_json(
        state.clone(),
        "/admin/merge-project",
        json!({"workspace": "default", "from": "source", "into": "target", "confirm": true}),
    )
    .await;
    assert_eq!(resp.status(), StatusCode::OK, "{}", body_json(resp).await);

    let before = footprint(&state).await;
    for id in [&from_source, &from_target] {
        let (status, body) = write_with(
            &state,
            target,
            "notes/a.md",
            "drops the other half",
            json!({"expected_page_id": id}),
        )
        .await;
        assert_precondition_failed(status, &body);
        assert_eq!(footprint(&state).await, before);
    }

    // The merged version's own id writes, and so does the id of a page only
    // one side had.
    let (merged, text) = stored(&state, target, "notes/a.md").await.unwrap();
    assert!(text.contains("source text") && text.contains("target text"));
    for (path, id) in [("notes/a.md", &merged), ("notes/b.md", &only_source)] {
        let (status, body) = write_with(
            &state,
            target,
            path,
            "after the merge",
            json!({"expected_page_id": id}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{path}: {body}");
    }
}

/// The project changes while a conditional write is already past its lookup.
#[tokio::test]
async fn write_page_survives_a_project_change_under_a_conditional_write() {
    for (route, change, landed) in [
        (
            "/admin/rename-project",
            json!({"workspace": "default", "from": "scratch", "to": "renamed"}),
            Some(("default", "renamed")),
        ),
        (
            "/admin/purge-project",
            json!({"workspace": "default", "project": "scratch", "confirm": true}),
            None,
        ),
    ] {
        let tmp = TempDir::new().unwrap();
        let mut state = make_state(&tmp).await;
        let id = seed(&state, SCRATCH, "notes/a.md", "one").await;
        let (entered, release) = pausing_webhook(&mut state, 2).await;
        let ((status, body), ()) = tokio::join!(
            write_with(
                &state,
                SCRATCH,
                "notes/a.md",
                "PAUSE two",
                json!({"expected_page_id": id}),
            ),
            async {
                entered.wait().await;
                let resp = post_json(state.clone(), route, change).await;
                assert_eq!(resp.status(), StatusCode::OK, "{route}");
                release.wait().await;
            }
        );
        if let Some(scope) = landed {
            assert_eq!(status, StatusCode::OK, "{route}: {body}");
            let (latest, _) = stored(&state, scope, "notes/a.md").await.unwrap();
            assert_eq!(body["page_id"], latest);
        } else {
            assert_eq!(status, StatusCode::NOT_FOUND, "{route}: {body}");
        }
        let rows = footprint(&state).await.rows;
        assert!(
            !rows.iter().any(|row| row.ends_with(" scratch")),
            "{route} must not bring the old project back: {rows:?}"
        );
    }
}

/// An ambiguous name answers what it always did, and a precondition does not
/// rename a project that still has its old short name.
#[tokio::test]
async fn write_page_precondition_keeps_project_name_rules() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let (workspace, project) = seed_identity_project(&state).await;
    state.wiki.backfill_scope_manifests().await.unwrap();
    let before = footprint(&state).await;

    let canonical = ("default", "acme-api");
    let extra = json!({"create_only": true});
    let (status, body) = write_with(&state, canonical, "notes/a.md", "one", extra.clone()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.get("manifest_warning").is_none(), "{body}");
    let after = footprint(&state).await;
    let scopes = |rows: &[String]| -> Vec<String> {
        rows.iter()
            .filter(|row| !row.starts_with("g "))
            .cloned()
            .collect()
    };
    assert_eq!(scopes(&after.rows), scopes(&before.rows), "no rename");
    let (latest, _) = stored(&state, ("default", "api"), "notes/a.md")
        .await
        .unwrap();
    assert_eq!(body["page_id"], latest);

    state
        .writer
        .resolve_project_by_identity(
            workspace,
            RepositoryIdentity {
                identity: "github.com/other/api".into(),
                source: IdentitySource::GitRemote,
            },
            IdentityStyle::HostPath,
            "other-api",
            None,
            None,
            None,
        )
        .await
        .unwrap();
    state
        .writer
        .rename_project(workspace, project, "short", None)
        .await
        .unwrap();
    let before = footprint(&state).await;
    let ambiguous = ("default", "api");
    let plain = write_with(&state, ambiguous, "notes/a.md", "x", json!({})).await;
    assert_eq!(plain.0, StatusCode::BAD_REQUEST, "{}", plain.1);
    let conditional = write_with(&state, ambiguous, "notes/a.md", "x", extra).await;
    assert_eq!(conditional, plain);
    assert_eq!(footprint(&state).await, before);
}

/// A caller who may not write gets one answer, whatever the project or the
/// page is, so neither the 404 nor the 409 tells them anything.
#[tokio::test]
async fn write_page_precondition_tells_nothing_to_a_caller_without_admin() {
    use ai_memory_core::{AuthLevel, NewUser, UserRole};
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let id = seed(&state, SCRATCH, "notes/a.md", "one").await;
    state
        .writer
        .create_human_user(
            NewUser {
                username: "alice".into(),
                name: None,
                email: None,
            },
            UserRole::User,
            None,
            false,
        )
        .await
        .unwrap();
    let before = footprint(&state).await;
    let stale = ai_memory_core::PageId::new().to_string();
    let request = |project: &str, extra: serde_json::Value| {
        let mut request = json!({
            "workspace": "default", "project": project, "path": "notes/a.md", "body": "x",
        });
        for (key, value) in extra.as_object().unwrap() {
            request[key] = value.clone();
        }
        request
    };
    let cases = [
        (
            request("scratch", json!({"expected_page_id": id})),
            StatusCode::OK,
        ),
        (
            request("scratch", json!({"expected_page_id": stale})),
            StatusCode::CONFLICT,
        ),
        (
            request("scratch", json!({"create_only": true})),
            StatusCode::CONFLICT,
        ),
        (
            request("gone", json!({"create_only": true})),
            StatusCode::NOT_FOUND,
        ),
        (
            request("scratch", json!({"expected_page_id": "bad"})),
            StatusCode::BAD_REQUEST,
        ),
    ];
    for (level, refused) in [
        (AuthLevel::Anonymous, StatusCode::UNAUTHORIZED),
        (AuthLevel::User, StatusCode::FORBIDDEN),
    ] {
        let mut answers = Vec::new();
        for (request, _) in &cases {
            let resp =
                post_json_as(state.clone(), level, "/admin/write-page", request.clone()).await;
            assert_eq!(resp.status(), refused, "{level:?} {request}");
            answers.push(body_json(resp).await);
        }
        assert!(
            answers.iter().all(|answer| *answer == answers[0]),
            "{level:?}: {answers:?}"
        );
        assert_eq!(footprint(&state).await, before, "{level:?}");
    }
    // Control: each case means something different to root.
    for (request, expected) in cases {
        let resp = post_json_as(
            state.clone(),
            AuthLevel::Root,
            "/admin/write-page",
            request.clone(),
        )
        .await;
        assert_eq!(resp.status(), expected, "{request}");
    }
}

/// The two paths store the same page: only the precondition differs.
#[tokio::test]
async fn write_page_conditional_and_plain_writes_store_the_same_page() {
    use ai_memory_core::{ActorContext, AuthLevel, NewUser, UserRole};
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    // Seeded first: once a user exists, the route needs a root caller.
    seed(&state, ("default", "plain"), "notes/a.md", "before").await;
    let conditional = seed(&state, ("default", "conditional"), "notes/a.md", "before").await;
    let author = state
        .writer
        .create_human_user(
            NewUser {
                username: "alice".into(),
                name: None,
                email: None,
            },
            UserRole::Root,
            None,
            false,
        )
        .await
        .unwrap();

    // Without the time of each write: the two may fall in different seconds.
    let mut stored_pages = Vec::new();
    for (project, expected) in [("plain", None), ("conditional", Some(conditional))] {
        let mut request = json!({
            "workspace": "default", "project": project, "path": "notes/a.md",
            "body": REVIEWED_NOTE, "title": "Given title", "kind": "gotcha",
            "tags": ["one", "two"], "tier": "procedural", "pinned": true,
            "entities": ["SQLite"], "abstract": "Short.",
            "allow_text": ["credential = keychain"],
        });
        if let Some(id) = expected {
            request["expected_page_id"] = json!(id);
        }
        let mut request = Request::builder()
            .method("POST")
            .uri("/admin/write-page")
            .header("content-type", "application/json")
            .body(Body::from(serde_json::to_vec(&request).unwrap()))
            .unwrap();
        request.extensions_mut().insert(AuthLevel::Root);
        request.extensions_mut().insert(author);
        request.extensions_mut().insert(ActorContext {
            user: Some("alice".into()),
            ..Default::default()
        });
        let resp = admin_router(state.clone()).oneshot(request).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let answer = body_json(resp).await;
        assert_eq!(
            answer["kept_redactions"],
            json!([{"kind": "auth_header", "count": 1}])
        );
        let checkpoint = state.wiki.git().recent_checkpoints(1).unwrap()[0]
            .summary
            .replace(project, "PROJECT");
        let name = project.to_owned();
        let row = state
            .reader
            .with_conn(move |conn| {
                Ok(conn.query_row(
                    "SELECT g.title || '|' || g.tier || '|' || g.pinned || '|' || g.body || '|' \
                       || json_remove(g.frontmatter_json, '$.generated.at') || '|' || hex(g.author_id) || '|' || g.trust_class \
                     FROM pages g JOIN projects p ON p.id = g.project_id \
                     WHERE p.name = ?1 AND g.is_latest = 1",
                    [name],
                    |row| row.get::<_, String>(0),
                )?)
            })
            .await
            .unwrap();
        stored_pages.push((row, checkpoint));
    }
    assert_eq!(stored_pages[0], stored_pages[1]);
    let row = &stored_pages[1].0;
    for expected in [
        "Given title|procedural|1|",
        "git credential = keychain helper",
        "\"gotcha\"",
        "\"last_modified_by\"",
        "operator_authored",
    ] {
        assert!(row.contains(expected), "{expected}: {row}");
    }
}

/// A project the server knows, with no page and so no manifest on disk yet.
async fn empty_project(
    state: &AdminState,
) -> (ai_memory_core::WorkspaceId, ai_memory_core::ProjectId) {
    let workspace = state
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let project = state
        .writer
        .get_or_create_project(workspace, "empty", None)
        .await
        .unwrap();
    (workspace, project)
}

#[tokio::test]
async fn write_page_conflict_in_a_project_without_pages_writes_no_manifest() {
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let id = seed(&state, SCRATCH, "notes/a.md", "one").await;
    let (workspace, project) = empty_project(&state).await;
    let empty = ("default", "empty");
    let before = footprint(&state).await;
    let stale = json!({"expected_page_id": id});
    let (status, body) = write_with(&state, empty, "notes/a.md", "x", stale).await;
    assert_precondition_failed(status, &body);
    assert_eq!(footprint(&state).await, before);

    // Control: an accepted write brings the manifest with it.
    let create = json!({"create_only": true});
    let (status, body) = write_with(&state, empty, "notes/a.md", "x", create).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let manifest = state.wiki.project_root(workspace, project).join("_meta.md");
    let manifest = std::fs::read_to_string(manifest).unwrap();
    assert!(manifest.contains("project: empty"), "{manifest}");
}

/// Two first saves into one new project, both past the scope lookup.
#[tokio::test]
async fn write_page_two_first_writes_leave_one_manifest() {
    let tmp = TempDir::new().unwrap();
    let mut state = make_state(&tmp).await;
    empty_project(&state).await;
    let (entered, release) = pausing_webhook(&mut state, 3).await;
    let empty = ("default", "empty");
    let create = json!({"create_only": true});
    let (left, right, ()) = tokio::join!(
        write_with(&state, empty, "notes/a.md", "PAUSE a", create.clone()),
        write_with(&state, empty, "notes/b.md", "PAUSE b", create.clone()),
        async {
            entered.wait().await;
            release.wait().await;
        }
    );
    assert_eq!(left.0, StatusCode::OK, "{}", left.1);
    assert_eq!(right.0, StatusCode::OK, "{}", right.1);
    let files = footprint(&state).await.files;
    let manifests: Vec<&String> = files
        .iter()
        .filter(|(name, text)| name.ends_with("_meta.md") && text.contains("project: empty"))
        .map(|(name, _)| name)
        .collect();
    assert_eq!(manifests.len(), 1, "{files:?}");
}

/// The MCP write, batch and delete tools share the wiki functions.
#[tokio::test]
async fn mcp_conflicts_in_a_project_without_pages_change_nothing_on_disk() {
    use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
    use rmcp::transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService,
    };
    let tmp = TempDir::new().unwrap();
    let state = make_state(&tmp).await;
    let id = seed(&state, SCRATCH, "notes/a.md", "one").await;
    let (workspace, project) = empty_project(&state).await;
    let server = ai_memory_mcp::AiMemoryServer::new(
        state.reader.clone(),
        state.writer.clone(),
        workspace,
        project,
    )
    .with_wiki(state.wiki.clone());
    let service = StreamableHttpService::new(
        move || Ok(server.clone()),
        LocalSessionManager::default().into(),
        StreamableHttpServerConfig::default()
            .with_legacy_session_mode(false)
            .with_json_response(true),
    );
    let router = axum::Router::new().nest_service("/mcp", service);
    let before = footprint(&state).await;

    let page = json!({"path": "notes/a.md", "body": "x", "expected_page_id": id});
    for (tool, mut arguments) in [
        ("memory_write_page", page.clone()),
        ("memory_write_pages_batch", json!({"pages": [page]})),
        (
            "memory_delete_page",
            json!({"path": "notes/a.md", "expected_page_id": id}),
        ),
    ] {
        arguments["workspace"] = json!("default");
        arguments["project"] = json!("empty");
        let call = json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        });
        let request = Request::builder()
            .method("POST")
            .uri("/mcp")
            .header("host", "localhost")
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .body(Body::from(call.to_string()))
            .unwrap();
        let answer = body_json(router.clone().oneshot(request).await.unwrap()).await;
        assert_eq!(
            answer["error"]["data"]["reason"], "precondition_failed",
            "{tool}: {answer}"
        );
        assert_eq!(footprint(&state).await, before, "{tool}");
    }
}
