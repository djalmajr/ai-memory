//! `/api/v1/assistant/notices/distinct-projects` behind the real sign-in: who
//! may decide, what is refused, and what the decision does to the notice.

use std::sync::Arc;

use ai_memory_core::{ActorContext, NewUser, ProjectId, UserRole};
use ai_memory_llm::LlmProvider;
use ai_memory_mcp::auth::AuthState;
use ai_memory_mcp::require_dual_auth;
use ai_memory_store::distinct_projects::DistinctProjects;
use ai_memory_store::{AccessMode, AuditEvent, AuditLogFilter, GrantLevel, Store};
use ai_memory_wiki::Wiki;
use axum::Router;
use axum::body::Body;
use axum::http::Request;
use rusqlite::{Connection, params};
use serde_json::{Value, json};
use tempfile::TempDir;
use tower::ServiceExt as _;

use super::assistant::{FakeLlm, Harness, ROOT_BEARER, answer, harness, tool};
use super::assistant_cases::{As, api_key, auth_of, request};
use crate::{
    AssistantInputs, NoticeSettings, Recall, WebMountSpec, api_cors_mw,
    split_web_routers_with_assistant,
};

const ROUTE: &str = "/api/v1/assistant/notices/distinct-projects";
const NOTICES: &str = "/api/v1/assistant/notices";

fn split(
    store: &Store,
    wiki: &Wiki,
    data: &std::path::Path,
    llm: Option<Arc<FakeLlm>>,
    cors_origins: &[String],
) -> crate::SplitWebRouters {
    let spec = WebMountSpec {
        enable_api: true,
        web_ui_dir: None,
        cors_origins,
        web_slug: "/web",
        base_href: "/web/",
        base_path: "",
        trusted_proxy_identity: false,
        recall: Recall::default(),
        runtime: None,
        health: None,
        llm: llm.map(|llm| llm as Arc<dyn LlmProvider>),
    };
    let inputs = AssistantInputs {
        // The disk of the machine that runs the tests is not part of them.
        notices: NoticeSettings {
            min_free_disk_percent: 0,
            warn_free_disk_bytes: u64::MAX,
            min_free_disk_bytes: 0,
            ..NoticeSettings::default()
        },
        distinct_projects: Some(DistinctProjects::new(data, store.writer.clone())),
        ..AssistantInputs::default()
    };
    let (reader, wiki) = (store.reader.clone(), wiki.clone());
    split_web_routers_with_assistant(true, reader, wiki, None, inputs, spec).unwrap()
}

fn server(h: &Harness, llm: Option<Arc<FakeLlm>>) -> Router {
    let split = split(&h.store, &h.wiki, h.data_dir(), llm, &[]);
    split.protected.layer(axum::middleware::from_fn_with_state(
        auth_of(h),
        require_dual_auth,
    ))
}

async fn send(router: &Router, method: &str, who: As<'_>, body: &Value) -> (u16, Value) {
    let body = Body::from(body.to_string());
    answered(router, request(method, ROUTE, who, body)).await
}

async fn answered(router: &Router, request: Request<Body>) -> (u16, Value) {
    let response = router.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await;
    let bytes = bytes.unwrap();
    let text = String::from_utf8_lossy(&bytes).into_owned();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(json!(text)),
    )
}

/// The notices about names, and how many notices there are in all.
async fn told(router: &Router, who: As<'_>) -> (Vec<Value>, usize) {
    let (status, body) = answered(router, request("GET", NOTICES, who, Body::empty())).await;
    assert_eq!(status, 200, "{body}");
    let all = body["notices"].as_array().unwrap().clone();
    let count = all.len();
    let names = all.into_iter();
    let names = names.filter(|one| one["kind"] == "shared_project_name");
    (names.collect(), count)
}

async fn names(router: &Router, who: As<'_>) -> Vec<Value> {
    told(router, who).await.0
}

/// Projects that answer to the name `api`.
async fn namesakes<const N: usize>(h: &Harness) -> [ProjectId; N] {
    let mut made = Vec::new();
    for n in 0..N {
        let name = format!("api-{n}");
        let made_one = h.store.writer.get_or_create_project(h.ws, name, None);
        let id = made_one.await.unwrap();
        answers_to(h, id, "api");
        made.push(id);
    }
    made.try_into().unwrap()
}

fn answers_to(h: &Harness, id: ProjectId, name: &str) {
    let db = Connection::open(h.store.db_path()).unwrap();
    db.busy_timeout(std::time::Duration::from_secs(5)).unwrap();
    let update = "UPDATE projects SET legacy_name = ?1 WHERE id = ?2";
    db.execute(update, params![name, id.as_bytes()]).unwrap();
}

fn about(h: &Harness, projects: &[ProjectId]) -> Value {
    json!({"workspace_id": h.ws, "project_ids": projects})
}

async fn audit(h: &Harness) -> Vec<AuditEvent> {
    let filter = AuditLogFilter::default();
    let rows = h.store.reader.list_audit_events(filter).await.unwrap();
    rows.into_iter()
        .filter(|row| row.op.ends_with("distinct_projects"))
        .collect()
}

#[tokio::test]
async fn the_notice_goes_with_the_decision_and_comes_back_without_it() {
    let h = harness(vec![], false).await;
    let router = server(&h, None);
    let root = As::Person(&h.root);
    let [a, b] = namesakes(&h).await;
    let notice = names(&router, root).await.remove(0);
    assert_eq!(notice["params"]["projects"], json!(["api-0", "api-1"]));
    assert_eq!(notice["params"]["project_ids"], json!([a, b]));
    // What the notice has is what the request takes.
    let body = json!({"workspace_id": h.ws, "project_ids": notice["params"]["project_ids"]});
    let (_, count) = told(&router, root).await;

    // The clock does not move: what was measured is still kept.
    assert_eq!(
        send(&router, "POST", root, &body).await,
        (200, json!({"changed": 1}))
    );
    assert_eq!(told(&router, root).await, (vec![], count - 1));
    assert_eq!(names(&router, As::Person(&h.alice)).await, [] as [Value; 0]);
    assert_eq!(
        send(&router, "POST", root, &body).await,
        (200, json!({"changed": 0}))
    );

    // Neither project is called now what it was then.
    let writer = &h.store.writer;
    let renamed = writer.rename_project(h.ws, a, "first", None).await;
    renamed.unwrap();
    answers_to(&h, a, "other");
    answers_to(&h, b, "other");
    assert_eq!(names(&server(&h, None), root).await, [] as [Value; 0]);
    let (status, listed) = send(&router, "GET", root, &Value::Null).await;
    assert_eq!(status, 200);
    let decision = &listed["decisions"][0];
    assert_eq!(decision["project_ids"], json!([a, b]));
    assert_eq!(decision["projects"], json!(["first", "api-1"]));
    assert_eq!(decision["workspace"], "default");
    assert_eq!(decision["workspace_id"], json!(h.ws));
    assert_eq!(decision["decided_by"], "root");
    let at: jiff::Timestamp = decision["decided_at"].as_str().unwrap().parse().unwrap();
    assert!(jiff::Timestamp::now().duration_since(at).as_secs() < 60);

    assert_eq!(
        send(&router, "DELETE", root, &body).await,
        (200, json!({"changed": 1}))
    );
    assert_eq!(names(&server(&h, None), root).await.len(), 1);
    let (_, listed) = send(&router, "GET", root, &Value::Null).await;
    assert_eq!(listed, json!({"decisions": []}));
    let audit = audit(&h).await;
    let ops: Vec<&str> = audit.iter().map(|row| row.op.as_str()).collect();
    assert_eq!(ops, ["unmark_distinct_projects", "mark_distinct_projects"]);
    assert!(
        audit
            .iter()
            .all(|row| row.author_username.as_deref() == Some("root"))
    );
}

#[tokio::test]
async fn undoing_brings_the_notice_back_from_what_was_already_measured() {
    let h = harness(vec![], false).await;
    let router = server(&h, None);
    let root = As::Person(&h.root);
    let pair: [ProjectId; 2] = namesakes(&h).await;
    let body = about(&h, &pair);
    send(&router, "POST", root, &body).await;
    assert_eq!(names(&router, root).await, [] as [Value; 0]);
    send(&router, "DELETE", root, &body).await;
    assert_eq!(names(&router, root).await.len(), 1);
}

#[tokio::test]
async fn one_pair_of_three_is_not_enough_and_a_third_project_brings_it_back() {
    let h = harness(vec![], false).await;
    let root = As::Person(&h.root);
    let [a, b, c] = namesakes(&h).await;
    let router = server(&h, None);
    for (pair, left) in [([a, b], 1), ([b, c], 1), ([c, a], 0)] {
        assert_eq!(send(&router, "POST", root, &about(&h, &pair)).await.0, 200);
        assert_eq!(names(&router, root).await.len(), left, "{pair:?}");
    }
    let made = h.store.writer.get_or_create_project(h.ws, "new", None);
    let d = made.await.unwrap();
    answers_to(&h, d, "api");
    let notice = names(&server(&h, None), root).await.remove(0);
    assert_eq!(notice["params"]["project_ids"], json!([a, b, c, d]));
    assert_eq!(notice["count"], 4);
}

#[tokio::test]
async fn what_counts_is_every_pair_the_person_sees() {
    let h = harness(vec![], false).await;
    let [a, b, c] = namesakes(&h).await;
    let restricted = AccessMode::Restricted;
    h.store.writer.set_access_mode(c, restricted).await.unwrap();
    let router = server(&h, None);
    let (root, alice) = (As::Person(&h.root), As::Person(&h.alice));
    assert_eq!(names(&router, alice).await[0]["count"], 2);
    send(&router, "POST", root, &about(&h, &[a, b])).await;
    assert_eq!(names(&router, alice).await, [] as [Value; 0]);
    assert_eq!(names(&router, root).await[0]["count"], 3);
}

/// The one refusal of `/admin/merge-project`, before the request is even read.
#[tokio::test]
async fn only_who_may_merge_decides_or_reads_the_decisions() {
    let h = harness(vec![], false).await;
    let pair: [ProjectId; 2] = namesakes(&h).await;
    for id in pair {
        let writer = &h.store.writer;
        writer
            .grant_memory(h.alice_id, id, GrantLevel::Write, None)
            .await
            .unwrap();
    }
    let router = server(&h, None);
    let key = api_key(&h, h.alice_id).await;
    // A person's key never opens an admin route, also an administrator's.
    let admin = NewUser {
        username: "second".into(),
        name: None,
        email: None,
    };
    let writer = &h.store.writer;
    let admin = writer
        .create_human_user(admin, UserRole::Root, None, false)
        .await
        .unwrap();
    let admins_key = api_key(&h, admin).await;
    let body = about(&h, &pair);
    for who in [
        As::Person(&h.alice),
        As::Key(&key),
        As::Key(&admins_key),
        As::Proxy("ci-bot"),
    ] {
        for method in ["GET", "POST", "DELETE"] {
            let (status, said) = send(&router, method, who, &body).await;
            assert_eq!(status, 403, "{method}: {said}");
            assert_eq!(said, send(&router, method, who, &json!("bad")).await.1);
        }
    }
    assert!(!h.data_dir().join("decisions").exists());
    assert_eq!(audit(&h).await.len(), 0);

    for method in ["POST", "DELETE"] {
        let (status, _) = send(&router, method, As::Forged(&h.root), &body).await;
        assert_eq!(status, 403, "without CSRF: {method}");
        assert_eq!(send(&router, method, As::Nobody, &body).await.0, 401);
        assert_eq!(send(&router, method, As::Key("wrong"), &body).await.0, 401);
    }
    assert!(!h.data_dir().join("decisions").exists());

    // The controls: an administrator in the browser, and the root bearer.
    for (who, name) in [
        (As::Key(ROOT_BEARER), "root"),
        (As::Person(&h.root), "root"),
    ] {
        assert_eq!(send(&router, "POST", who, &body).await.0, 200, "{name}");
        let (_, listed) = send(&router, "GET", who, &Value::Null).await;
        assert_eq!(listed["decisions"][0]["decided_by"], name);
        assert_eq!(
            send(&router, "DELETE", who, &body).await.1,
            json!({"changed": 1})
        );
    }
    assert_eq!(audit(&h).await.len(), 4);
}

/// With nobody to tell apart, whoever reaches the server decides, as they may
/// merge.
#[tokio::test]
async fn a_server_without_sign_in_lets_its_only_person_decide() {
    let tmp = TempDir::new().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let wiki = Wiki::new(tmp.path(), store.writer.clone()).unwrap();
    let ws = store.writer.get_or_create_workspace("w").await.unwrap();
    let mut ids = Vec::new();
    for name in ["a", "b"] {
        let made = store.writer.get_or_create_project(ws, name, None).await;
        ids.push(made.unwrap());
    }
    let auth = Arc::new(AuthState::new(None).with_root_actor(ActorContext::anonymous()));
    let router = split(&store, &wiki, tmp.path(), None, &[]).protected.layer(
        axum::middleware::from_fn_with_state(auth, require_dual_auth),
    );
    let body = json!({"workspace_id": ws, "project_ids": ids});
    let (status, said) = send(&router, "POST", As::Nobody, &body).await;
    assert_eq!((status, said), (200, json!({"changed": 1})));
    let (_, listed) = send(&router, "GET", As::Nobody, &Value::Null).await;
    assert_eq!(listed["decisions"][0]["decided_by"], Value::Null);
}

#[tokio::test]
async fn what_is_not_a_list_of_projects_of_one_workspace_is_refused() {
    let h = harness(vec![], false).await;
    let router = server(&h, None);
    let root = As::Person(&h.root);
    let projects: [ProjectId; 11] = namesakes(&h).await;
    let [a, b] = [projects[0], projects[1]];
    let writer = &h.store.writer;
    let elsewhere = writer.get_or_create_workspace("elsewhere").await.unwrap();
    let foreign = writer.get_or_create_project(elsewhere, "api", None).await;
    let foreign = foreign.unwrap();
    let global = writer.get_or_create_project(h.ws, "_global", None).await;
    let global = global.unwrap();
    let private = format!("_profile.{}", h.alice_id);
    let private = writer.get_or_create_project(h.ws, private, None).await;
    let private = private.unwrap();
    let with = |ids: Value| json!({"workspace_id": h.ws, "project_ids": ids});
    let not_found = json!({"error": "project not found"});
    for method in ["POST", "DELETE"] {
        for bad in [
            with(json!([])),
            with(json!([a])),
            with(json!(projects)),
            with(json!([a, a])),
            with(json!([a, b, a.to_string().to_uppercase()])),
            with(json!([a, "api-1"])),
            with(json!([a, 7])),
            with(json!("api")),
            with(json!([a, foreign])),
            json!({"workspace_id": elsewhere, "project_ids": [a, b]}),
            json!({"workspace_id": "default", "project_ids": [a, b]}),
            json!({"project_ids": [a, b]}),
            Value::Null,
        ] {
            let (status, said) = send(&router, method, root, &bad).await;
            assert_eq!(status, 400, "{method} {bad}: {said}");
            assert!(said["error"].is_string(), "{said}");
        }
        for hidden in [ProjectId::new(), global, private] {
            let (status, said) = send(&router, method, root, &with(json!([a, hidden]))).await;
            assert_eq!((status, &said), (404, &not_found), "{method} {hidden}");
        }
    }
    assert!(!h.data_dir().join("decisions").exists());
    let ten = with(json!(projects[..10]));
    let said = send(&router, "POST", root, &ten).await;
    assert_eq!(said, (200, json!({"changed": 45})));
}

#[tokio::test]
async fn a_file_that_cannot_be_used_answers_503_and_the_notice_stays() {
    let h = harness(vec![], false).await;
    let router = server(&h, None);
    let root = As::Person(&h.root);
    let pair: [ProjectId; 2] = namesakes(&h).await;
    let body = about(&h, &pair);
    send(&router, "POST", root, &body).await;
    let file = h.data_dir().join("decisions/distinct-projects.json");
    std::fs::write(&file, b"{broken").unwrap();
    for method in ["GET", "POST", "DELETE"] {
        let (status, said) = send(&router, method, root, &body).await;
        assert_eq!((status, &said["code"]), (503, &json!("unavailable")));
        // Where the server keeps its files is not told.
        assert!(!said.to_string().contains("decisions/"), "{said}");
    }
    assert_eq!(names(&router, root).await.len(), 1);
    assert_eq!(std::fs::read(&file).unwrap(), b"{broken");
}

#[tokio::test]
async fn the_assistant_knows_nothing_of_a_notice_decided_on() {
    let h = harness(vec![], false).await;
    let pair: [ProjectId; 2] = namesakes(&h).await;
    let asked = async |router: &Router, fake: &FakeLlm| {
        let turn = json!({"messages": [{"role": "user", "text": "anything wrong?"}]});
        let root = As::Person(&h.root);
        let turn = Body::from(turn.to_string());
        let turn = request("POST", "/api/v1/assistant/turn", root, turn);
        assert_eq!(answered(router, turn).await.0, 200);
        let sent = fake.recorded_requests();
        let messages = sent.iter().flat_map(|one| &one.messages);
        messages
            .filter(|one| one.content.contains("tool=\"notices\""))
            .any(|one| one.content.contains("leads to 2 projects"))
    };
    let script = || FakeLlm::new(vec![tool("notices", json!({})), answer("done", vec![])]);
    let fake = script();
    let router = server(&h, Some(Arc::clone(&fake)));
    assert!(asked(&router, &fake).await);
    let body = about(&h, &pair);
    send(&router, "POST", As::Person(&h.root), &body).await;
    let fake = script();
    assert!(!asked(&server(&h, Some(Arc::clone(&fake))), &fake).await);
    let sent = fake.recorded_requests();
    let told = sent.iter().flat_map(|one| &one.messages);
    let mut told = told.filter(|one| one.content.contains("tool=\"notices\""));
    assert!(told.next().is_some(), "the tool answered");
}

/// The operator lets `ALLOWED` read the API. Deciding is an admin write, and
/// `/admin` takes none from another origin.
#[tokio::test]
async fn a_page_of_another_origin_decides_nothing_even_signed_in() {
    const ALLOWED: &str = "https://app.example.com";
    const OWN: &str = "http://127.0.0.1:49374";
    let h = harness(vec![], false).await;
    let pair: [ProjectId; 2] = namesakes(&h).await;
    let body = about(&h, &pair);
    let split = split(&h.store, &h.wiki, h.data_dir(), None, &[ALLOWED.to_owned()]);
    let auth = axum::middleware::from_fn_with_state(auth_of(&h), require_dual_auth);
    let cors = axum::middleware::from_fn_with_state(split.api_cors.unwrap(), api_cors_mw);
    let router = split.protected.layer(auth).layer(cors);
    let from = async |method: &str, who: As<'_>, headers: &[(&'static str, &str)]| {
        let mut sent = request(method, ROUTE, who, Body::from(body.to_string()));
        sent.headers_mut()
            .insert("host", "127.0.0.1:49374".parse().unwrap());
        for (name, value) in headers {
            sent.headers_mut().insert(*name, value.parse().unwrap());
        }
        answered(&router, sent).await
    };
    let refused = (403, json!("browser request refused\n"));
    for who in [As::Person(&h.root), As::Key(ROOT_BEARER)] {
        for foreign in [
            &[("origin", ALLOWED), ("sec-fetch-site", "cross-site")][..],
            &[
                ("origin", "https://other.example"),
                ("sec-fetch-site", "cross-site"),
            ],
            &[
                ("origin", "http://127.0.0.1:5000"),
                ("sec-fetch-site", "same-site"),
            ],
            // A browser too old to say more.
            &[("origin", ALLOWED)],
            &[("origin", "null")],
            // A form of the server's own page.
            &[
                ("sec-fetch-site", "same-origin"),
                ("sec-fetch-dest", "document"),
            ],
        ] {
            assert_eq!(from("POST", who, foreign).await, refused, "{foreign:?}");
            // Reading is as on the routes beside it.
            assert_eq!(from("GET", who, foreign).await.0, 200, "{foreign:?}");
        }
        assert!(!h.data_dir().join("decisions").exists());
        let own = [
            ("origin", OWN),
            ("sec-fetch-site", "same-origin"),
            ("sec-fetch-dest", "empty"),
        ];
        let changed = (200, json!({"changed": 1}));
        assert_eq!(from("POST", who, &own).await, changed);
        let foreign = [("origin", ALLOWED), ("sec-fetch-site", "cross-site")];
        assert_eq!(from("DELETE", who, &foreign).await, refused);
        assert_eq!(from("DELETE", who, &[("origin", ALLOWED)]).await, refused);
        let kept = from("GET", who, &own).await.1;
        assert_eq!(kept["decisions"].as_array().unwrap().len(), 1);
        assert_eq!(from("DELETE", who, &[("origin", OWN)]).await, changed);
        std::fs::remove_dir_all(h.data_dir().join("decisions")).unwrap();
    }
    // Without a right to be there, the sign-in still answers first.
    let foreign = [("origin", ALLOWED), ("sec-fetch-site", "cross-site")];
    assert_eq!(from("POST", As::Nobody, &foreign).await.0, 401);

    let preflight = Request::builder()
        .method("OPTIONS")
        .uri(ROUTE)
        .header("origin", ALLOWED)
        .header("access-control-request-method", "DELETE")
        .body(Body::empty())
        .unwrap();
    let response = router.clone().oneshot(preflight).await.unwrap();
    let methods = &response.headers()["access-control-allow-methods"];
    assert_eq!(methods, "GET,POST,OPTIONS");
}
