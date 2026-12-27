//! The turns of the assistant that go wrong: which ones are kept, what of them,
//! who reads them and when their text leaves the file.
//!
//! Every turn goes through the router of production, behind the real sign-in,
//! with a scripted model. Time is moved by changing the file under the server.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ai_memory_core::{ActorContext, ApiCredentialId, NewUser, Sanitizer, UserId, UserRole};
use ai_memory_llm::LlmProvider;
use ai_memory_mcp::auth::AuthState;
use ai_memory_mcp::human_auth::{HumanAuthRuntime, LoginLimiter};
use ai_memory_mcp::require_dual_auth;
use ai_memory_store::TokenPepper;
use ai_memory_store::assistant_cases::{AssistantCases, CASE_MAX_BYTES, CaseSettings};
use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use rusqlite::Connection;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::assistant::{
    FakeLlm, Harness, PROXY_BEARER, ROOT_BEARER, Session, TOPIC, answer, call, harness, parse_sse,
    seed_page, tool,
};
use crate::{AssistantInputs, Recall, WebMountSpec, split_web_routers_with_assistant};

pub(super) const ROUTE: &str = "/api/v1/assistant/cases";
pub(super) const ASKED: &str = "wherever is the QUESTIONMARKER kept";
/// Not a real key: it only has the shape of one.
pub(super) const PLANTED: &str = "sk-PLANTEDPERSONSECRET0123456789";
pub(super) const PAGE_TEXT: &str = "stores its needle in";
const DAY_US: i64 = 24 * 60 * 60 * 1_000_000;

pub(super) fn kept() -> CaseSettings {
    CaseSettings {
        enabled: true,
        // No test is slow unless it means to be.
        slow_ms: 3_600_000,
        ..CaseSettings::default()
    }
}

pub(super) struct Server {
    pub(super) h: Harness,
    pub(super) llm: Arc<FakeLlm>,
    pub(super) cases: Arc<AssistantCases>,
    pub(super) router: Router,
}

/// A server that keeps cases, over the people and pages of the assistant's
/// harness. People can also sign in with an API key.
pub(super) async fn server(script: Vec<Value>, settings: CaseSettings) -> Server {
    let h = harness(Vec::new(), false).await;
    let llm = FakeLlm::new(script);
    let cases = AssistantCases::open(h.data_dir(), settings, Sanitizer::builtin());
    let cases = Arc::new(cases.unwrap().unwrap());
    let router = mount(&h, &llm, Some(Arc::clone(&cases)));
    Server {
        h,
        llm,
        cases,
        router,
    }
}

pub(super) fn mount(h: &Harness, llm: &Arc<FakeLlm>, cases: Option<Arc<AssistantCases>>) -> Router {
    let spec = WebMountSpec {
        enable_api: true,
        web_ui_dir: None,
        cors_origins: &[],
        web_slug: "/web",
        base_href: "/web/",
        base_path: "",
        trusted_proxy_identity: true,
        recall: Recall::default(),
        runtime: None,
        health: None,
        llm: Some(Arc::clone(llm) as Arc<dyn LlmProvider>),
    };
    let inputs = AssistantInputs {
        images: true,
        cases,
        ..AssistantInputs::default()
    };
    let reader = h.store.reader.clone();
    let split =
        split_web_routers_with_assistant(true, reader, h.wiki.clone(), None, inputs, spec).unwrap();
    split.protected.layer(axum::middleware::from_fn_with_state(
        auth_of(h),
        require_dual_auth,
    ))
}

/// The sign-in of a server with people, keys and an identity proxy.
pub(super) fn auth_of(h: &Harness) -> Arc<AuthState> {
    let (reader, writer) = (h.store.reader.clone(), h.store.writer.clone());
    let auth = AuthState::new(Some(ROOT_BEARER.into()))
        .with_root_actor(ActorContext {
            user: Some("root".into()),
            ..ActorContext::default()
        })
        .with_trusted_proxy_bearer(PROXY_BEARER)
        .with_multiuser(pepper(), reader.clone(), writer.clone())
        .with_human(HumanAuthRuntime {
            reader: reader.clone(),
            writer,
            recovery_token_hash: None,
            root_username: "root".into(),
            root_name: None,
            root_email: None,
            reserved_passwords: vec![ROOT_BEARER.into()],
            trusted_proxy_cidrs: Vec::new(),
            limiter: Arc::new(LoginLimiter::default()),
        });
    Arc::new(auth)
}

fn pepper() -> TokenPepper {
    TokenPepper::new("test-pepper-cases")
}

pub(super) async fn api_key(h: &Harness, user: UserId) -> String {
    let key = ai_memory_store::generate_api_key().unwrap();
    let hash = ai_memory_store::hash_token(&key, &pepper());
    let id = ApiCredentialId::new();
    let writer = &h.store.writer;
    writer
        .create_api_credential(id, user, "key".into(), hash, None)
        .await
        .unwrap();
    key
}

/// How a request signs in.
#[derive(Clone, Copy)]
pub(super) enum As<'a> {
    Person(&'a Session),
    /// A session without its CSRF header.
    Forged(&'a Session),
    Key(&'a str),
    /// A person the identity proxy names.
    Proxy(&'a str),
    Nobody,
}

pub(super) fn request(method: &str, uri: &str, who: As<'_>, body: Body) -> Request<Body> {
    use ai_memory_mcp::human_auth::{CSRF_COOKIE, CSRF_HEADER, SESSION_COOKIE};
    let mut builder = Request::builder()
        .method(method)
        .uri(uri)
        .header(header::CONTENT_TYPE, "application/json");
    match who {
        As::Person(session) | As::Forged(session) => {
            let cookies = format!(
                "{SESSION_COOKIE}={}; {CSRF_COOKIE}={}",
                session.session, session.csrf
            );
            builder = builder.header(header::COOKIE, cookies);
            if matches!(who, As::Person(_)) {
                builder = builder.header(CSRF_HEADER, &session.csrf);
            }
        }
        As::Key(key) => builder = builder.header(header::AUTHORIZATION, format!("Bearer {key}")),
        As::Proxy(name) => {
            builder = builder
                .header(header::AUTHORIZATION, format!("Bearer {PROXY_BEARER}"))
                .header("x-memory-actor-user", name);
        }
        As::Nobody => {}
    }
    builder.body(body).unwrap()
}

pub(super) async fn send(
    router: &Router,
    method: &str,
    uri: &str,
    who: As<'_>,
    body: Body,
) -> (u16, String) {
    let request = request(method, uri, who, body);
    let response = router.clone().oneshot(request).await.unwrap();
    let status = response.status().as_u16();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX);
    (
        status,
        String::from_utf8(bytes.await.unwrap().into()).unwrap(),
    )
}

pub(super) async fn get(router: &Router, uri: &str, who: As<'_>) -> (u16, Value) {
    let (status, text) = send(router, "GET", uri, who, Body::empty()).await;
    (status, serde_json::from_str(&text).unwrap())
}

pub(super) fn asking(messages: Value) -> Body {
    let scope = json!({"workspace": "default", "project": "scratch"});
    Body::from(json!({"messages": messages, "scope": scope}).to_string())
}

pub(super) fn asked() -> Body {
    asking(json!([{"role": "user", "text": ASKED}]))
}

/// One turn, whole. Its events.
pub(super) async fn ask(s: &Server, who: As<'_>, body: Body) -> Vec<(String, Option<Value>)> {
    let (status, text) = send(&s.router, "POST", "/api/v1/assistant/turn", who, body).await;
    assert_eq!(status, 200, "{text}");
    let events = parse_sse(&text);
    assert_eq!(events.last().unwrap().0, "done", "{text}");
    events
}

/// The list as an administrator has it, once it has `count` cases: they are
/// written after the turn.
pub(super) async fn listed(s: &Server, count: usize) -> Vec<Value> {
    for _ in 0..250 {
        let (status, body) = get(&s.router, ROUTE, As::Person(&s.h.root)).await;
        assert_eq!(status, 200, "{body}");
        let cases = body["cases"].as_array().unwrap();
        if cases.len() >= count {
            assert_eq!(cases.len(), count, "{body}");
            return cases.clone();
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the case was not recorded");
}

/// The only case there is, whole.
pub(super) async fn the_case(s: &Server) -> Value {
    let id = id_of(&listed(s, 1).await[0]);
    let (status, body) = get(&s.router, &format!("{ROUTE}/{id}"), As::Person(&s.h.root)).await;
    assert_eq!(status, 200, "{body}");
    body
}

/// Nothing so far was a case: one that is comes after, and is the only one.
async fn nothing_kept(s: &Server) {
    tokio::time::sleep(Duration::from_millis(150)).await;
    s.llm.script(vec![json!("down")]);
    ask(
        s,
        As::Person(&s.h.walt),
        asking(json!([{"role": "user", "text": "last"}])),
    )
    .await;
    assert_eq!(the_case(s).await["case"]["question"]["text"], "last");
}

pub(super) fn id_of(case: &Value) -> String {
    case["id"].as_str().unwrap().to_owned()
}

pub(super) fn file(s: &Server) -> PathBuf {
    AssistantCases::path(s.h.data_dir())
}

/// Whether some file beside the cases, the cases included, has the text.
pub(super) fn on_disk(s: &Server, text: &str) -> bool {
    let has = |path: &Path| {
        let bytes = std::fs::read(path).unwrap_or_default();
        let mut windows = bytes.windows(text.len());
        windows.any(|window| window == text.as_bytes())
    };
    let folder = std::fs::read_dir(file(s).parent().unwrap()).unwrap();
    folder.into_iter().any(|entry| has(&entry.unwrap().path()))
}

/// Make every case `days` older.
pub(super) fn age(s: &Server, days: i64) {
    let db = Connection::open(file(s)).unwrap();
    db.execute("UPDATE cases SET at_us = at_us - ?1", [days * DAY_US])
        .unwrap();
}

pub(super) fn not_found_script() -> Vec<Value> {
    vec![
        tool("search", json!({"query": "zzyzx"})),
        answer("", vec![]),
    ]
}

pub(super) fn good_script() -> Vec<Value> {
    vec![
        tool("read_page", json!({"path": TOPIC})),
        answer("", vec![&format!("default/scratch/{TOPIC}")]),
    ]
}

/// A step cut at its limit, and then the steps of a turn.
fn cut_then(mut script: Vec<Value>) -> Vec<Value> {
    script.insert(0, json!({"cut": "{\"missing\": [\"HALFASTEP"}));
    script
}

// ---------------------------------------------------------------------------
// Off
// ---------------------------------------------------------------------------

#[tokio::test]
async fn turned_off_it_creates_nothing_and_every_route_says_so() {
    assert!(!CaseSettings::default().enabled);
    let h = harness(Vec::new(), false).await;
    let opened = AssistantCases::open(h.data_dir(), CaseSettings::default(), Sanitizer::builtin());
    assert!(opened.unwrap().is_none());
    let router = mount(&h, &FakeLlm::new(vec![json!("down")]), None);
    let turn = "/api/v1/assistant/turn";
    let (status, text) = send(&router, "POST", turn, As::Person(&h.alice), asked()).await;
    assert_eq!(status, 200);
    assert!(text.contains("provider_error"), "{text}");
    for who in [As::Person(&h.root), As::Person(&h.alice)] {
        for (method, uri) in [
            ("GET", ROUTE.to_owned()),
            ("GET", format!("{ROUTE}/any")),
            ("POST", format!("{ROUTE}/any/analyzed")),
        ] {
            let (status, text) = send(&router, method, &uri, who, Body::empty()).await;
            assert_eq!(status, 503, "{method} {uri}");
            assert!(text.contains("\"code\":\"disabled\""), "{text}");
        }
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(!h.data_dir().join("cases").exists());
}

/// Turned off after it was on, the file takes nothing new and still lets go of
/// what it has.
#[tokio::test]
async fn turned_off_later_it_records_nothing_and_still_deletes() {
    let s = server(vec![json!("down")], kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    listed(&s, 1).await;
    let off = AssistantCases::open(
        s.h.data_dir(),
        CaseSettings::default(),
        Sanitizer::builtin(),
    );
    let off = Arc::new(off.unwrap().unwrap());
    let router = mount(&s.h, &s.llm, Some(Arc::clone(&off)));
    let turn = "/api/v1/assistant/turn";
    send(&router, "POST", turn, As::Person(&s.h.alice), asked()).await;
    tokio::time::sleep(Duration::from_millis(150)).await;
    listed(&s, 1).await;
    age(&s, 31);
    off.sweep(&s.h.store.reader).await.unwrap();
    assert!(!on_disk(&s, "QUESTIONMARKER"));
}

// ---------------------------------------------------------------------------
// Which turns
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_turn_that_ends_in_an_error_is_a_case() {
    let s = server(vec![json!("down")], kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    let case = the_case(&s).await;
    assert_eq!(case["reasons"], json!(["error"]));
    assert_eq!(case["model"], "fake-1");
    assert_eq!(case["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(case["analyzed_at"], Value::Null);
    let text = &case["case"];
    assert_eq!(text["asker"], "alice");
    assert_eq!(text["workspace"], "default");
    assert_eq!(text["project"], "scratch");
    assert_eq!(text["question"]["text"], ASKED);
    assert_eq!(text["error"], "provider_error");
    assert_eq!(text["answer"], Value::Null);
    assert_eq!(text["steps"][0]["kind"], "model");
    assert_eq!(text["steps"][0]["end"], "failed");
    assert_eq!(text["steps"][0]["error_class"], "provider");
}

#[tokio::test]
async fn an_answer_that_breaks_off_is_a_case_with_what_was_written() {
    let s = server(good_script(), kept()).await;
    s.llm
        .set_delta_stream(vec![Ok("HALFANSWER".to_owned()), Err(())]);
    ask(&s, As::Person(&s.h.alice), asked()).await;
    let case = the_case(&s).await;
    assert_eq!(case["reasons"], json!(["error"]));
    let steps = case["case"]["steps"].as_array().unwrap();
    let last = steps.last().unwrap();
    assert_eq!(
        (&last["name"], &last["end"]),
        (&json!("answer"), &json!("failed"))
    );
    assert!(last["written"].as_str().unwrap().contains("HALFANSWER"));
}

#[tokio::test]
async fn a_step_cut_at_its_limit_is_a_case_with_the_cut_text() {
    let s = server(cut_then(good_script()), kept()).await;
    let events = ask(&s, As::Person(&s.h.alice), asked()).await;
    assert!(events.iter().any(|(name, _)| name == "answer"));
    let case = the_case(&s).await;
    assert_eq!(case["reasons"], json!(["step_cut"]));
    assert_eq!(case["case"]["answer"], "done");
    let first = &case["case"]["steps"][0];
    assert_eq!(first["end"], "cut");
    assert!(first["written"].as_str().unwrap().contains("HALFASTEP"));
    let next = &case["case"]["steps"][1];
    assert_eq!(next["end"], "complete");
    assert_eq!(
        (&next["input_tokens"], &next["output_tokens"]),
        (&json!(11), &json!(7))
    );
}

/// A model that takes `wait` for its first step.
async fn ask_slowly(s: &Server, wait: Duration) {
    let (release, gate) = tokio::sync::mpsc::channel(1);
    s.llm.pause_on_call(1, gate);
    let waiting = async {
        // From when the model was called, or a busy machine would shorten it.
        while s.llm.call_count() == 0 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        tokio::time::sleep(wait).await;
        release.send(()).await.unwrap();
    };
    tokio::join!(ask(s, As::Person(&s.h.alice), asked()), waiting);
}

#[tokio::test]
async fn a_turn_over_the_limit_of_time_is_a_case_and_one_under_it_is_not() {
    let settings = CaseSettings {
        slow_ms: 80,
        ..kept()
    };
    let s = server(good_script(), settings).await;
    ask_slowly(&s, Duration::from_millis(120)).await;
    let case = the_case(&s).await;
    assert_eq!(case["reasons"], json!(["slow"]));
    assert!(case["duration_ms"].as_i64().unwrap() >= 120, "{case}");
    assert!(case["model_ms"].as_i64().unwrap() >= 120, "{case}");
    assert!(case["case"]["steps"][0]["duration_ms"].as_i64().unwrap() >= 120);

    let s = server(good_script(), kept()).await;
    ask_slowly(&s, Duration::from_millis(120)).await;
    nothing_kept(&s).await;
}

#[tokio::test]
async fn an_answer_without_what_was_asked_is_a_case() {
    let s = server(not_found_script(), kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    let case = the_case(&s).await;
    assert_eq!(case["reasons"], json!(["not_found"]));
    let steps = case["case"]["steps"].as_array().unwrap();
    let search = steps.iter().find(|step| step["name"] == "search").unwrap();
    assert!(search["arguments"].as_str().unwrap().contains("zzyzx"));
}

async fn end_a_session(s: &Server) {
    let session = ai_memory_core::NewSession {
        occurred_at: None,
        id: ai_memory_core::SessionId::new(),
        workspace_id: s.h.ws,
        project_id: s.h.scratch,
        agent_kind: ai_memory_core::AgentKind::OpenCode,
        cwd: None,
        actor_user: None,
        origin: None,
        lineage: None,
    };
    let id = session.id;
    s.h.store.writer.begin_session(session).await.unwrap();
    s.h.store.writer.end_session(id, None).await.unwrap();
}

/// The prompt asks for `recent` before saying that something was not found, and
/// the engine for an empty `missing` when no tool can give it. A model that does as
/// it is told still did not find it.
#[tokio::test]
async fn a_list_that_the_engine_asks_for_does_not_hide_that_nothing_was_found() {
    let search = |words: &str| tool("search", json!({ "query": words }));
    let recent = || tool("recent", json!({}));
    let none = || answer("", vec![]);
    let lacks = || json!({"missing": ["the zzyzx key"], "citations": []});
    // The first search in vain is tried once more, with the words of the person.
    for (name, script, tools) in [
        (
            "no list",
            vec![search("zzyzx"), none()],
            vec!["search", "search"],
        ),
        (
            "as the prompt asks",
            vec![search("zzyzx"), search("qqxqq"), recent(), none()],
            vec!["search", "search", "search", "recent"],
        ),
        (
            "as the engine asks",
            vec![search("zzyzx"), none(), recent(), none()],
            vec!["search", "search", "recent"],
        ),
        (
            "missing, and then empty",
            vec![search("zzyzx"), lacks(), recent(), none()],
            vec!["search", "search", "recent"],
        ),
        (
            "missing until the end",
            vec![search("zzyzx"), recent(), lacks()],
            vec!["search", "search", "recent"],
        ),
        // The search found something, and the answer still cites nothing of it.
        (
            "with results",
            vec![search("widget"), recent(), none()],
            vec!["search", "recent"],
        ),
    ] {
        let s = server(script, kept()).await;
        ask(&s, As::Person(&s.h.alice), asked()).await;
        let case = the_case(&s).await;
        assert_eq!(case["reasons"], json!(["not_found"]), "{name}");
        let steps = case["case"]["steps"].as_array().unwrap();
        let ran = steps.iter().filter(|step| step["kind"] == "tool");
        let ran: Vec<&str> = ran.map(|step| step["name"].as_str().unwrap()).collect();
        assert_eq!(ran, tools, "{name}");
        assert!(ran.len() == 1 || steps.iter().all(|step| step["end"] != "failed"));
    }
}

/// `sessions` and `briefing` may be the answer, and have no page to cite. So may
/// `recent` when nothing was searched. What the model lacks counts all the same.
#[tokio::test]
async fn an_answer_from_a_list_is_a_case_only_when_something_is_missing() {
    let search = || tool("search", json!({"query": "zzyzx"}));
    let list = |name: &str| tool(name, json!({}));
    let none = || answer("", vec![]);
    let s = server(Vec::new(), kept()).await;
    end_a_session(&s).await;
    for (name, script) in [
        ("the recent pages", vec![list("recent"), none()]),
        ("the sessions", vec![list("sessions"), none()]),
        ("sessions", vec![search(), list("sessions"), none()]),
        ("briefing", vec![search(), list("briefing"), none()]),
    ] {
        s.llm.script(script);
        ask(&s, As::Person(&s.h.root), asked()).await;
        s.cases.settle().await;
        let (_, body) = get(&s.router, ROUTE, As::Person(&s.h.root)).await;
        assert_eq!(body["cases"], json!([]), "{name}");
    }
    let lacking = json!({"missing": ["the date of the change"], "citations": []});
    s.llm.script(vec![search(), list("sessions"), lacking]);
    ask(&s, As::Person(&s.h.root), asked()).await;
    assert_eq!(the_case(&s).await["reasons"], json!(["not_found"]));

    // One that was refused answers nothing.
    let hidden = json!({"workspace": "default", "project": "nothing-here"});
    let s = server(vec![search(), tool("sessions", hidden), none()], kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    assert_eq!(the_case(&s).await["reasons"], json!(["not_found"]));
}

/// The model read a page and still says what it lacks.
#[tokio::test]
async fn an_answer_that_still_lacks_something_is_a_case() {
    let lacking = json!({
        "missing": ["the date of the change"],
        "citations": [format!("default/scratch/{TOPIC}")],
    });
    let read = tool("read_page", json!({"path": TOPIC}));
    let s = server(vec![read, lacking], kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    assert_eq!(the_case(&s).await["reasons"], json!(["not_found"]));
}

#[tokio::test]
async fn a_turn_with_several_reasons_is_one_case_with_all_of_them() {
    let settings = CaseSettings {
        slow_ms: 80,
        ..kept()
    };
    let s = server(cut_then(not_found_script()), settings).await;
    ask_slowly(&s, Duration::from_millis(120)).await;
    let case = the_case(&s).await;
    assert_eq!(case["reasons"], json!(["step_cut", "slow", "not_found"]));
}

#[tokio::test]
async fn a_turn_that_goes_well_is_no_case() {
    let s = server(good_script(), kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    // Neither is a greeting, nor a list, which cites no page.
    s.llm.script(vec![answer("", vec![]), answer("", vec![])]);
    ask(&s, As::Person(&s.h.alice), asked()).await;
    s.llm
        .script(vec![tool("recent", json!({})), answer("", vec![])]);
    ask(&s, As::Person(&s.h.alice), asked()).await;
    nothing_kept(&s).await;
}

/// The person closes the page while the answer is on its way, in a turn that
/// already had a reason.
#[tokio::test]
async fn a_turn_the_person_cancels_is_no_case() {
    let s = server(cut_then(good_script()), kept()).await;
    s.llm.record_idle_stream_drops();
    let turn = "/api/v1/assistant/turn";
    let request = request("POST", turn, As::Person(&s.h.alice), asked());
    let response = s.router.clone().oneshot(request).await.unwrap();
    let until = async |ready: &dyn Fn() -> bool| {
        for _ in 0..250 {
            if ready() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the turn did not get there");
    };
    until(&|| !s.llm.stream_recorded_requests().is_empty()).await;
    drop(response);
    until(&|| s.llm.stream_dropped()).await;
    nothing_kept(&s).await;
}

// ---------------------------------------------------------------------------
// What is kept
// ---------------------------------------------------------------------------

#[tokio::test]
async fn no_secret_page_text_or_image_reaches_the_file() {
    const PIXEL: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==";
    let proposed = format!("PROPOSEDBODY {PAGE_TEXT}");
    let script = vec![
        json!({"cut": format!("{{\"missing\": [\"{PLANTED}")}),
        tool("read_page", json!({"path": TOPIC})),
        tool("search", json!({"query": format!("key {PLANTED}")})),
        tool(
            "propose_write_page",
            json!({"path": TOPIC, "content": proposed, "summary": "a change"}),
        ),
        json!("down"),
    ];
    let s = server(script, kept()).await;
    s.llm.accept_images();
    let messages = json!([
        {"role": "user", "text": format!("EARLIER {PLANTED}")},
        {"role": "assistant", "text": format!("REPLY {PLANTED}")},
        {
            "role": "user",
            "text": format!("{ASKED} {PLANTED}"),
            "images": [{"media_type": "image/png", "data": PIXEL}],
            "mentions": [{"workspace": "default", "project": "scratch", "path": TOPIC}],
        },
    ]);
    ask(&s, As::Person(&s.h.alice), asking(messages)).await;
    let case = the_case(&s).await;
    assert_eq!(case["reasons"], json!(["error", "step_cut"]));
    let text = &case["case"];
    let page = format!("default/scratch/{TOPIC}");
    assert_eq!(text["pages_read"], json!([page]));
    assert_eq!(text["mentions"], json!([page]));
    assert_eq!(text["question"]["images"], 1);
    let earlier = text["conversation"].as_array().unwrap();
    assert_eq!(earlier.len(), 2);
    assert_eq!(earlier[0]["role"], "user");
    assert!(earlier[0]["text"].as_str().unwrap().starts_with("EARLIER"));
    assert_eq!(earlier[1]["role"], "assistant");
    let whole = case.to_string();
    // The secret was there, in each of these places, and only its mark is left.
    assert!(whole.matches("[REDACTED:").count() >= 5, "{whole}");
    assert!(whole.contains("characters left out]"), "{whole}");
    for never in [PLANTED, PAGE_TEXT, "PROPOSEDBODY", &PIXEL[40..70]] {
        assert!(!whole.contains(never), "{never}: {whole}");
        assert!(!on_disk(&s, never), "{never}");
    }
    assert!(on_disk(&s, "QUESTIONMARKER"));
}

/// A page whose every piece is found nowhere else.
pub(super) fn long_page(lines: usize) -> String {
    (0..lines)
        .map(|line| format!("- Item {line} \"q{line}\" of the page, kept in shelf {line}.\n"))
        .collect()
}

/// The first piece of the page over 20 characters that some file has, as it is or
/// as JSON writes it, up to three times over.
pub(super) fn page_on_disk(s: &Server, page: &str) -> Option<String> {
    let folder = std::fs::read_dir(file(s).parent().unwrap()).unwrap();
    let mut kept = String::new();
    for entry in folder {
        let bytes = std::fs::read(entry.unwrap().path()).unwrap_or_default();
        kept.push_str(&String::from_utf8_lossy(&bytes));
    }
    let mut pieces = HashSet::new();
    let mut shape = page.to_owned();
    for _ in 0..4 {
        let letters: Vec<char> = shape.chars().collect();
        pieces.extend(letters.windows(21).map(<[char]>::to_vec));
        shape = serde_json::to_string(&shape).unwrap();
    }
    let kept: Vec<char> = kept.chars().collect();
    let mut kept = kept.windows(21);
    let found = kept.find(|piece| pieces.contains(*piece))?;
    Some(found.iter().collect())
}

/// Both proposals, cut after each of their characters, each cut in a turn of its
/// own: the file has no piece of the page.
#[tokio::test]
async fn a_proposal_cut_anywhere_leaves_no_page_text_in_the_file() {
    let page = long_page(3);
    let edits = json!([{"op": "append", "target": "end_of_page", "content": page}]);
    let write = json!({"path": TOPIC, "content": page, "summary": "BECAUSE"});
    let patch = json!({"path": TOPIC, "edits": edits, "summary": "BECAUSE"});
    let settings = CaseSettings {
        max_per_day: 10_000,
        ..kept()
    };
    let s = server(Vec::new(), settings).await;
    let mut cuts = 0;
    for (name, args) in [("propose_write_page", write), ("propose_patch_page", patch)] {
        let step = json!({"missing": [], "tool": name, "args": args}).to_string();
        for (at, _) in step.char_indices().skip(1) {
            s.llm
                .script(vec![json!({"cut": &step[..at]}), json!("down")]);
            ask(&s, As::Person(&s.h.alice), asked()).await;
            s.cases.settle().await;
            cuts += 1;
        }
    }
    let day = get(&s.router, ROUTE, As::Person(&s.h.root)).await.1["today"].clone();
    assert_eq!(day, json!({"recorded": cuts, "discarded": 0}));
    assert_eq!(page_on_disk(&s, &page), None);
    // The rest of the case is there, and the same search finds what is.
    assert!(on_disk(&s, "characters left out]"));
    assert!(page_on_disk(&s, ASKED).is_some());
}

/// The other places where the model may repeat a page: an answer that breaks off,
/// one that is whole, one that turns into a call, an earlier answer, and the name
/// or the arguments of a call.
#[tokio::test]
async fn a_page_the_model_repeats_is_left_out_wherever_it_is() {
    const LONG: &str = "notes/long.md";
    let page = long_page(15);
    let read = || tool("read_page", json!({"path": LONG}));
    let ready = || answer("", vec![&format!("default/scratch/{LONG}")]);
    let copy = format!("BEFORE\n\n{page}\nAFTER");
    let call = json!({"tool": "propose_write_page", "args": {"path": LONG, "content": page}});
    let call = format!("BEFORE\n\n{call}");
    let conversation = json!([
        {"role": "user", "text": "show it"},
        {"role": "assistant", "text": copy},
        {"role": "user", "text": ASKED},
    ]);
    let one = || json!([{"role": "user", "text": ASKED}]);
    let cases = [
        (
            "breaks off",
            vec![read(), ready()],
            vec![Ok(copy.clone()), Err(())],
            one(),
        ),
        (
            "whole",
            cut_then(vec![read(), ready()]),
            vec![Ok(copy.clone())],
            one(),
        ),
        (
            "a call",
            cut_then(vec![read(), ready()]),
            vec![Ok(call)],
            one(),
        ),
        (
            "earlier",
            cut_then(vec![read(), ready()]),
            vec![Ok("done".to_owned())],
            conversation,
        ),
        (
            "a name",
            vec![read(), tool(&page, json!({"path": LONG})), json!("down")],
            vec![],
            one(),
        ),
        (
            "a name that is no page yet",
            vec![tool(&page, json!({"path": LONG})), json!("down")],
            vec![],
            one(),
        ),
        (
            "arguments",
            vec![
                read(),
                tool("search", json!({"query": page})),
                json!("down"),
            ],
            vec![],
            one(),
        ),
        (
            "an operation",
            vec![
                read(),
                tool(
                    "propose_operation",
                    json!({"operation": "reorg", "params": {"text": page}}),
                ),
                json!("down"),
            ],
            vec![],
            one(),
        ),
    ];
    for (name, script, deltas, messages) in cases {
        let s = server(script, kept()).await;
        seed_page(&s.h.wiki, s.h.ws, s.h.scratch, LONG, &page).await;
        if !deltas.is_empty() {
            s.llm.set_delta_stream(deltas);
        }
        ask(&s, As::Person(&s.h.alice), asking(messages)).await;
        let case = the_case(&s).await["case"].to_string();
        assert!(case.contains(LONG), "{name}: {case}");
        assert!(case.contains("characters left out]"), "{name}: {case}");
        assert_eq!(page_on_disk(&s, &page), None, "{name}: {case}");
    }
}

/// The page in short pieces, in a call that is whole and in one that was cut.
#[tokio::test]
async fn a_page_in_a_list_of_short_texts_is_left_out() {
    let lines: Vec<String> = (0..80).map(|line| format!("piece {line} of it")).collect();
    let queries = json!({"query": "zzyzx", "queries": lines});
    let missing = json!({ "missing": lines }).to_string();
    let step = json!({"missing": [], "tool": "search", "args": queries}).to_string();
    for (name, first) in [
        ("whole", tool("search", queries)),
        ("cut", json!({"cut": &step[..step.len() - 3]})),
        ("missing", json!({"cut": &missing[..missing.len() - 1]})),
    ] {
        let s = server(vec![first, json!("down")], kept()).await;
        ask(&s, As::Person(&s.h.alice), asked()).await;
        let case = the_case(&s).await["case"].to_string();
        assert!(case.contains("characters left out]"), "{name}: {case}");
        for line in &lines {
            assert!(!on_disk(&s, line), "{name}: {line}");
        }
    }
}

/// The page has its accents after the letters, and the answer in them, or the other
/// way around. What stays has the form it came in.
#[tokio::test]
async fn a_copy_with_the_accents_written_otherwise_is_left_out() {
    const LONG: &str = "notes/long.md";
    let composed: String = (0..20)
        .map(|line| format!("- A \u{e1}rvore {line} j\u{e1} n\u{e3}o \u{e9} a \u{fa}nica.\n"))
        .collect();
    let mut decomposed = composed.clone();
    for (one, two) in [
        ("\u{e1}", "a\u{301}"),
        ("\u{e3}", "a\u{303}"),
        ("\u{e9}", "e\u{301}"),
        ("\u{fa}", "u\u{301}"),
    ] {
        decomposed = decomposed.replace(one, two);
    }
    for (page, copy) in [(&composed, &decomposed), (&decomposed, &composed)] {
        let ready = answer("", vec![&format!("default/scratch/{LONG}")]);
        let script = cut_then(vec![tool("read_page", json!({"path": LONG})), ready]);
        let s = server(script, kept()).await;
        seed_page(&s.h.wiki, s.h.ws, s.h.scratch, LONG, page).await;
        let around = "e\u{301} \u{e9} 77";
        let said = format!("{around}: {copy}{around}");
        s.llm.set_delta_stream(vec![Ok(said)]);
        ask(&s, As::Person(&s.h.alice), asked()).await;
        let case = the_case(&s).await;
        let kept = case["case"]["answer"].as_str().unwrap();
        assert!(kept.contains("characters left out]"), "{kept}");
        assert!(kept.starts_with(around) && kept.ends_with(around), "{kept}");
        assert_eq!(page_on_disk(&s, page), None);
        assert_eq!(page_on_disk(&s, copy), None);
    }
}

/// Nothing of a case is in the main database, so nothing of it reaches search, a
/// summary, the profile or another turn.
#[tokio::test]
async fn the_main_database_and_later_turns_never_have_it() {
    let s = server(vec![json!("down")], kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    listed(&s, 1).await;
    let main = std::fs::read_dir(s.h.data_dir().join("db")).unwrap();
    for entry in main {
        let bytes = std::fs::read(entry.unwrap().path()).unwrap();
        assert!(!bytes.windows(14).any(|window| window == b"QUESTIONMARKER"));
    }
    let before = s.llm.recorded_requests().len();
    s.llm.script(good_script());
    let other = asking(json!([{"role": "user", "text": "something else"}]));
    ask(&s, As::Person(&s.h.alice), other).await;
    for request in &s.llm.recorded_requests()[before..] {
        assert!(!format!("{request:?}").contains("QUESTIONMARKER"));
    }
}

#[tokio::test]
async fn a_case_has_a_limit_and_says_when_it_was_cut() {
    // Quotes and line ends take twice their size in the file.
    let huge = "\"\n".repeat(30_000);
    let s = server(good_script(), kept()).await;
    s.llm.set_delta_stream(vec![Ok(huge), Err(())]);
    let long = "\"".repeat(7_000);
    let mut messages: Vec<Value> = (0..4)
        .map(|_| json!({"role": "user", "text": long}))
        .collect();
    messages.push(json!({"role": "user", "text": ASKED}));
    ask(&s, As::Person(&s.h.alice), asking(json!(messages))).await;
    let case = the_case(&s).await;
    assert_eq!(case["case"]["truncated"], true);
    assert_eq!(case["case"]["question"]["text"], ASKED);
    let db = Connection::open(file(&s)).unwrap();
    let size: usize = db
        .query_row("SELECT length(CAST(body AS BLOB)) FROM cases", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert!(size <= CASE_MAX_BYTES, "{size}");

    let s = server(vec![json!("down")], kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    assert_eq!(the_case(&s).await["case"]["truncated"], false);
}

// ---------------------------------------------------------------------------
// Who
// ---------------------------------------------------------------------------

#[tokio::test]
async fn a_person_has_their_own_cases_and_an_administrator_all() {
    let s = server(vec![json!("down")], kept()).await;
    let alice_key = api_key(&s.h, s.h.alice_id).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    let alices = id_of(&listed(&s, 1).await[0]);
    ask(&s, As::Proxy("ci-bot"), asked()).await;
    let bots = id_of(&listed(&s, 2).await[0]);
    ask(&s, As::Key(ROOT_BEARER), asked()).await;
    let keys = id_of(&listed(&s, 3).await[0]);

    let none: Vec<&str> = Vec::new();
    let (hers, his, all) = (vec![&*alices], vec![&*bots], vec![&*keys, &*bots, &*alices]);
    for (name, who, sees) in [
        ("alice", As::Person(&s.h.alice), &hers),
        ("alice's key", As::Key(&alice_key), &hers),
        ("another person", As::Person(&s.h.walt), &none),
        ("the proxy's person", As::Proxy("ci-bot"), &his),
        ("another of the proxy", As::Proxy("other"), &none),
        // The same name is not the same person.
        ("the proxy's alice", As::Proxy("alice"), &none),
        ("an administrator", As::Person(&s.h.root), &all),
        ("the root key", As::Key(ROOT_BEARER), &all),
        // Nor is it the root key.
        ("the proxy's root", As::Proxy("root"), &none),
    ] {
        let (status, body) = get(&s.router, ROUTE, who).await;
        assert_eq!(status, 200, "{name}");
        let cases = body["cases"].as_array().unwrap();
        let ids: Vec<&str> = cases
            .iter()
            .map(|case| case["id"].as_str().unwrap())
            .collect();
        assert_eq!(&ids, sees, "{name}");
        assert!(!body.to_string().contains("QUESTIONMARKER"), "{name}");
        // The count of the whole server is for who administers it.
        assert_eq!(body.get("today").is_some(), *sees == all, "{name}");
        let missing = format!("{ROUTE}/019b0000-0000-7000-8000-000000000000");
        for id in [&alices, &bots, &keys] {
            let one = format!("{ROUTE}/{id}");
            let read = send(&s.router, "GET", &one, who, Body::empty()).await;
            if sees.contains(&id.as_str()) {
                assert_eq!(read.0, 200, "{name}");
                assert!(read.1.contains("QUESTIONMARKER"), "{name}");
                continue;
            }
            let nothing = send(&s.router, "GET", &missing, who, Body::empty()).await;
            assert_eq!(read.0, 404, "{name}");
            assert_eq!(read, nothing, "{name}");
            let mark = format!("{one}/analyzed");
            let marked = send(&s.router, "POST", &mark, who, Body::empty()).await;
            assert_eq!(marked, nothing, "{name}");
        }
    }
    // Nobody who may not has erased anything.
    let (_, body) = get(&s.router, ROUTE, As::Person(&s.h.root)).await;
    assert!(!body.to_string().contains("\"analyzed_at\":\""), "{body}");

    // Each marks their own, and the write needs the CSRF of the session.
    let mark = format!("{ROUTE}/{alices}/analyzed");
    let forged = send(
        &s.router,
        "POST",
        &mark,
        As::Forged(&s.h.alice),
        Body::empty(),
    )
    .await;
    assert_eq!(forged.0, 403);
    assert!(on_disk(&s, "alice"));
    for (id, who) in [(&alices, As::Key(&alice_key)), (&bots, As::Proxy("ci-bot"))] {
        let mark = format!("{ROUTE}/{id}/analyzed");
        let (status, text) = send(&s.router, "POST", &mark, who, Body::empty()).await;
        assert_eq!(status, 200, "{text}");
    }
    let bare = Request::builder().uri(ROUTE).body(Body::empty()).unwrap();
    let anonymous = s.router.clone().oneshot(bare).await.unwrap();
    assert_eq!(anonymous.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn a_new_person_of_the_same_name_has_none_of_the_old_cases() {
    let s = server(vec![json!("down")], kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    listed(&s, 1).await;
    let writer = &s.h.store.writer;
    writer.set_user_disabled(s.h.alice_id, true).await.unwrap();
    writer.delete_user(s.h.alice_id, None).await.unwrap();
    let new = NewUser {
        username: "alice".into(),
        name: None,
        email: None,
    };
    let new = writer
        .create_human_user(new, UserRole::User, Some("phc".into()), false)
        .await
        .unwrap();
    let key = api_key(&s.h, new).await;
    let (status, body) = get(&s.router, ROUTE, As::Key(&key)).await;
    assert_eq!((status, &body["cases"]), (200, &json!([])));
    // Whichever way the person left, the sweep takes the text too, and only
    // theirs.
    ask(
        &s,
        As::Person(&s.h.walt),
        asking(json!([{"role": "user", "text": "WALTASKED"}])),
    )
    .await;
    listed(&s, 2).await;
    s.cases.sweep(&s.h.store.reader).await.unwrap();
    assert!(!on_disk(&s, "QUESTIONMARKER"));
    assert!(on_disk(&s, "WALTASKED"));
}

// ---------------------------------------------------------------------------
// When the text leaves
// ---------------------------------------------------------------------------

#[tokio::test]
async fn an_analyzed_case_has_no_text_in_the_file() {
    let s = server(cut_then(not_found_script()), kept()).await;
    let who = As::Person(&s.h.alice);
    let messages = json!([{"role": "user", "text": format!("{ASKED} {PLANTED}")}]);
    ask(&s, who, asking(messages)).await;
    let before = the_case(&s).await;
    assert!(on_disk(&s, "QUESTIONMARKER"));
    let mark = format!("{ROUTE}/{}/analyzed", id_of(&before));
    let (status, text) = send(&s.router, "POST", &mark, who, Body::empty()).await;
    assert_eq!(status, 200, "{text}");
    let after: Value = serde_json::from_str(&text).unwrap();
    for gone in ["case", "asker", "workspace", "project"] {
        assert_eq!(after[gone], Value::Null, "{gone}");
    }
    for stays in [
        "id",
        "at",
        "reasons",
        "version",
        "model",
        "duration_ms",
        "model_ms",
        "admission_wait_ms",
    ] {
        assert_eq!(after[stays], before[stays], "{stays}");
    }
    assert!(after["analyzed_at"].is_string());
    for gone in ["QUESTIONMARKER", "HALFASTEP", "zzyzx", "alice", PLANTED] {
        assert!(!on_disk(&s, gone), "{gone}");
    }
    let again = send(&s.router, "POST", &mark, who, Body::empty()).await;
    assert_eq!(again, (200, text));
    assert_eq!(the_case(&s).await, after);
}

/// Past its period a case is gone from the routes at once, and from the file at
/// the next sweep, with the server still running.
#[tokio::test]
async fn a_case_past_its_period_leaves_without_a_restart() {
    let s = server(vec![json!("down")], kept()).await;
    let who = As::Person(&s.h.alice);
    let messages = json!([{"role": "user", "text": format!("{ASKED} {PLANTED}")}]);
    ask(&s, who, asking(messages)).await;
    let id = id_of(&the_case(&s).await);
    let sweeping = Arc::clone(&s.cases);
    let sweeping = sweeping.keep_swept(s.h.store.reader.clone(), Duration::from_millis(30));
    let sweeping = tokio::spawn(sweeping);
    age(&s, 29);
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert!(on_disk(&s, "QUESTIONMARKER"));
    age(&s, 2);
    for (method, uri) in [
        ("GET", format!("{ROUTE}/{id}")),
        ("POST", format!("{ROUTE}/{id}/analyzed")),
    ] {
        let (status, _) = send(&s.router, method, &uri, who, Body::empty()).await;
        assert_eq!(status, 404, "{method}");
    }
    let started = Instant::now();
    while on_disk(&s, "QUESTIONMARKER") {
        assert!(started.elapsed() < Duration::from_secs(5), "still there");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(!on_disk(&s, PLANTED));
    sweeping.abort();
    assert_eq!(get(&s.router, ROUTE, who).await.1["cases"], json!([]));
}

/// The routes hide it by themselves, also when no sweep has run.
#[tokio::test]
async fn the_routes_do_not_wait_for_the_sweep() {
    let s = server(vec![json!("down")], kept()).await;
    ask(&s, As::Person(&s.h.alice), asked()).await;
    let id = id_of(&the_case(&s).await);
    age(&s, 31);
    let one = format!("{ROUTE}/{id}");
    let root = As::Person(&s.h.root);
    assert_eq!(get(&s.router, ROUTE, root).await.1["cases"], json!([]));
    assert_eq!(get(&s.router, &one, root).await.0, 404);
}

// ---------------------------------------------------------------------------
// Limits and failures
// ---------------------------------------------------------------------------

#[tokio::test]
async fn the_day_has_a_limit_for_everybody_and_counts_the_rest() {
    let settings = CaseSettings {
        max_per_day: 2,
        ..kept()
    };
    let s = server(vec![json!("down")], settings).await;
    // Together, as turns end.
    let (alice, walt) = (As::Person(&s.h.alice), As::Person(&s.h.walt));
    tokio::join!(
        ask(&s, alice, asked()),
        ask(&s, walt, asked()),
        ask(&s, alice, asked()),
        ask(&s, walt, asked()),
    );
    let day = json!({"recorded": 2, "discarded": 2});
    let started = Instant::now();
    loop {
        let (_, body) = get(&s.router, ROUTE, As::Person(&s.h.root)).await;
        if body["today"] == day {
            break;
        }
        assert!(started.elapsed() < Duration::from_secs(5), "{body}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let cases = listed(&s, 2).await;
    // Erasing one makes no room.
    let mark = format!("{ROUTE}/{}/analyzed", id_of(&cases[0]));
    send(
        &s.router,
        "POST",
        &mark,
        As::Person(&s.h.root),
        Body::empty(),
    )
    .await;
    ask(&s, alice, asked()).await;
    tokio::time::sleep(Duration::from_millis(150)).await;
    listed(&s, 2).await;
}

#[tokio::test]
async fn the_list_has_pages_from_the_newest() {
    let s = server(vec![json!("down")], kept()).await;
    for count in 1..=5 {
        ask(&s, As::Person(&s.h.alice), asked()).await;
        listed(&s, count).await;
    }
    // Two of them at the same instant.
    let db = Connection::open(file(&s)).unwrap();
    db.execute(
        "UPDATE cases SET at_us = (SELECT MAX(at_us) FROM cases) WHERE at_us >= \
         (SELECT at_us FROM cases ORDER BY at_us DESC LIMIT 1 OFFSET 2)",
        [],
    )
    .unwrap();
    let all: Vec<String> = listed(&s, 5).await.iter().map(id_of).collect();
    let who = As::Person(&s.h.alice);
    let (mut seen, mut cursor) = (Vec::new(), String::new());
    loop {
        let uri = format!("{ROUTE}?limit=2&cursor={cursor}");
        let (status, body) = get(&s.router, &uri, who).await;
        assert_eq!(status, 200, "{body}");
        let page = body["cases"].as_array().unwrap();
        assert!(page.len() <= 2);
        seen.extend(page.iter().map(id_of));
        match body["next_cursor"].as_str() {
            Some(next) => cursor = next.to_owned(),
            None => break,
        }
    }
    assert_eq!(seen, all);
    let blank = format!("{ROUTE}?cursor=&limit=");
    assert_eq!(get(&s.router, &blank, who).await.0, 200);
    for wrong in ["cursor=nothing", "cursor=1.x", "limit=many"] {
        let (status, body) = get(&s.router, &format!("{ROUTE}?{wrong}"), who).await;
        assert_eq!(status, 400, "{wrong}");
        assert!(body["error"].is_string(), "{wrong}");
    }
}

/// The file cannot be written while another process holds it. The person gets
/// the whole answer without waiting for it.
#[tokio::test]
async fn a_file_that_cannot_be_written_costs_the_person_nothing() {
    let s = server(not_found_script(), kept()).await;
    s.cases.settle().await;
    let holder = Connection::open(file(&s)).unwrap();
    holder.execute_batch("BEGIN EXCLUSIVE").unwrap();
    let started = Instant::now();
    let events = ask(&s, As::Person(&s.h.alice), asked()).await;
    // The write waits five seconds for the file before it gives up.
    assert!(started.elapsed() < Duration::from_secs(4));
    let answer = events.iter().find(|(name, _)| name == "answer").unwrap();
    assert_eq!(answer.1.as_ref().unwrap()["text"], "done");
    holder.execute_batch("ROLLBACK").unwrap();
    drop(holder);
    listed(&s, 1).await;

    // And with a file that is no longer a database of cases.
    let db = Connection::open(file(&s)).unwrap();
    db.execute_batch("DROP TABLE cases").unwrap();
    s.llm.script(good_script());
    let events = ask(&s, As::Person(&s.h.alice), asked()).await;
    assert!(events.iter().any(|(name, _)| name == "answer"));
    s.llm.script(vec![json!("down")]);
    let events = ask(&s, As::Person(&s.h.alice), asked()).await;
    assert!(events.iter().any(|(name, _)| name == "error"));
    let failed = call(
        &s.router,
        "GET",
        ROUTE,
        Some(&s.h.root),
        None,
        None,
        Body::empty(),
    )
    .await;
    assert_eq!(failed.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!failed.text.contains("cases"), "{}", failed.text);
}

/// A file that does not open is not the same as cases turned off, and is tried
/// again at each sweep.
#[tokio::test]
async fn a_file_that_does_not_open_is_unavailable_until_it_does() {
    let h = harness(Vec::new(), false).await;
    let path = AssistantCases::path(h.data_dir());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, "no database at all. ".repeat(100)).unwrap();
    let opened = AssistantCases::open(h.data_dir(), kept(), Sanitizer::builtin());
    let cases = Arc::new(opened.unwrap().unwrap());
    let llm = FakeLlm::new(vec![json!("down")]);
    let router = mount(&h, &llm, Some(Arc::clone(&cases)));
    let s = Server {
        h,
        llm,
        cases,
        router,
    };
    ask(&s, As::Person(&s.h.alice), asked()).await;
    for who in [As::Person(&s.h.root), As::Person(&s.h.alice)] {
        for (method, uri) in [
            ("GET", ROUTE.to_owned()),
            ("GET", format!("{ROUTE}/any")),
            ("POST", format!("{ROUTE}/any/analyzed")),
        ] {
            let (status, text) = send(&s.router, method, &uri, who, Body::empty()).await;
            assert_eq!(status, 503, "{method} {uri}: {text}");
            assert!(text.contains("\"code\":\"unavailable\""), "{text}");
        }
    }
    assert!(s.cases.sweep(&s.h.store.reader).await.is_err());
    std::fs::remove_file(&path).unwrap();
    s.cases.sweep(&s.h.store.reader).await.unwrap();
    ask(&s, As::Person(&s.h.alice), asked()).await;
    listed(&s, 1).await;
    // The turn that the file could not take is in the count.
    let day = &get(&s.router, ROUTE, As::Person(&s.h.root)).await.1["today"];
    assert_eq!(day, &json!({"recorded": 1, "discarded": 1}));
}

/// The main database is read on the same few threads of the runtime. No case waits
/// on one of them for its file.
#[test]
fn a_held_file_does_not_slow_the_turns_that_follow() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(4)
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let s = server(vec![json!("down")], kept()).await;
        s.cases.settle().await;
        let holder = Connection::open(file(&s)).unwrap();
        holder.execute_batch("BEGIN EXCLUSIVE").unwrap();
        let started = Instant::now();
        for _ in 0..8 {
            ask(&s, As::Person(&s.h.alice), asked()).await;
        }
        assert!(started.elapsed() < Duration::from_secs(4));
        holder.execute_batch("ROLLBACK").unwrap();
        listed(&s, 8).await;
    });
}

/// The server stops right after the turn: the case is whole or is not there.
#[test]
fn a_server_that_stops_leaves_no_half_case() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let s = runtime.block_on(async {
        let s = server(vec![json!("down")], kept()).await;
        // The file is made in the background: the stop under test comes after it.
        s.cases.settle().await;
        ask(&s, As::Person(&s.h.alice), asked()).await;
        s
    });
    drop(runtime);
    let db = Connection::open(file(&s)).unwrap();
    let sound: String = db
        .query_row("PRAGMA integrity_check", [], |row| row.get(0))
        .unwrap();
    assert_eq!(sound, "ok");
    let count = "SELECT COUNT(*), COUNT(json_extract(body, '$.question.text')), \
                 (SELECT COALESCE(SUM(recorded), 0) FROM days) FROM cases";
    let (cases, whole, counted): (i64, i64, i64) = db
        .query_row(count, [], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
        .unwrap();
    assert_eq!((whole, counted), (cases, cases));
}

/// The file is only for the account that runs the server, like the main one.
#[cfg(unix)]
#[tokio::test]
async fn the_file_has_the_permissions_of_the_main_database() {
    use std::os::unix::fs::PermissionsExt as _;
    let s = server(Vec::new(), kept()).await;
    s.cases.settle().await;
    let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
    let main = s.h.store.db_path();
    assert_eq!(mode(&file(&s)), mode(main));
    assert_eq!(
        mode(file(&s).parent().unwrap()),
        mode(main.parent().unwrap())
    );
    assert_eq!(mode(&file(&s)), 0o600);
}
