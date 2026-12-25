//! `POST /api/v1/assistant/transcribe` behind the production session + CSRF
//! stack, against a fake speech service on a loopback port: the text, every
//! error code, the limits, cancellation, and what reaches the log.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ai_memory_llm::{Transcriber, TranscriptionConfig};
use ai_memory_mcp::human_auth::{CSRF_COOKIE, CSRF_HEADER, SESSION_COOKIE};
use ai_memory_mcp::require_dual_auth;
use ai_memory_web::{
    AssistantInputs, Recall, TranscriptionService, WebMountSpec, split_web_routers_with_assistant,
};
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{Request, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt as _;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
use tokio::sync::Semaphore;
use tower::ServiceExt;

use super::assistant::{Harness, PROXY_BEARER, ROOT_BEARER, Session, harness};

const ROUTE: &str = "/api/v1/assistant/transcribe";
const KEY: &str = "sk-speech-key-canary";
const UPSTREAM_MESSAGE: &str = "upstream-message-canary";
const TRANSCRIPT: &str = "transcript-canary";
/// Opens like a WebM file; the marker must never reach a log.
const AUDIO: &[u8] = b"\x1A\x45\xDF\xA3recording-canary";
const MAX_BYTES: usize = 4_096;

#[derive(Clone)]
enum Answer {
    Text,
    Status(u16),
    Redirect(String),
    /// Wait for a permit on the gate, then answer with text.
    Hold,
}

struct SpeechState {
    answers: Mutex<Vec<Answer>>,
    calls: AtomicUsize,
    authorizations: Mutex<Vec<Option<String>>>,
    bodies: Mutex<Vec<Bytes>>,
    gate: Semaphore,
    hung_up: AtomicBool,
}

/// A speech service on a random loopback port, stopped when dropped.
struct Speech {
    state: Arc<SpeechState>,
    base_url: String,
    server: tokio::task::JoinHandle<()>,
}

impl Drop for Speech {
    fn drop(&mut self) {
        self.server.abort();
    }
}

impl Speech {
    /// Answers in order; the last answer repeats.
    async fn start(answers: Vec<Answer>) -> Self {
        let state = Arc::new(SpeechState {
            answers: Mutex::new(answers),
            calls: AtomicUsize::new(0),
            authorizations: Mutex::default(),
            bodies: Mutex::default(),
            gate: Semaphore::new(0),
            hung_up: AtomicBool::new(false),
        });
        let router = Router::new()
            .fallback(speech_handler)
            .with_state(Arc::clone(&state));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Self {
            state,
            base_url,
            server,
        }
    }

    fn calls(&self) -> usize {
        self.state.calls.load(Ordering::SeqCst)
    }

    async fn wait_for_calls(&self, calls: usize) {
        wait_until("the speech service was not called", || {
            self.calls() >= calls
        })
        .await;
    }
}

async fn wait_until(failure: &str, condition: impl Fn() -> bool) {
    for _ in 0..500 {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("{failure}");
}

/// Records that the caller went away before the held answer was sent.
struct HangUp<'a>(Option<&'a AtomicBool>);

impl Drop for HangUp<'_> {
    fn drop(&mut self) {
        if let Some(flag) = self.0 {
            flag.store(true, Ordering::SeqCst);
        }
    }
}

async fn speech_handler(State(state): State<Arc<SpeechState>>, req: Request<Body>) -> Response {
    let authorization = req
        .headers()
        .get(header::AUTHORIZATION)
        .map(|value| value.to_str().unwrap().to_owned());
    state.authorizations.lock().unwrap().push(authorization);
    let body = axum::body::to_bytes(req.into_body(), usize::MAX)
        .await
        .unwrap();
    state.bodies.lock().unwrap().push(body);
    state.calls.fetch_add(1, Ordering::SeqCst);
    let answer = {
        let mut answers = state.answers.lock().unwrap();
        if answers.len() > 1 {
            answers.remove(0)
        } else {
            answers[0].clone()
        }
    };
    let text = || axum::Json(json!({ "text": TRANSCRIPT })).into_response();
    match answer {
        Answer::Text => text(),
        Answer::Status(status) => (
            StatusCode::from_u16(status).unwrap(),
            format!("{UPSTREAM_MESSAGE} {KEY}"),
        )
            .into_response(),
        Answer::Redirect(location) => (
            StatusCode::TEMPORARY_REDIRECT,
            [(header::LOCATION, location)],
            UPSTREAM_MESSAGE,
        )
            .into_response(),
        Answer::Hold => {
            let mut hang_up = HangUp(Some(&state.hung_up));
            state.gate.acquire().await.unwrap().forget();
            hang_up.0 = None;
            text()
        }
    }
}

fn service(base_url: &str) -> TranscriptionService {
    let transcriber = Transcriber::new(&TranscriptionConfig {
        base_url: base_url.to_owned(),
        model: "whisper-1".into(),
        api_key: Some(KEY.to_owned().into()),
        language: None,
    })
    .unwrap();
    TranscriptionService::new(transcriber, MAX_BYTES, 90)
}

/// The protected router as `serve` mounts it.
fn mount(h: &Harness, transcription: Option<TranscriptionService>) -> Router {
    let spec = WebMountSpec {
        enable_api: true,
        web_ui_dir: None,
        cors_origins: &[],
        web_slug: "/web",
        base_href: "/web/",
        base_path: "",
        trusted_proxy_identity: false,
        recall: Recall::default(),
        runtime: None,
        health: None,
        llm: None,
    };
    split_web_routers_with_assistant(
        true,
        h.store.reader.clone(),
        h.wiki.clone(),
        None,
        AssistantInputs {
            transcription: transcription.map(Arc::new),
            images: false,
            ..AssistantInputs::default()
        },
        spec,
    )
    .unwrap()
    .protected
    .layer(axum::middleware::from_fn_with_state(
        h.auth.clone(),
        require_dual_auth,
    ))
}

async fn stage(answers: Vec<Answer>) -> (Harness, Speech, Router) {
    let h = harness(vec![], false).await;
    let (speech, router) = stage_on(&h, answers).await;
    (h, speech, router)
}

/// Another service and router on the same store and sessions: signing three
/// people in is most of what a test costs.
async fn stage_on(h: &Harness, answers: Vec<Answer>) -> (Speech, Router) {
    let speech = Speech::start(answers).await;
    let router = mount(h, Some(service(&speech.base_url)));
    (speech, router)
}

fn request(session: &Session, content_type: &str, body: impl Into<Body>) -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri(ROUTE)
        .header(
            header::COOKIE,
            format!(
                "{SESSION_COOKIE}={}; {CSRF_COOKIE}={}",
                session.session, session.csrf
            ),
        )
        .header(CSRF_HEADER, &session.csrf)
        .header(header::CONTENT_TYPE, content_type)
        .body(body.into())
        .unwrap()
}

async fn send(router: &Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = router.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let cache = response.headers().get(header::CACHE_CONTROL).cloned();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes)
        .unwrap_or_else(|_| panic!("{status}: {}", String::from_utf8_lossy(&bytes)));
    if status != StatusCode::UNAUTHORIZED && status != StatusCode::FORBIDDEN {
        assert_eq!(cache.unwrap(), "private, no-store");
    }
    (status, body)
}

async fn record(router: &Router, session: &Session) -> (StatusCode, Value) {
    send(router, request(session, "audio/webm;codecs=opus", AUDIO)).await
}

fn record_in_background(
    router: &Router,
    session: &Session,
) -> tokio::task::JoinHandle<(StatusCode, Value)> {
    let router = router.clone();
    let request = request(session, "audio/webm", AUDIO);
    tokio::spawn(async move { send(&router, request).await })
}

fn assert_refused(outcome: &(StatusCode, Value), status: StatusCode, code: &str) {
    assert_eq!(outcome.0, status, "{}", outcome.1);
    assert_eq!(outcome.1["code"], code);
    assert!(!outcome.1["error"].as_str().unwrap().is_empty());
    let body = outcome.1.to_string();
    assert!(!body.contains(KEY) && !body.contains(UPSTREAM_MESSAGE));
}

#[tokio::test]
async fn a_recording_comes_back_as_text() {
    let (h, speech, router) = stage(vec![Answer::Text]).await;
    let (status, body) = record(&router, &h.alice).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({ "text": TRANSCRIPT }));
    assert_eq!(
        *speech.state.authorizations.lock().unwrap(),
        [Some(format!("Bearer {KEY}"))]
    );
    let bodies = speech.state.bodies.lock().unwrap();
    assert!(bodies[0].windows(AUDIO.len()).any(|window| window == AUDIO));
}

#[tokio::test]
async fn without_a_service_the_route_and_the_status_say_so() {
    let h = harness(vec![], false).await;
    let router = mount(&h, None);
    assert_refused(
        &record(&router, &h.alice).await,
        StatusCode::SERVICE_UNAVAILABLE,
        "not_configured",
    );
}

#[tokio::test]
async fn the_status_reports_the_limits_and_keeps_its_other_fields() {
    let (h, speech, router) = stage(vec![Answer::Text]).await;
    let mut request = request(&h.alice, "audio/webm", Body::empty());
    *request.method_mut() = axum::http::Method::GET;
    *request.uri_mut() = "/api/v1/assistant/status".parse().unwrap();
    let (status, body) = send(&router, request).await;
    assert_eq!(status, StatusCode::OK);
    // No chat model is configured here: the two features are independent.
    assert_eq!(
        body,
        json!({
            "available": false,
            "reason": "not_configured",
            "transcription": {"available": true, "max_bytes": MAX_BYTES, "max_seconds": 90},
            "mentions": true
        })
    );
    assert_eq!(speech.calls(), 0);
}

#[tokio::test]
async fn the_route_needs_the_same_sign_in_and_csrf_as_a_turn() {
    let (h, speech, router) = stage(vec![Answer::Text]).await;
    let mut anonymous = request(&h.alice, "audio/webm", AUDIO);
    anonymous.headers_mut().remove(header::COOKIE);
    let mut no_csrf = request(&h.alice, "audio/webm", AUDIO);
    no_csrf.headers_mut().remove(CSRF_HEADER);
    let mut foreign_csrf = request(&h.alice, "audio/webm", AUDIO);
    foreign_csrf
        .headers_mut()
        .insert(CSRF_HEADER, h.root.csrf.parse().unwrap());
    let mut wrong_bearer = request(&h.alice, "audio/webm", AUDIO);
    wrong_bearer.headers_mut().remove(header::COOKIE);
    wrong_bearer
        .headers_mut()
        .insert(header::AUTHORIZATION, "Bearer wrong".parse().unwrap());
    for (name, attempt, expected) in [
        ("anonymous", anonymous, StatusCode::UNAUTHORIZED),
        ("no csrf", no_csrf, StatusCode::FORBIDDEN),
        ("foreign csrf", foreign_csrf, StatusCode::FORBIDDEN),
        ("wrong bearer", wrong_bearer, StatusCode::UNAUTHORIZED),
    ] {
        let response = router.clone().oneshot(attempt).await.unwrap();
        assert_eq!(response.status(), expected, "{name}");
    }
    assert_eq!(speech.calls(), 0);

    // Controls: the callers a turn admits.
    assert_eq!(record(&router, &h.alice).await.0, StatusCode::OK);
    for bearer in [ROOT_BEARER, PROXY_BEARER] {
        let request = Request::builder()
            .method("POST")
            .uri(ROUTE)
            .header(header::AUTHORIZATION, format!("Bearer {bearer}"))
            .header("x-memory-actor-user", "ci-bot")
            .header(header::CONTENT_TYPE, "audio/webm")
            .body(Body::from(AUDIO))
            .unwrap();
        assert_eq!(send(&router, request).await.0, StatusCode::OK, "{bearer}");
    }
}

#[tokio::test]
async fn a_body_that_is_not_audio_is_refused_without_a_call() {
    let (h, speech, router) = stage(vec![Answer::Text]).await;
    for content_type in ["application/json", "video/webm", "audio/flac", "audio"] {
        assert_refused(
            &send(&router, request(&h.alice, content_type, AUDIO)).await,
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "unsupported_audio",
        );
    }
    let mut untyped = request(&h.alice, "audio/webm", AUDIO);
    untyped.headers_mut().remove(header::CONTENT_TYPE);
    assert_refused(
        &send(&router, untyped).await,
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "unsupported_audio",
    );
    assert_refused(
        &send(&router, request(&h.alice, "audio/webm", Body::empty())).await,
        StatusCode::BAD_REQUEST,
        "empty_audio",
    );
    assert_refused(
        &send(&router, request(&h.alice, "audio/webm", "<html></html>")).await,
        StatusCode::BAD_REQUEST,
        "invalid_audio",
    );
    let broken = Body::from_stream(futures_util::stream::iter([
        Ok(Bytes::from_static(AUDIO)),
        Err(std::io::Error::other("broken upload")),
    ]));
    assert_refused(
        &send(&router, request(&h.alice, "audio/webm", broken)).await,
        StatusCode::BAD_REQUEST,
        "unreadable_body",
    );
    assert_eq!(speech.calls(), 0);
    // Every refusal above gave its slot back.
    assert_eq!(record(&router, &h.alice).await.0, StatusCode::OK);
}

/// A body of 512-byte chunks that counts how many the server pulled.
fn counted_body(chunks: usize, pulled: &Arc<AtomicUsize>) -> Body {
    let pulled = Arc::clone(pulled);
    Body::from_stream(futures_util::stream::iter((0..chunks).map(move |index| {
        pulled.fetch_add(1, Ordering::SeqCst);
        let mut chunk = vec![0_u8; 512];
        if index == 0 {
            chunk[..AUDIO.len()].copy_from_slice(AUDIO);
        }
        Ok::<_, std::io::Error>(Bytes::from(chunk))
    })))
}

#[tokio::test]
async fn a_recording_above_the_limit_is_refused_before_it_is_in_memory() {
    let (h, speech, router) = stage(vec![Answer::Text]).await;
    // No declared length: only counting the chunks can stop this body.
    let pulled = Arc::new(AtomicUsize::new(0));
    assert_refused(
        &send(
            &router,
            request(&h.alice, "audio/webm", counted_body(1_000, &pulled)),
        )
        .await,
        StatusCode::PAYLOAD_TOO_LARGE,
        "too_large",
    );
    assert_eq!(pulled.load(Ordering::SeqCst), MAX_BYTES / 512 + 1);

    // A declared length above the limit is refused without reading at all.
    let pulled = Arc::new(AtomicUsize::new(0));
    let mut declared = request(&h.alice, "audio/webm", counted_body(1_000, &pulled));
    declared
        .headers_mut()
        .insert(header::CONTENT_LENGTH, (MAX_BYTES + 1).into());
    assert_refused(
        &send(&router, declared).await,
        StatusCode::PAYLOAD_TOO_LARGE,
        "too_large",
    );
    assert_eq!(pulled.load(Ordering::SeqCst), 0);
    assert_eq!(speech.calls(), 0);

    // Control: exactly the limit is accepted.
    let exact = counted_body(MAX_BYTES / 512, &Arc::default());
    let outcome = send(&router, request(&h.alice, "audio/webm", exact)).await;
    assert_eq!(outcome.0, StatusCode::OK);
    assert_eq!(speech.calls(), 1);
}

#[tokio::test]
async fn a_busy_service_is_retried_once_then_reported() {
    let (h, speech, router) = stage(vec![Answer::Status(503), Answer::Text]).await;
    assert_eq!(record(&router, &h.alice).await.0, StatusCode::OK);
    assert_eq!(speech.calls(), 2);

    let (speech, router) = stage_on(&h, vec![Answer::Status(503)]).await;
    assert_refused(
        &record(&router, &h.alice).await,
        StatusCode::SERVICE_UNAVAILABLE,
        "busy",
    );
    assert_eq!(speech.calls(), 2);
}

#[tokio::test]
async fn a_failing_service_is_a_502_without_its_message() {
    let h = harness(vec![], false).await;
    for status in [400, 401, 413, 429, 500] {
        let (speech, router) = stage_on(&h, vec![Answer::Status(status)]).await;
        assert_refused(
            &record(&router, &h.alice).await,
            StatusCode::BAD_GATEWAY,
            "service_failed",
        );
        assert_eq!(speech.calls(), 1, "{status}");
    }
    // Nothing listens: bind a port, then free it.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let closed = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    let router = mount(&h, Some(service(&closed)));
    assert_refused(
        &record(&router, &h.alice).await,
        StatusCode::BAD_GATEWAY,
        "service_failed",
    );
}

#[tokio::test]
async fn a_redirect_never_carries_the_recording_to_another_host() {
    let other = Speech::start(vec![Answer::Text]).await;
    let (h, speech, router) = stage(vec![Answer::Redirect(other.base_url.clone())]).await;
    assert_refused(
        &record(&router, &h.alice).await,
        StatusCode::BAD_GATEWAY,
        "service_failed",
    );
    assert_eq!(speech.calls(), 1);
    assert_eq!(other.calls(), 0, "the redirect target received the request");
}

#[tokio::test]
async fn the_time_limit_ends_the_call_and_frees_the_slot() {
    let h = harness(vec![], false).await;
    let speech = Speech::start(vec![Answer::Hold, Answer::Text]).await;
    let mut service = service(&speech.base_url);
    assert_eq!(service.time_limit, Duration::from_secs(60));
    service.time_limit = Duration::from_millis(300);
    let router = mount(&h, Some(service));
    assert_refused(
        &record(&router, &h.alice).await,
        StatusCode::GATEWAY_TIMEOUT,
        "timeout",
    );
    wait_until("the call outlived its time limit", || {
        speech.state.hung_up.load(Ordering::SeqCst)
    })
    .await;
    assert_eq!(record(&router, &h.alice).await.0, StatusCode::OK);
}

#[tokio::test]
async fn a_stalled_upload_gives_its_slot_back_before_the_time_limit() {
    let h = harness(vec![], false).await;
    let speech = Speech::start(vec![Answer::Text]).await;
    let mut service = service(&speech.base_url);
    assert_eq!(service.upload_idle_limit, Duration::from_secs(10));
    service.upload_idle_limit = Duration::from_millis(200);
    let router = mount(&h, Some(service));
    let stalled = Body::from_stream(
        futures_util::stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(AUDIO))])
            .chain(futures_util::stream::pending()),
    );
    let answer = tokio::time::timeout(
        Duration::from_secs(20),
        send(&router, request(&h.alice, "audio/webm", stalled)),
    )
    .await
    .expect("the stalled upload kept its slot");
    assert_refused(&answer, StatusCode::GATEWAY_TIMEOUT, "timeout");
    assert_eq!(speech.calls(), 0);
    assert_eq!(record(&router, &h.alice).await.0, StatusCode::OK);
}

#[tokio::test]
async fn a_slow_but_steady_upload_outlives_the_idle_limit() {
    let h = harness(vec![], false).await;
    let speech = Speech::start(vec![Answer::Text]).await;
    let mut service = service(&speech.base_url);
    let idle_limit = Duration::from_secs(1);
    service.upload_idle_limit = idle_limit;
    let router = mount(&h, Some(service));
    let started = std::time::Instant::now();
    let steady = Body::from_stream(futures_util::stream::iter(0..8).then(|index| async move {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let piece: &'static [u8] = if index == 0 { AUDIO } else { b"more" };
        Ok::<_, std::io::Error>(Bytes::from_static(piece))
    }));
    let answer = send(&router, request(&h.alice, "audio/webm", steady)).await;
    assert_eq!(answer.0, StatusCode::OK);
    assert!(started.elapsed() > idle_limit);
}

#[tokio::test]
async fn one_person_has_one_transcription_at_a_time() {
    let (h, speech, router) = stage(vec![Answer::Hold]).await;
    let first = record_in_background(&router, &h.alice);
    speech.wait_for_calls(1).await;
    // A server slot is still free, so only the per-person limit says no.
    assert_refused(
        &record(&router, &h.alice).await,
        StatusCode::SERVICE_UNAVAILABLE,
        "busy",
    );
    assert_eq!(speech.calls(), 1);
    let other_person = record_in_background(&router, &h.walt);
    speech.wait_for_calls(2).await;

    speech.state.gate.add_permits(3);
    assert_eq!(first.await.unwrap().0, StatusCode::OK);
    assert_eq!(other_person.await.unwrap().0, StatusCode::OK);
    assert_eq!(record(&router, &h.alice).await.0, StatusCode::OK);
}

#[tokio::test]
async fn the_server_has_two_transcriptions_at_a_time() {
    let (h, speech, router) = stage(vec![Answer::Hold]).await;
    let running = [
        record_in_background(&router, &h.alice),
        record_in_background(&router, &h.walt),
    ];
    speech.wait_for_calls(2).await;
    // A third person, whose own slot is free. The body stays unread.
    let pulled = Arc::new(AtomicUsize::new(0));
    assert_refused(
        &send(
            &router,
            request(&h.root, "audio/webm", counted_body(4, &pulled)),
        )
        .await,
        StatusCode::SERVICE_UNAVAILABLE,
        "busy",
    );
    assert_eq!(pulled.load(Ordering::SeqCst), 0);
    assert_eq!(speech.calls(), 2);

    speech.state.gate.add_permits(3);
    for call in running {
        assert_eq!(call.await.unwrap().0, StatusCode::OK);
    }
    assert_eq!(record(&router, &h.root).await.0, StatusCode::OK);
}

/// Over a real socket, as a closed tab does it.
#[tokio::test]
async fn a_closed_connection_cancels_the_call() {
    let (h, speech, router) = stage(vec![Answer::Hold, Answer::Text]).await;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let served = router.clone();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, served).await;
    });
    let mut client = tokio::net::TcpStream::connect(addr).await.unwrap();
    let head = format!(
        "POST {ROUTE} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: audio/webm\r\n\
         Cookie: {SESSION_COOKIE}={}; {CSRF_COOKIE}={csrf}\r\n{CSRF_HEADER}: {csrf}\r\n\
         Content-Length: {}\r\n\r\n",
        h.alice.session,
        AUDIO.len(),
        csrf = h.alice.csrf,
    );
    client.write_all(head.as_bytes()).await.unwrap();
    client.write_all(AUDIO).await.unwrap();
    speech.wait_for_calls(1).await;
    // Still open: the held call must not have been dropped by anything else.
    let mut byte = [0_u8; 1];
    let early = tokio::time::timeout(Duration::from_millis(100), client.read(&mut byte)).await;
    assert!(early.is_err(), "answered before the service did");
    assert!(!speech.state.hung_up.load(Ordering::SeqCst));

    drop(client);
    wait_until("closing the connection did not cancel the call", || {
        speech.state.hung_up.load(Ordering::SeqCst)
    })
    .await;
    assert_eq!(record(&router, &h.alice).await.0, StatusCode::OK);
    server.abort();
}

/// Renders every event, at every level, into one string.
#[derive(Clone, Default)]
pub(super) struct Captured(pub(super) Arc<Mutex<String>>);

struct Fields<'a>(&'a mut String);

impl tracing::field::Visit for Fields<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        let _ = write!(self.0, " {field}={value:?}");
    }
}

impl tracing::Subscriber for Captured {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        span.record(&mut Fields(&mut self.0.lock().unwrap()));
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, values: &tracing::span::Record<'_>) {
        values.record(&mut Fields(&mut self.0.lock().unwrap()));
    }
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        let mut line = String::new();
        event.record(&mut Fields(&mut line));
        line.push('\n');
        self.0.lock().unwrap().push_str(&line);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[tokio::test]
async fn the_log_has_size_duration_and_outcome_and_nothing_else() {
    let captured = Captured::default();
    // The test runtime has one thread, so this covers the server side too.
    // `cargo test` runs the suite in one process: with a second live dispatch
    // another test cannot pin this callsite as disabled, and the rebuild heals
    // one already pinned.
    let _companion = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    let guard = tracing::subscriber::set_default(captured.clone());
    tracing::callsite::rebuild_interest_cache();
    let h = harness(vec![], false).await;
    let other = Speech::start(vec![Answer::Text]).await;
    for (answer, outcome) in [
        (Answer::Text, "ok"),
        (Answer::Status(503), "busy"),
        (Answer::Status(500), "service_failed"),
        (Answer::Redirect(other.base_url.clone()), "service_failed"),
    ] {
        captured.0.lock().unwrap().clear();
        let (_speech, router) = stage_on(&h, vec![answer]).await;
        record(&router, &h.alice).await;
        let log = captured.0.lock().unwrap().clone();
        let lines: Vec<_> = log
            .lines()
            .filter(|line| line.contains("assistant transcription finished"))
            .collect();
        assert_eq!(lines.len(), 1, "{log}");
        assert!(lines[0].contains(&format!("bytes={}", AUDIO.len())));
        assert!(lines[0].contains("elapsed_ms="));
        assert!(lines[0].contains(&format!("outcome=\"{outcome}\"")));
        for secret in [KEY, UPSTREAM_MESSAGE, TRANSCRIPT, "recording-canary"] {
            assert!(!log.contains(secret), "{secret} reached the log: {log}");
        }
    }

    // A cancelled call still leaves its line.
    captured.0.lock().unwrap().clear();
    let (speech, router) = stage_on(&h, vec![Answer::Hold]).await;
    let call = record_in_background(&router, &h.alice);
    speech.wait_for_calls(1).await;
    call.abort();
    let _ = call.await;
    assert!(captured.0.lock().unwrap().contains("outcome=\"cancelled\""));

    // An upload that stops halfway reports the bytes that did arrive.
    captured.0.lock().unwrap().clear();
    let mut stalling = service(&other.base_url);
    stalling.upload_idle_limit = Duration::from_millis(200);
    let router = mount(&h, Some(stalling));
    let half = Body::from_stream(
        futures_util::stream::iter([Ok::<_, std::io::Error>(Bytes::from_static(AUDIO))])
            .chain(futures_util::stream::pending()),
    );
    send(&router, request(&h.alice, "audio/webm", half)).await;
    let log = captured.0.lock().unwrap().clone();
    assert!(log.contains(&format!("bytes={}", AUDIO.len())), "{log}");
    assert!(log.contains("outcome=\"timeout\""), "{log}");
    drop(guard);
}
