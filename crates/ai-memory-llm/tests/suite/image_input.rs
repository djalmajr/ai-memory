//! Images in a user message: what each provider puts on the wire, who refuses
//! them, how the wrappers carry them, and that no error, log line or health
//! snapshot ever holds image data.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use ai_memory_llm::auth::{CodexAuth, CopilotAuth, CursorAuth, VertexAuth};
use ai_memory_llm::{
    AdmittedLlmProvider, AnthropicProvider, BedrockProvider, Candidate, ChatImage, ChatMessage,
    ChatRequest, ChatResponse, CodexProvider, CopilotProvider, CursorAgentProvider, DeltaStream,
    FallbackLlmProvider, GeminiProvider, ImageMediaType, LlmError, LlmOperationId, LlmProvider,
    LlmResult, OpenAiCompatProvider, OpenAiOAuthProvider, OpenAiOAuthToken, OpenAiProvider,
    OpenCodeProvider, ProviderHealth, interactive_lane,
};
use async_trait::async_trait;
use futures_util::StreamExt as _;
use secrecy::SecretString;
use serde_json::{Value, json};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Bytes whose base64 uses `+`, `/` and padding.
const BYTES: [u8; 5] = [1, 2, 3, 0xfb, 0xff];
const BASE64: &str = "AQID+/8=";

fn user_with_images(text: &str, images: Vec<ChatImage>) -> ChatRequest {
    ChatRequest {
        system: Some("Be brief.".into()),
        messages: vec![
            ChatMessage::user("before"),
            ChatMessage::assistant("ok"),
            ChatMessage::user(text).with_images(images),
        ],
        max_tokens: 64,
        temperature: None,
    }
}

fn request() -> ChatRequest {
    user_with_images(
        "What is this?",
        vec![
            ChatImage::new(ImageMediaType::Png, BYTES),
            ChatImage::new(ImageMediaType::Webp, [0u8, 0, 0]),
        ],
    )
}

fn schema() -> Value {
    json!({"type": "object", "properties": {"answer": {"type": "string"}}})
}

async fn answering(status: u16, body: String) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(status).set_body_string(body))
        .mount(&server)
        .await;
    server
}

/// One server whose answer the test changes, so a table of cases does not pay
/// for a server and a client each.
#[derive(Clone)]
struct Answer(Arc<Mutex<ResponseTemplate>>);

impl wiremock::Respond for Answer {
    fn respond(&self, _: &wiremock::Request) -> ResponseTemplate {
        self.0.lock().unwrap().clone()
    }
}

impl Answer {
    async fn server() -> (Self, MockServer) {
        let answer = Self(Arc::new(Mutex::new(ResponseTemplate::new(500))));
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(answer.clone())
            .mount(&server)
            .await;
        (answer, server)
    }

    fn set(&self, status: u16, body: impl Into<String>) {
        *self.0.lock().unwrap() = ResponseTemplate::new(status)
            .insert_header("Retry-After", "7")
            .set_body_string(body);
    }
}

async fn calls(server: &MockServer) -> usize {
    server.received_requests().await.unwrap().len()
}

async fn sent(server: &MockServer) -> Vec<Value> {
    server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|r| serde_json::from_slice(&r.body).unwrap())
        .collect()
}

fn openai(server: &MockServer) -> OpenAiProvider {
    OpenAiProvider::new(SecretString::from("k"), "gpt-5.6-luna")
        .unwrap()
        .with_base_url(server.uri())
}

fn compat(server: &MockServer, strict: bool) -> OpenAiCompatProvider {
    OpenAiCompatProvider::new(server.uri(), None, "local-vl")
        .unwrap()
        .with_strict(strict)
}

fn anthropic(server: &MockServer) -> AnthropicProvider {
    AnthropicProvider::new(SecretString::from("k"), "claude-opus-5-6")
        .unwrap()
        .with_base_url(server.uri())
}

fn chat_reply() -> String {
    json!({
        "model": "m",
        "choices": [{"message": {"content": "{\"answer\":\"cat\"}"}, "finish_reason": "stop"}],
    })
    .to_string()
}

/// The last message, as the Chat Completions reference shows it.
fn openai_parts() -> Value {
    json!({"role": "user", "content": [
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{BASE64}")}},
        {"type": "image_url", "image_url": {"url": "data:image/webp;base64,AAAA"}},
    ]})
}

#[tokio::test]
async fn openai_sends_image_url_parts_plain_structured_and_streamed() {
    let server = answering(200, chat_reply()).await;
    let provider = openai(&server);
    assert!(provider.supports_images());
    provider.complete(request()).await.unwrap();
    provider
        .complete_structured_raw(request(), schema())
        .await
        .unwrap();
    let mut stream = LlmProvider::complete_stream(&provider, request())
        .await
        .unwrap();
    assert_eq!(stream.next().await.unwrap().unwrap(), r#"{"answer":"cat"}"#);

    let bodies = sent(&server).await;
    assert_eq!(bodies.len(), 3);
    for body in &bodies {
        assert_eq!(body["messages"][1]["content"], "before");
        assert_eq!(body["messages"][3], openai_parts());
    }
    assert!(bodies[1]["response_format"].is_object());
}

#[tokio::test]
async fn openai_compat_sends_image_url_parts_plain_structured_and_streamed() {
    let server = answering(200, chat_reply()).await;
    for strict in [true, false] {
        let provider = compat(&server, strict);
        assert!(provider.supports_images());
        provider.complete(request()).await.unwrap();
        provider
            .complete_structured_raw(request(), schema())
            .await
            .unwrap();
        drop(provider.complete_stream(request()).await.unwrap());
    }
    let bodies = sent(&server).await;
    assert_eq!(bodies.len(), 6);
    for body in &bodies {
        assert_eq!(body["messages"][3], openai_parts());
    }
    assert_eq!(bodies[2]["stream"], true);
}

/// The tolerant retry after a rejected `response_format` is a second request:
/// it must carry the image too.
#[tokio::test]
async fn the_compat_tolerant_retry_keeps_the_image() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_string("response_format unsupported"))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_string(chat_reply()))
        .mount(&server)
        .await;
    compat(&server, true)
        .complete_structured_raw(request(), schema())
        .await
        .unwrap();
    let bodies = sent(&server).await;
    assert_eq!(bodies.len(), 2);
    assert_eq!(bodies[1]["messages"][3], openai_parts());
}

#[tokio::test]
async fn anthropic_sends_base64_image_blocks_plain_structured_and_streamed() {
    let reply =
        json!({"model": "m", "content": [{"type": "text", "text": "{\"answer\":\"cat\"}"}]});
    let server = answering(200, reply.to_string()).await;
    let provider = anthropic(&server);
    assert!(provider.supports_images());
    provider.complete(request()).await.unwrap();
    provider
        .complete_structured_raw(request(), schema())
        .await
        .unwrap();
    drop(provider.complete_stream(request()).await.unwrap());

    let bodies = sent(&server).await;
    assert_eq!(bodies.len(), 3);
    for body in &bodies {
        assert_eq!(body["messages"][0]["content"], "before");
        assert_eq!(
            body["messages"][2],
            json!({"role": "user", "content": [
                {"type": "image", "source":
                    {"type": "base64", "media_type": "image/png", "data": BASE64}},
                {"type": "image", "source":
                    {"type": "base64", "media_type": "image/webp", "data": "AAAA"}},
                {"type": "text", "text": "What is this?"},
            ]})
        );
    }
    assert!(bodies[1]["tools"].is_array());
}

/// An image with no question has no text part: the Anthropic API rejects an
/// empty text block.
#[tokio::test]
async fn an_image_without_text_sends_no_empty_text_part() {
    let server = answering(400, "no".into()).await;
    let ask = || user_with_images("", vec![ChatImage::new(ImageMediaType::Jpeg, BYTES)]);
    let _ = openai(&server).complete(ask()).await;
    let _ = anthropic(&server).complete(ask()).await;
    let bodies = sent(&server).await;
    assert_eq!(
        bodies[0]["messages"][3]["content"],
        json!([{"type": "image_url",
            "image_url": {"url": format!("data:image/jpeg;base64,{BASE64}")}}])
    );
    assert_eq!(
        bodies[1]["messages"][2]["content"],
        json!([{"type": "image", "source":
            {"type": "base64", "media_type": "image/jpeg", "data": BASE64}}])
    );
}

/// Call every entry point of the trait with `request`; return the errors.
async fn errors(provider: &dyn LlmProvider, request: &ChatRequest) -> Vec<LlmError> {
    let id = LlmOperationId::new;
    let mut errors = vec![
        provider.complete(request.clone()).await.err(),
        provider
            .complete_with_operation_id(request.clone(), id())
            .await
            .err(),
        provider
            .complete_structured_raw(request.clone(), schema())
            .await
            .err(),
        provider
            .complete_structured_raw_with_operation_id(request.clone(), schema(), id())
            .await
            .err(),
        provider
            .complete_structured_with_usage(request.clone(), schema(), Some(id()))
            .await
            .err(),
    ];
    errors.push(match provider.complete_stream(request.clone()).await {
        Err(error) => Some(error),
        Ok(mut stream) => loop {
            match stream.next().await {
                Some(Err(error)) => break Some(error),
                Some(Ok(_)) => {}
                None => break None,
            }
        },
    });
    errors
        .into_iter()
        .map(|error| error.expect("every entry point must fail"))
        .collect()
}

fn assert_refused(errors: &[LlmError], label: &str) {
    assert_eq!(errors.len(), 6);
    for error in errors {
        assert!(
            matches!(error, LlmError::ImagesUnsupported(_)),
            "{label}: {error:?}"
        );
        assert_eq!(error.class(), "images-unsupported");
        assert!(!error.is_transient() && !error.should_fail_over());
    }
}

#[tokio::test]
async fn providers_without_image_support_refuse_before_any_network_call() {
    let server = answering(400, "reached the network".into()).await;
    let missing = tempfile::tempdir().unwrap();
    let file = |name: &str| missing.path().join(name);
    let key = || SecretString::from("k");
    let vertex = VertexAuth {
        credentials_file: file("adc.json"),
        project: Some("p".into()),
        location: "global".into(),
    };
    let copilot = CopilotAuth {
        token_file: file("auth.json"),
        github_token: None,
        direct_api_token: Some(key()),
        api_base_url: Some(server.uri()),
    };
    // Codex and OpenAI OAuth cannot be pointed at the mock. Their token is not
    // a valid header value, so none of their requests can leave this machine.
    OpenAiOAuthToken::from_token_response("k\u{1}k", "r", 3_600, None, None)
        .save(&file("oauth.json"))
        .unwrap();
    std::fs::write(
        file("codex.json"),
        json!({"tokens": {"access_token": "k\u{1}k", "account_id": "a"}}).to_string(),
    )
    .unwrap();
    let codex = CodexAuth {
        auth_file: file("codex.json"),
        executable: file("codex"),
    };
    let providers: Vec<Box<dyn LlmProvider>> = vec![
        Box::new(
            GeminiProvider::new(key(), "gemini-3.5-flash")
                .unwrap()
                .with_base_url(server.uri()),
        ),
        Box::new(
            GeminiProvider::new_vertex(vertex, "gemini-3.5-flash")
                .unwrap()
                .with_base_url(server.uri()),
        ),
        Box::new(BedrockProvider::new(key(), "global.openai.gpt-6-luna", server.uri()).unwrap()),
        Box::new(CopilotProvider::new(copilot, "gpt-5").unwrap()),
        Box::new(CodexProvider::new(codex, "gpt-5.6-luna").unwrap()),
        Box::new(OpenAiOAuthProvider::new(file("oauth.json"), "gpt-5.6-luna").unwrap()),
        Box::new(
            OpenCodeProvider::new(key(), "kimi-k2")
                .unwrap()
                .with_base_url(server.uri()),
        ),
        Box::new(CursorAgentProvider::new(
            CursorAuth::new(file("agent"), PathBuf::from(missing.path()), &[]),
            "auto",
        )),
    ];
    for provider in &providers {
        let label = provider.name();
        assert!(!provider.supports_images(), "{label}");
        let refused = errors(provider.as_ref(), &request()).await;
        assert_refused(&refused, label);
        assert!(refused[0].to_string().contains(label), "{}", refused[0]);
        assert!(refused[0].to_string().contains(provider.model()));
    }
    assert!(
        sent(&server).await.is_empty(),
        "a refusal reached the network"
    );

    // Control: without images each one gets past the refusal.
    let text = user_with_images("hi", vec![]);
    for provider in &providers {
        for error in errors(provider.as_ref(), &text).await {
            assert!(!matches!(error, LlmError::ImagesUnsupported(_)), "{error}");
        }
    }
    assert!(calls(&server).await > 0);
}

#[tokio::test]
async fn an_image_on_an_assistant_message_is_refused_not_dropped() {
    let server = answering(400, "reached the network".into()).await;
    let mut request = request();
    request.messages[1].images = vec![ChatImage::new(ImageMediaType::Png, BYTES)];
    for provider in [
        Box::new(openai(&server)) as Box<dyn LlmProvider>,
        Box::new(compat(&server, true)),
        Box::new(compat(&server, false)),
        Box::new(anthropic(&server)),
    ] {
        assert_refused(&errors(provider.as_ref(), &request).await, provider.name());
    }
    assert_eq!(calls(&server).await, 0);
}

#[test]
fn debug_shows_the_size_and_never_the_bytes() {
    let image = ChatImage::new(ImageMediaType::Png, vec![0xabu8; 4_321]);
    assert_eq!(
        format!("{image:?}"),
        "ChatImage { media_type: Png, size: 4321, .. }"
    );
    let request = format!("{:?}", user_with_images("q", vec![image]));
    assert!(request.contains("size: 4321"), "{request}");
    assert!(!request.contains("171, 171"), "{request}");
}

/// 3 KiB of varied bytes and their base64, computed by the `base64` crate.
fn big_image() -> (ChatImage, String) {
    use base64::Engine as _;
    let bytes: Vec<u8> = (0..3_072u32).map(|n| (n * 7 + n / 251) as u8).collect();
    let encoded = base64::engine::general_purpose::STANDARD.encode(&bytes);
    (ChatImage::new(ImageMediaType::Png, bytes), encoded)
}

/// Whether any piece of `encoded` is in `text`: a leaked run of 16 characters
/// or more always holds one of these aligned 8-character pieces.
fn leaks(text: &str, encoded: &str) -> bool {
    let text = text.replace('\\', "");
    encoded
        .as_bytes()
        .chunks_exact(8)
        .any(|piece| text.contains(std::str::from_utf8(piece).unwrap()))
}

/// What replaces the provider's text, spelled out.
const WITHHELD: &str = r#"{"error":{"message":"content withheld: the request carried images"}}"#;

fn image_providers(server: &MockServer) -> [Box<dyn LlmProvider>; 4] {
    [
        Box::new(openai(server)),
        Box::new(compat(server, false)),
        Box::new(compat(server, true)),
        Box::new(anthropic(server)),
    ]
}

/// An echo is replaced whole, however the provider encoded it: the exact text
/// leaves no room for a piece of the image.
#[rstest::rstest]
#[tokio::test]
async fn an_image_echoed_by_the_provider_stays_out_of_every_error(
    #[values(400, 422, 429, 500, 503)] status: u16,
) {
    let (image, encoded) = big_image();
    let bytes = &(0..3_072u32)
        .map(|n| (n * 7 + n / 251) as u8)
        .collect::<Vec<u8>>()[600..900];
    let part = &encoded[800..1200];
    let wrapped = |every: usize| {
        let pieces: Vec<_> = part.as_bytes().chunks(every).collect();
        String::from_utf8(pieces.join(&b'\n')).unwrap()
    };
    let hex = |separator: &str| {
        let pairs: Vec<_> = bytes.iter().map(|b| format!("{b:02x}")).collect();
        pairs.join(separator)
    };
    let echoes = [
        part.to_string(),
        format!("data:image/png;base64,{part}"),
        format!(r"data:image\/png;base64,{}", part.replace('/', "\\/")),
        part.replace('+', "-").replace('/', "_"),
        part.replace('+', "%2B").replace('/', "%2F"),
        part.replace('+', "&#43;").replace('/', "&#x2F;"),
        wrapped(76),
        wrapped(20),
        format!("data:image/png;base64,{}", wrapped(20)),
        hex(""),
        hex(" "),
        hex("\\x"),
        format!(r#"{{"type":"Buffer","data":{bytes:?}}}"#),
        bytes.escape_ascii().to_string(),
    ];
    let (answer, server) = Answer::server().await;
    let providers = image_providers(&server);
    for echo in echoes {
        for body in [
            format!("bad url {echo}"),
            json!({"error": {"message": format!("bad url {echo}")}}).to_string(),
            json!({"error": echo}).to_string(),
        ] {
            answer.set(status, body);
            for provider in &providers {
                let asked = user_with_images("q", vec![image.clone()]);
                for error in errors(provider.as_ref(), &asked).await {
                    let label = provider.name();
                    assert_eq!(
                        error.to_string(),
                        format!("provider error {status}: {WITHHELD}"),
                        "{label}"
                    );
                    assert_eq!(error.http_status(), Some(status), "{label}");
                }
            }
        }
    }
}

/// A 200 the client cannot read: serde quotes the value it did not expect, and
/// a stream reports its error in an event.
#[tokio::test]
async fn an_image_echoed_in_a_200_stays_out_of_every_error() {
    let (image, encoded) = big_image();
    let asked = user_with_images("q", vec![image]);
    for body in [
        format!(r#"{{"model":"m","choices":"{encoded}","content":"{encoded}"}}"#),
        format!("event: error\ndata: bad url {encoded}\n\n"),
        format!("data: {{\"error\":{{\"message\":\"bad url {encoded}\"}}}}\n\n"),
        format!("data: {{\"choices\":\"{encoded}\"}}\n\n"),
    ] {
        let server = answering(200, body).await;
        for provider in image_providers(&server) {
            for error in errors(provider.as_ref(), &asked).await {
                let shown = format!("{error} {error:?}");
                assert!(
                    shown.contains("content withheld") || error.class() == "truncated-response",
                    "{shown}"
                );
                assert!(!leaks(&shown, &encoded), "{}: {shown}", provider.name());
            }
        }
    }
}

/// The endpoint chooses where a redirect goes, and a transport error names it.
#[tokio::test]
async fn an_image_echoed_in_a_redirect_stays_out_of_the_error() {
    let (image, encoded) = big_image();
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(307)
                .insert_header("Location", format!("/{}", &encoded[..400]).as_str()),
        )
        .mount(&server)
        .await;
    for provider in image_providers(&server) {
        for (images, leaked) in [(vec![image.clone()], false), (vec![], true)] {
            for error in errors(provider.as_ref(), &user_with_images("q", images)).await {
                assert!(matches!(error, LlmError::Http(_)), "{error:?}");
                let shown = format!("{error} {error:?}");
                assert_eq!(leaks(&shown, &encoded), leaked, "{shown}");
            }
        }
    }
}

/// The reply names its own model, and a truncated or empty one is reported
/// with a model name.
#[tokio::test]
async fn an_image_echoed_as_the_model_name_stays_out_of_every_error() {
    let (image, encoded) = big_image();
    for (finish, content) in [("length", "x"), ("stop", ""), ("stop", "no object")] {
        let reply = json!({
            "model": encoded,
            "choices": [{"message": {"content": content}, "finish_reason": finish}],
        });
        let server = answering(200, reply.to_string()).await;
        for strict in [false, true] {
            let error = compat(&server, strict)
                .complete_structured_raw(user_with_images("q", vec![image.clone()]), schema())
                .await
                .unwrap_err();
            let shown = format!("{error} {error:?}");
            assert!(!leaks(&shown, &encoded), "{shown}");
        }
    }
}

/// Only a plain identifier survives from the provider's error.
#[tokio::test]
async fn an_error_type_or_code_is_kept_only_when_it_is_a_plain_identifier() {
    let (image, encoded) = big_image();
    let asked = user_with_images("q", vec![image]);
    let long = "word_".repeat(12);
    let (answer, server) = Answer::server().await;
    let providers = image_providers(&server);
    for (value, kept) in [
        (json!("invalid_request_error"), true),
        (json!("llm_cold_prefill_capacity"), true),
        (json!("invalid_base64_image"), true),
        (json!(422), true),
        (json!(encoded), false),
        (json!(&encoded[..12]), false),
        (json!(format!("invalid_{}", &encoded[..12])), false),
        (json!(format!("data:image/png;base64,{encoded}")), false),
        (json!(format!("base64_{}", &encoded[40..60])), false),
        (json!("AAcOFRwjKjE"), false),
        (json!("89504e470d0a1a0a"), false),
        (json!("abcdefghijklmnopq"), false),
        (json!("invalid request"), false),
        (json!(format!("{long}end")), false),
        (json!(""), false),
        (json!(1_234_567_890_123_u64), false),
        (json!([137, 80, 78, 71]), false),
        (json!({"data": encoded}), false),
    ] {
        for key in ["type", "code"] {
            let body = json!({"error": {key: value, "message": "m", "param": encoded}});
            answer.set(422, body.to_string());
            let mut expected = json!({"message": "content withheld: the request carried images"});
            if kept {
                expected[key] = value.clone();
            }
            for provider in &providers {
                let error = provider.complete(asked.clone()).await.unwrap_err();
                let LlmError::Provider { body, .. } = error else {
                    panic!("{error:?}");
                };
                let shown: Value = serde_json::from_str(&body).unwrap();
                assert_eq!(shown, json!({ "error": expected }), "{key} {value}");
            }
        }
    }
}

/// A gateway that could not check the quota is a refusal, and an exhausted
/// quota stays one, whatever the length of the body or what it quotes.
#[tokio::test]
async fn quota_is_classified_on_the_whole_body_with_and_without_images() {
    let (image, encoded) = big_image();
    let words = "word ".repeat(300);
    let quoted = format!("req \"data:image/png;base64,{}\"", &encoded[..100]);
    let cases = [
        ("quota_unavailable", "monthly quota".to_string(), false),
        (
            "quota_unavailable",
            format!("{quoted} monthly quota"),
            false,
        ),
        ("quota_unavailable", format!("monthly quota {words}"), false),
        ("insufficient_quota", "no".to_string(), true),
        ("server_error", "monthly quota".to_string(), true),
        ("server_error", format!("{quoted} monthly quota"), true),
        ("server_error", format!("monthly quota {words}"), true),
    ];
    let (answer, server) = Answer::server().await;
    let [openai, compat, strict, anthropic] = image_providers(&server);
    for (kind, message, exhausted) in cases {
        // Written by hand: the message comes first, so a cut loses the type.
        let message = Value::from(message);
        let body = format!(r#"{{"error":{{"message":{message},"type":"{kind}"}}}}"#);
        for status in [429, 503] {
            answer.set(status, &body);
            for images in [vec![], vec![image.clone()]] {
                let label = format!("{status} images={} {body:.90}", images.len());
                let asked = user_with_images("q", images);
                for provider in [&openai, &compat, &strict] {
                    for error in errors(provider.as_ref(), &asked).await {
                        assert_eq!(error.is_quota_exhausted(), exhausted, "{label}");
                        let refused = !exhausted && status == 503;
                        assert_eq!(error.is_fast_retryable(), refused, "{label}");
                        assert_eq!(error.should_fail_over(), refused || exhausted, "{label}");
                        assert_eq!(error.is_ambiguous_delivery(), exhausted && status == 503);
                        assert_eq!(error.is_provider_unavailable(), refused, "{label}");
                        assert_eq!(error.is_transient(), !exhausted, "{label}");
                        assert_eq!(error.retry_after().unwrap().as_secs(), 7, "{label}");
                        let replay = (!exhausted && status == 429).then_some(7);
                        assert_eq!(error.retry_after_secs(), replay, "{label}");
                        let class = match (exhausted, status) {
                            (true, _) => "quota-exhausted",
                            (false, 503) => "capacity",
                            (false, _) => "rate_limit",
                        };
                        assert_eq!(error.class(), class, "{label}");
                    }
                }
                for error in errors(anthropic.as_ref(), &asked).await {
                    assert_eq!(error.is_quota_exhausted(), exhausted, "anthropic {label}");
                }
            }
        }
    }
}

/// With images nothing of the body is kept, so what lies past the 1 KiB cut
/// still counts.
#[tokio::test]
async fn with_images_a_reason_past_the_cut_still_classifies_the_error() {
    let (image, _) = big_image();
    let asked = user_with_images("q", vec![image]);
    let far = "word ".repeat(300);

    let (answer, server) = Answer::server().await;
    let providers = image_providers(&server);
    let text = user_with_images("q", vec![]);
    for status in [400, 401, 429, 503] {
        answer.set(status, format!("{far} your credit balance is too low"));
        for provider in &providers {
            let label = format!("{} {status}", provider.name());
            for error in errors(provider.as_ref(), &asked).await {
                assert!(error.is_quota_exhausted(), "{label}: {error}");
                assert_eq!(error.retry_after_secs(), None, "no replay of a 429");
            }
            // Control: without images only the shown 1 KiB counts, as always.
            for error in errors(provider.as_ref(), &text).await {
                assert!(!error.is_quota_exhausted(), "{label}: {error}");
                let replay = (status == 429 && provider.name() != "anthropic").then_some(7);
                assert_eq!(error.retry_after_secs(), replay, "{label}");
            }
        }
    }

    // A rejected `response_format` sends the strict call to the tolerant one.
    for (reason, sent) in [("response_format is not supported", 2), ("bad", 1)] {
        let server = answering(400, format!("{far} {reason}")).await;
        compat(&server, true)
            .complete_structured_raw(asked.clone(), schema())
            .await
            .unwrap_err();
        assert_eq!(calls(&server).await, sent, "{reason}");
    }
}

/// A refusal inside a stream holds none of the provider's text either.
#[tokio::test]
async fn a_stream_refusal_with_images_is_still_a_refusal() {
    let (image, encoded) = big_image();
    for kind in ["llm_media_capacity", "quota_unavailable"] {
        let message = format!("\"{encoded}\" monthly quota");
        let error = json!({"error": {"type": kind, "message": message}});
        let server = answering(200, format!("data: {error}\n\n")).await;
        let mut stream = compat(&server, false)
            .complete_stream(user_with_images("q", vec![image.clone()]))
            .await
            .unwrap();
        let error = stream.next().await.unwrap().unwrap_err();
        assert!(error.is_fast_retryable(), "{error:?}");
        assert_eq!(error.is_quota_exhausted(), kind != "quota_unavailable");
        assert!(error.to_string().contains(kind), "{error}");
        assert!(!leaks(&format!("{error:?}"), &encoded), "{error:?}");
    }
}

type Reply = Box<dyn Fn() -> LlmResult<String> + Send + Sync>;

/// A provider that records what reaches it.
struct Recorder {
    images: bool,
    reply: Reply,
    seen: Mutex<Vec<ChatRequest>>,
}

impl Recorder {
    fn new(
        images: bool,
        reply: impl Fn() -> LlmResult<String> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            images,
            reply: Box::new(reply),
            seen: Mutex::default(),
        })
    }

    /// How many images each received request carried.
    fn received(&self) -> Vec<usize> {
        let seen = self.seen.lock().unwrap();
        seen.iter().map(ChatRequest::image_count).collect()
    }

    fn answer(&self, request: ChatRequest) -> LlmResult<String> {
        self.seen.lock().unwrap().push(request);
        (self.reply)()
    }
}

#[async_trait]
impl LlmProvider for Recorder {
    fn name(&self) -> &'static str {
        "recorder"
    }

    fn model(&self) -> &str {
        "m"
    }

    fn supports_images(&self) -> bool {
        self.images
    }

    async fn complete(&self, request: ChatRequest) -> LlmResult<ChatResponse> {
        Ok(ChatResponse {
            text: self.answer(request)?,
            usage: None,
            model: "m".into(),
        })
    }

    async fn complete_structured_raw(
        &self,
        request: ChatRequest,
        _schema: Value,
    ) -> LlmResult<Value> {
        Ok(json!({"answer": self.answer(request)?}))
    }

    async fn complete_stream(&self, request: ChatRequest) -> LlmResult<DeltaStream> {
        let text = self.answer(request)?;
        Ok(Box::pin(futures_util::stream::iter([Ok(text)])))
    }
}

fn ok() -> LlmResult<String> {
    Ok("cat".into())
}

fn capacity() -> LlmResult<String> {
    Err(LlmError::Capacity {
        body: "full".into(),
        retry_after_secs: 1,
    })
}

fn quota() -> LlmResult<String> {
    Err(LlmError::Provider {
        status: 402,
        body: "insufficient_quota".into(),
        retry_after: None,
    })
}

fn chain(candidates: &[&Arc<Recorder>]) -> FallbackLlmProvider {
    FallbackLlmProvider::new(
        candidates
            .iter()
            .map(|c| Candidate::new("recorder", "m", Arc::clone(c) as Arc<dyn LlmProvider>))
            .collect(),
    )
}

/// Run one entry point by index, so each one gets a fresh chain.
async fn call(provider: &dyn LlmProvider, entry: usize, request: ChatRequest) -> LlmResult<()> {
    let id = LlmOperationId::new();
    match entry {
        0 => provider.complete(request).await.map(drop),
        1 => provider
            .complete_with_operation_id(request, id)
            .await
            .map(drop),
        2 => provider
            .complete_structured_with_usage(request, schema(), Some(id))
            .await
            .map(drop),
        3 => provider.complete_stream(request).await.map(drop),
        _ => unreachable!(),
    }
}

#[tokio::test]
async fn an_image_skips_the_reserve_without_support_and_reaches_the_one_with_it() {
    for entry in 0..4 {
        let primary = Recorder::new(true, capacity);
        let blind = Recorder::new(false, ok);
        let sighted = Recorder::new(true, ok);
        let chain = chain(&[&primary, &blind, &sighted]);
        assert!(chain.supports_images());

        call(&chain, entry, request()).await.unwrap();
        assert_eq!(primary.received(), [2], "entry {entry}");
        assert_eq!(blind.received(), [0usize; 0], "entry {entry}");
        assert_eq!(sighted.received(), [2], "entry {entry}");
        let health = chain.candidate_health();
        assert!(health[0].circuit_open_until.is_some());
        assert!(health[1].last_error_at.is_none() && health[1].last_error_class.is_none());
        assert!(health[1].circuit_open_until.is_none() && health[1].last_success_at.is_none());
        assert!(health[2].last_selected);

        // Control: the skip left it in the chain for a text request.
        call(&chain, entry, user_with_images("hi", vec![]))
            .await
            .unwrap();
        assert_eq!(blind.received(), [0], "entry {entry}");
    }
}

#[tokio::test]
async fn an_exhausted_chain_reports_only_the_candidates_that_could_answer() {
    for entry in 0..4 {
        let primary = Recorder::new(true, quota);
        let blind = Recorder::new(false, ok);
        let error = call(&chain(&[&primary, &blind]), entry, request())
            .await
            .unwrap_err();
        assert!(error.is_quota_exhausted(), "entry {entry}: {error}");
        assert!(matches!(
            error,
            LlmError::FallbackQuotaExhausted { attempted: 1, .. }
        ));
        assert!(blind.received().is_empty());
    }
}

/// The chain answers for its primary, both ways.
#[tokio::test]
async fn a_chain_whose_primary_has_no_support_refuses_images() {
    let blind = Recorder::new(false, ok);
    let sighted = Recorder::new(true, ok);
    let chain = chain(&[&blind, &sighted]);
    assert!(!chain.supports_images());
    assert_refused(&errors(&chain, &request()).await, "chain");
    assert!(blind.received().is_empty() && sighted.received().is_empty());
    assert!(chain.candidate_health()[0].last_error_at.is_none());

    chain
        .complete(user_with_images("hi", vec![]))
        .await
        .unwrap();
    assert_eq!(blind.received(), [0]);
}

/// The stack the server builds: health over admission over the provider.
fn stack(inner: &Arc<Recorder>) -> (ProviderHealth, Arc<dyn LlmProvider>) {
    let admitted = AdmittedLlmProvider::new(Arc::clone(inner) as _, None, None)
        .unwrap()
        .with_interactive_lane(1);
    let health = ProviderHealth::default();
    let provider = health.wrap_llm_provider(Arc::new(admitted), "recorder", "m", None);
    (health, provider)
}

#[tokio::test]
async fn health_and_admission_forward_the_capability_and_the_image() {
    for images in [true, false] {
        let inner = Recorder::new(images, ok);
        let (_, provider) = stack(&inner);
        assert_eq!(provider.supports_images(), images);
        assert_eq!(interactive_lane(&provider).supports_images(), images);
    }
    let inner = Recorder::new(true, ok);
    let (_, provider) = stack(&inner);
    for entry in 0..4 {
        call(provider.as_ref(), entry, request()).await.unwrap();
        call(interactive_lane(&provider).as_ref(), entry, request())
            .await
            .unwrap();
    }
    assert_eq!(inner.received(), [2; 8]);
}

#[tokio::test(start_paused = true)]
async fn the_admission_replay_sends_the_image_again() {
    let calls = Arc::new(Mutex::new(0));
    let inner = Recorder::new(true, move || {
        let mut calls = calls.lock().unwrap();
        *calls += 1;
        if *calls == 1 {
            Err(LlmError::RateLimited {
                body: "slow down".into(),
                retry_after_secs: Some(1),
            })
        } else {
            ok()
        }
    });
    let (_, provider) = stack(&inner);
    provider.complete(request()).await.unwrap();
    assert_eq!(inner.received(), [2, 2]);
}

/// A refusal says nothing about the provider: health stays as it was.
#[tokio::test]
async fn a_refused_image_is_not_a_provider_failure() {
    let inner = Recorder::new(false, ok);
    let (health, provider) = stack(&inner);
    let before = serde_json::to_value(health.snapshot()).unwrap();
    assert_refused(&errors(provider.as_ref(), &request()).await, "stack");
    assert!(inner.received().is_empty());
    assert_eq!(serde_json::to_value(health.snapshot()).unwrap(), before);

    // Control: a real call does change it.
    provider
        .complete(user_with_images("hi", vec![]))
        .await
        .unwrap();
    assert_ne!(serde_json::to_value(health.snapshot()).unwrap(), before);
}

/// Admission refuses an image on its own, before the queue.
#[tokio::test]
async fn admission_refuses_an_image_before_taking_a_permit() {
    let inner = Recorder::new(false, ok);
    let admitted = AdmittedLlmProvider::new(Arc::clone(&inner) as _, None, None).unwrap();
    // An unfinished stream holds the only permit.
    let _held = admitted
        .complete_stream(user_with_images("hi", vec![]))
        .await
        .unwrap();
    let refused = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        admitted.complete(request()),
    )
    .await
    .expect("a refusal does not wait for the permit");
    assert!(matches!(refused, Err(LlmError::ImagesUnsupported(_))));
}

/// Four characters a token for the text, 3136 for each image whatever its size.
#[tokio::test]
async fn the_health_estimate_counts_a_fixed_cost_per_image() {
    let estimate = async |images: Vec<ChatImage>| {
        let (health, provider) = stack(&Recorder::new(true, ok));
        provider
            .complete(user_with_images("four", images))
            .await
            .unwrap();
        let snapshot = serde_json::to_value(health.snapshot()).unwrap();
        snapshot["llm_workloads"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w["estimated_input_tokens"].as_u64().unwrap())
            .sum::<u64>()
    };
    let image = |size| ChatImage::new(ImageMediaType::Png, vec![7u8; size]);
    // "Be brief." + "before" + "ok" + "four" = 21 characters.
    assert_eq!(estimate(vec![]).await, 6);
    assert_eq!(estimate(vec![image(1)]).await, 6 + 3_136);
    assert_eq!(estimate(vec![image(1_000_000)]).await, 6 + 3_136);
    assert_eq!(estimate(vec![image(1), image(9)]).await, 6 + 2 * 3_136);
}

#[derive(Clone, Default)]
struct Captured(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Captured {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The whole stack at `TRACE`, against a provider that repeats the image in an
/// error or in a successful answer: neither the logs nor the health snapshot
/// may hold any of it.
#[tokio::test]
async fn logs_and_health_never_hold_image_data() {
    let (image, encoded) = big_image();
    let echo = format!("You sent data:image/png;base64,{encoded}");
    let answer = |content: String| {
        json!({
            "model": encoded,
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "content": [{"type": "text", "text": content}],
        })
        .to_string()
    };
    let object = json!({"answer": echo}).to_string();
    let servers = [
        answering(400, format!("response_format bad url {echo}")).await,
        answering(200, answer(echo.clone())).await,
        answering(200, answer(format!("{echo} {{\"a\": {encoded}}}"))).await,
        answering(200, answer(object)).await,
        answering(200, format!("data: {{\"choices\":\"{encoded}\"}}\n\n")).await,
        answering(
            200,
            format!("data: {{\"choices\":[{{\"delta\":{{\"content\":\"{encoded}\"}}}}]}}\n\n"),
        )
        .await,
    ];
    let log = Captured::default();
    let writer = log.clone();
    let subscriber = || {
        let writer = writer.clone();
        tracing_subscriber::fmt()
            .with_max_level(tracing::Level::TRACE)
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish()
    };
    // The second dispatcher keeps parallel tests from caching a callsite off,
    // as in the capture helper of `fallback.rs`.
    let _companion = tracing::Dispatch::new(subscriber());
    let _guard = tracing::subscriber::set_default(subscriber());
    tracing::callsite::rebuild_interest_cache();

    for (index, server) in servers.iter().enumerate() {
        for provider in [
            Arc::new(openai(server)) as Arc<dyn LlmProvider>,
            Arc::new(compat(server, true)),
            Arc::new(compat(server, false)),
            Arc::new(anthropic(server)),
        ] {
            let chain = FallbackLlmProvider::new(vec![Candidate::new("primary", "m", provider)]);
            let admitted = AdmittedLlmProvider::new(Arc::new(chain), None, None).unwrap();
            let health = ProviderHealth::default();
            let provider = health.wrap_llm_provider(Arc::new(admitted), "primary", "m", None);
            let asked = user_with_images("q", vec![image.clone()]);
            for entry in 0..3 {
                let result = call(provider.as_ref(), entry, asked.clone()).await;
                assert!(index > 0 || result.is_err());
            }
            if let Ok(stream) = provider.complete_stream(asked).await {
                let _ = stream.collect::<Vec<_>>().await;
            }
            let snapshot = serde_json::to_string(&health.snapshot()).unwrap();
            assert!(index > 0 || snapshot.contains("content withheld"));
            assert!(!leaks(&snapshot, &encoded), "{snapshot}");
        }
    }
    let text = || String::from_utf8_lossy(&log.0.lock().unwrap()).into_owned();
    let logged = text();
    for expected in [
        "LLM chat attempt failed",
        "LLM chat attempt completed",
        "rejected response_format",
        "parse-shape mismatch",
        "no balanced JSON object found total_len=",
    ] {
        assert!(logged.contains(expected), "the capture works: {expected}");
    }
    assert!(!leaks(&logged, &encoded));

    // Control: without images the tolerant parser still shows the reply.
    let asked = user_with_images("q", vec![]);
    let _ = compat(&servers[1], false)
        .complete_structured_raw(asked, schema())
        .await;
    assert!(leaks(&text(), &encoded));
}
