//! Integration coverage for `FallbackLlmProvider` against real network
//! failures: a genuine connection-refused may fail over immediately, while
//! a genuine client-side timeout must not duplicate a possibly accepted
//! request on another candidate.

use std::time::Duration;

use ai_memory_llm::types::{ChatRequest, LlmOperationId};
use ai_memory_llm::{Candidate, FallbackLlmProvider, LlmError, LlmProvider, OpenAiCompatProvider};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn compat_provider(
    base_url: impl Into<String>,
    model: &str,
    timeout_secs: u64,
) -> OpenAiCompatProvider {
    OpenAiCompatProvider::new(base_url.into(), None, model)
        .expect("provider builds")
        .with_timeout_secs(timeout_secs)
}

fn ok_response_body(content: &str) -> serde_json::Value {
    serde_json::json!({
        "id": "id",
        "object": "chat.completion",
        "created": 0,
        "model": "second-model",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop",
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 },
    })
}

/// Port 0 can never be listened on, so connecting to it fails inside
/// `connect()` on every platform, producing a real `reqwest::Error` with
/// `.is_connect() == true`. A bound-then-released ephemeral port is racy:
/// another test's mock server can claim it in between and answer.
async fn closed_port_url() -> String {
    "http://127.0.0.1:0/v1".to_owned()
}

#[tokio::test]
async fn a_real_connection_error_advances_to_the_next_candidate() {
    let unreachable_base = closed_port_url().await;
    let working = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_response_body("second answer")))
        .mount(&working)
        .await;

    let first = compat_provider(unreachable_base, "first-model", 5);
    let second = compat_provider(working.uri(), "second-model", 5);
    let chain = FallbackLlmProvider::new(vec![
        Candidate::new("openai-compat", "first-model", std::sync::Arc::new(first)),
        Candidate::new("openai-compat", "second-model", std::sync::Arc::new(second)),
    ]);

    let response = chain
        .complete(ChatRequest::user_prompt("hi"))
        .await
        .expect("a real connection error must advance to the next candidate");
    assert_eq!(response.text, "second answer");
}

#[rstest::rstest]
#[case::all_unreachable(false, "fallback-transport-unreachable")]
#[case::mixed_with_explicit_capacity_503(true, "all-candidates-failed")]
#[tokio::test]
async fn aggregate_retains_transport_outage_through_open_circuits(
    #[case] respond_with_503: bool,
    #[case] expected_class: &str,
) {
    let unreachable = closed_port_url().await;
    let other = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(503)
                .insert_header("Retry-After", "1")
                .set_body_json(serde_json::json!({"error": {"type": "llm_capacity"}})),
        )
        .mount(&other)
        .await;
    let other_url = if respond_with_503 {
        format!("{}/v1", other.uri())
    } else {
        unreachable.clone()
    };
    let chain = FallbackLlmProvider::new(vec![
        Candidate::new(
            "openai-compat",
            "first-model",
            std::sync::Arc::new(compat_provider(unreachable, "first-model", 5)),
        ),
        Candidate::new(
            "openai-compat",
            "second-model",
            std::sync::Arc::new(compat_provider(other_url, "second-model", 5)),
        ),
    ]);

    for attempted in [2, 0] {
        let error = chain
            .complete_structured_raw_with_operation_id(
                ChatRequest::user_prompt("hi"),
                serde_json::json!({"type": "object", "properties": {}}),
                LlmOperationId::new(),
            )
            .await
            .expect_err("the chain cannot answer");
        assert_eq!(error.class(), expected_class);
        assert!(
            error
                .to_string()
                .contains(&format!("after {attempted} candidate(s)"))
        );
        assert!(
            !error.is_transient(),
            "immediate retries must stay disabled"
        );
    }
}

#[tokio::test]
async fn a_real_client_timeout_does_not_fail_over_immediately() {
    let slow = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(ok_response_body("too slow"))
                .set_delay(Duration::from_secs(3)),
        )
        .mount(&slow)
        .await;
    let working = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_response_body("second answer")))
        .mount(&working)
        .await;

    // `with_timeout_secs` only accepts whole seconds, so the mock's
    // artificial delay is set well beyond the 1s client timeout — a real
    // `reqwest::Error::is_timeout() == true`, not a race.
    let first = compat_provider(slow.uri(), "first-model", 1);
    let second = compat_provider(working.uri(), "second-model", 5);
    let chain = FallbackLlmProvider::new(vec![
        Candidate::new("openai-compat", "first-model", std::sync::Arc::new(first)),
        Candidate::new("openai-compat", "second-model", std::sync::Arc::new(second)),
    ]);

    let result = chain.complete(ChatRequest::user_prompt("hi")).await;
    assert!(
        result.is_err(),
        "a timeout may have reached the first model"
    );
    assert!(
        working.received_requests().await.unwrap().is_empty(),
        "the second model must not receive an immediate replay"
    );
}

// Mutation captured: dropping Retry-After before consuming the response
// would make the admission wrapper lose the server's requested delay.
#[tokio::test]
async fn rate_limit_carries_retry_after_from_the_wire() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", "2"))
        .mount(&server)
        .await;
    let provider = compat_provider(server.uri(), "model", 5);
    let error = provider
        .complete(ChatRequest::user_prompt("hi"))
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        LlmError::RateLimited {
            retry_after_secs: Some(2),
            ..
        }
    ));
}

// Mutation captured: Retry-After alone does not prove that the backend never
// accepted a request. The gateway's explicit capacity code is also required.
#[tokio::test]
async fn capacity_requires_gateway_code_and_retry_after_on_the_wire() {
    for (header, code, capacity) in [
        (None, "llm_capacity", false),
        (Some("1"), "llm_capacity", true),
        (Some("1"), "llm_backend_capacity", true),
        (Some("1"), "llm_unavailable", true),
        (Some("1"), "llm_media_capacity", true),
        (Some("1"), "llm_session_capacity", true),
        (Some("1"), "llm_cold_prefill_capacity", true),
        (Some("1"), "quota_unavailable", true),
        (Some("1"), "token_metering_unavailable", false),
        (Some("1"), "generic_failure", false),
    ] {
        let server = MockServer::start().await;
        let mut response =
            ResponseTemplate::new(503).set_body_json(serde_json::json!({"error": {"type": code}}));
        if let Some(value) = header {
            response = response.insert_header("Retry-After", value);
        }
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(response)
            .mount(&server)
            .await;
        let provider = compat_provider(server.uri(), "model", 5);
        let error = provider
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap_err();
        assert_eq!(error.is_fast_retryable(), capacity);
        assert_eq!(error.is_ambiguous_delivery(), !capacity);
    }
}

/// Stream `events` from the primary of a two-candidate chain; return the text or
/// the error, whether the reserve was asked, and the primary's circuit reason.
async fn stream_through_a_chain(
    primary: ResponseTemplate,
) -> (Result<String, LlmError>, bool, Option<String>) {
    use futures_util::StreamExt as _;

    let (first, second) = (MockServer::start().await, MockServer::start().await);
    Mock::given(method("POST"))
        .respond_with(primary)
        .mount(&first)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_string(
            "data: {\"choices\":[{\"delta\":{\"content\":\"reserve\"}}]}\n\ndata: [DONE]\n\n",
        ))
        .mount(&second)
        .await;
    let candidate = |server: &MockServer, model: &'static str| {
        let provider = compat_provider(server.uri(), model, 5);
        Candidate::new("openai-compat", model, std::sync::Arc::new(provider))
    };
    let chain = FallbackLlmProvider::new(vec![
        candidate(&first, "first"),
        candidate(&second, "second"),
    ]);
    let result = match chain.complete_stream(ChatRequest::user_prompt("hi")).await {
        Err(error) => Err(error),
        Ok(mut stream) => {
            let mut text = String::new();
            loop {
                match stream.next().await {
                    Some(Ok(delta)) => text.push_str(&delta),
                    Some(Err(error)) => break Err(error),
                    None => break Ok(text),
                }
            }
        }
    };
    let asked = !second.received_requests().await.unwrap().is_empty();
    let reason = chain.candidate_health().remove(0).circuit_reason;
    (result, asked, reason)
}

/// A refusal reaches the reserve at once and closes the primary for the short
/// cooldown, never the quota one, whether it is a 503 or the first event of a
/// stream that opened with 200.
#[rstest::rstest]
#[case("llm_capacity", "full")]
#[case("llm_backend_capacity", "full")]
#[case("llm_unavailable", "no backend")]
#[case("llm_media_capacity", "full")]
#[case("llm_session_capacity", "full")]
#[case("llm_cold_prefill_capacity", "full")]
// From any other type, this message means an exhausted quota.
#[case("quota_unavailable", "could not check the monthly quota")]
#[tokio::test]
async fn a_refusal_before_delivery_streams_from_the_reserve(
    #[case] kind: &str,
    #[case] message: &str,
) {
    let error = serde_json::json!({"error": {"type": kind, "message": message}});
    for primary in [
        ResponseTemplate::new(503)
            .insert_header("Retry-After", "1")
            .set_body_json(&error),
        ResponseTemplate::new(200).set_body_string(format!("data: {error}\n\n")),
        ResponseTemplate::new(200)
            .set_body_string(format!(": waiting\n\nevent: error\ndata: {error}\n\n")),
    ] {
        let (result, _, reason) = stream_through_a_chain(primary).await;
        assert_eq!(result.unwrap(), "reserve");
        assert_eq!(reason.as_deref(), Some("transient"));
    }
}

/// Once a model has started, or for any other type, the request may have been
/// delivered: the error stays with the caller and no other candidate is asked.
#[rstest::rstest]
#[case::role_then_data(
    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"error\":{\"type\":\"llm_media_capacity\"}}\n\n"
)]
#[case::role_then_event(
    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\nevent: error\ndata: {\"error\":{\"type\":\"llm_media_capacity\"}}\n\n"
)]
#[case::text_then_data(
    "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: {\"error\":{\"type\":\"llm_media_capacity\"}}\n\n"
)]
#[case::text_then_event(
    "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\nevent: error\ndata: {\"error\":{\"type\":\"llm_media_capacity\"}}\n\n"
)]
// A chunk without choices does not take the start back.
#[case::role_then_empty_choices_then_data(
    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choices\":[]}\n\ndata: {\"error\":{\"type\":\"llm_media_capacity\"}}\n\n"
)]
#[case::role_then_empty_choices_then_event(
    "data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\ndata: {\"choices\":[]}\n\nevent: error\ndata: {\"error\":{\"type\":\"llm_media_capacity\"}}\n\n"
)]
#[case::metering_data("data: {\"error\":{\"type\":\"token_metering_unavailable\"}}\n\n")]
#[case::metering_event(
    "event: error\ndata: {\"error\":{\"type\":\"token_metering_unavailable\"}}\n\n"
)]
#[case::other_type("data: {\"error\":{\"type\":\"server_error\"}}\n\n")]
#[case::bare_text("event: error\ndata: llm_media_capacity\n\n")]
#[tokio::test]
async fn a_stream_error_that_is_not_a_refusal_is_never_sent_to_the_reserve(#[case] events: &str) {
    let primary = ResponseTemplate::new(200).set_body_string(events);
    let (result, asked, reason) = stream_through_a_chain(primary).await;
    assert_eq!(result.unwrap_err().class(), "provider");
    assert!(!asked);
    assert_eq!(reason, None);
}

// ---------------------------------------------------------------------------
// Credit / quota exhaustion through real providers built by `build_provider`,
// each answering with its provider's documented out-of-credit body.
// ---------------------------------------------------------------------------

mod quota {
    use ai_memory_llm::types::ChatRequest;
    use ai_memory_llm::{
        Candidate, DEFAULT_QUOTA_COOLDOWN, ExtraHeaders, FallbackLlmProvider, LlmError,
        LlmProvider, ProviderAuth, ProviderChoice, ProviderConfig, build_provider,
    };
    use secrecy::SecretString;
    use wiremock::matchers::{any, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::ok_response_body;

    const ANTHROPIC_CREDIT: &str = r#"{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits."},"request_id":"req_test"}"#;
    const ANTHROPIC_BAD_KEY: &str =
        r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#;
    const OPENAI_INSUFFICIENT_QUOTA: &str = r#"{"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}"#;
    const OPENROUTER_CREDITS: &str = r#"{"error":{"message":"Insufficient credits. Add more using https://openrouter.ai/settings/credits","code":402}}"#;
    const ANTHROPIC_SECRET: &str = "sk-ant-api03-quota-test-secret-0123456789";
    const OPENAI_SECRET: &str = "sk-proj-quota-test-secret-0123456789";

    async fn answering(status: u16, body: &'static str) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(
                ResponseTemplate::new(status).set_body_raw(body.as_bytes(), "application/json"),
            )
            .mount(&server)
            .await;
        server
    }

    async fn answering_ok(text: &str) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(any())
            .respond_with(ResponseTemplate::new(200).set_body_json(ok_response_body(text)))
            .mount(&server)
            .await;
        server
    }

    fn anthropic_ok(text: &str) -> serde_json::Value {
        serde_json::json!({
            "model": "claude-sonnet",
            "content": [{ "type": "text", "text": text }],
            "usage": { "input_tokens": 1, "output_tokens": 1 }
        })
    }

    fn candidate(
        choice: ProviderChoice,
        model: &str,
        auth: ProviderAuth,
        base: String,
    ) -> Candidate {
        let provider = build_provider(ProviderConfig {
            provider: choice,
            model: model.into(),
            auth,
            base_url: Some(base),
            compat_strict: false,
            compat_disable_thinking: false,
            compat_stream: None,
            request_timeout_secs: 5,
            reasoning_effort: None,
            temperature: None,
            extra_headers: ExtraHeaders::default(),
            request_metadata_headers: false,
        })
        .expect("provider builds");
        Candidate::new(choice.name(), model, provider)
    }

    fn anthropic(base: String) -> Candidate {
        candidate(
            ProviderChoice::Anthropic,
            "claude-sonnet",
            ProviderAuth::required_api_key_from_env(
                "ANTHROPIC_API_KEY",
                Some(SecretString::from(ANTHROPIC_SECRET.to_string())),
            ),
            base,
        )
    }

    fn openai(base: String) -> Candidate {
        candidate(
            ProviderChoice::OpenAi,
            "gpt-mini",
            ProviderAuth::required_api_key_from_env(
                "OPENAI_API_KEY",
                Some(SecretString::from(OPENAI_SECRET.to_string())),
            ),
            base,
        )
    }

    fn compat(base: String, model: &str) -> Candidate {
        candidate(
            ProviderChoice::OpenAiCompat,
            model,
            ProviderAuth::optional_api_key_from_env("LLM_API_KEY", None),
            base,
        )
    }

    async fn hits(server: &MockServer) -> usize {
        server
            .received_requests()
            .await
            .expect("mock records")
            .len()
    }

    /// The reported scenario: Anthropic primary out of credit (HTTP 400),
    /// OpenAI fallback healthy. The fallback answers, the primary is not
    /// called again inside the quota window, it is probed once the window
    /// ends, and it takes back over once it answers.
    #[tokio::test]
    async fn anthropic_out_of_credit_fails_over_to_openai_then_recovers() {
        let primary = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_raw(ANTHROPIC_CREDIT.as_bytes(), "application/json"),
            )
            .up_to_n_times(1)
            .expect(1)
            .mount(&primary)
            .await;
        let recovery = Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(anthropic_ok("from anthropic")))
            .mount_as_scoped(&primary)
            .await;
        let fallback = answering_ok("from openai").await;
        let chain =
            FallbackLlmProvider::new(vec![anthropic(primary.uri()), openai(fallback.uri())]);

        for _ in 0..2 {
            let response = chain
                .complete(ChatRequest::user_prompt("hi"))
                .await
                .unwrap();
            assert_eq!(response.text, "from openai");
        }
        assert!(
            recovery.received_requests().await.is_empty(),
            "the exhausted primary is not hammered"
        );
        assert_eq!(hits(&fallback).await, 2);
        let health = chain.candidate_health();
        assert_eq!(health[0].last_error_status, Some(400));
        assert_eq!(health[0].circuit_reason.as_deref(), Some("quota-exhausted"));
        assert!(health[1].last_selected);

        // Only pause between calls. Auto-advancing a paused clock during real
        // socket I/O could fire the HTTP client's timeout before the reply.
        tokio::time::pause();
        tokio::time::advance(DEFAULT_QUOTA_COOLDOWN).await;
        tokio::time::resume();
        assert!(chain.candidate_health()[0].circuit_open_until.is_none());
        let response = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap();
        assert_eq!(
            response.text, "from anthropic",
            "the topped-up primary takes back over"
        );
        assert_eq!(recovery.received_requests().await.len(), 1);
        assert_eq!(hits(&fallback).await, 2);
        assert!(chain.candidate_health()[0].last_selected);
    }

    /// OpenAI's `429 insufficient_quota` and OpenRouter's `402` both advance,
    /// each provider is called exactly once (no in-place retry), and the
    /// third candidate answers.
    #[tokio::test]
    async fn openai_insufficient_quota_and_openrouter_402_advance_once_each() {
        let openai_server = answering(429, OPENAI_INSUFFICIENT_QUOTA).await;
        let router = answering(402, OPENROUTER_CREDITS).await;
        let working = answering_ok("third").await;
        let chain = FallbackLlmProvider::new(vec![
            openai(openai_server.uri()),
            compat(format!("{}/v1", router.uri()), "router-model"),
            compat(format!("{}/v1", working.uri()), "working-model"),
        ]);

        let response = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap();
        assert_eq!(response.text, "third");
        assert_eq!(hits(&openai_server).await, 1);
        assert_eq!(hits(&router).await, 1);
        assert_eq!(hits(&working).await, 1);
        let health = chain.candidate_health();
        assert_eq!(
            health[0].last_error_class.as_deref(),
            Some("quota-exhausted")
        );
        assert_eq!(
            health[1].last_error_class.as_deref(),
            Some("quota-exhausted")
        );
        assert_eq!(health[1].last_error_status, Some(402));
    }

    /// A genuinely invalid key is the operator's to fix: no failover.
    #[tokio::test]
    async fn an_invalid_anthropic_key_does_not_fail_over() {
        let primary = answering(401, ANTHROPIC_BAD_KEY).await;
        let fallback = answering_ok("unreachable").await;
        let chain =
            FallbackLlmProvider::new(vec![anthropic(primary.uri()), openai(fallback.uri())]);
        let err = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .expect_err("an invalid key stops the chain");
        assert_eq!(err.http_status(), Some(401));
        assert!(!err.should_fail_over());
        assert_eq!(hits(&fallback).await, 0);
    }

    /// Every candidate out of credit: one bounded, redacted aggregate that
    /// names each candidate's class and status, never a body or a key.
    #[tokio::test]
    async fn every_provider_out_of_credit_returns_a_redacted_aggregate() {
        let primary = answering(400, ANTHROPIC_CREDIT).await;
        let fallback = answering(429, OPENAI_INSUFFICIENT_QUOTA).await;
        let router = answering(402, OPENROUTER_CREDITS).await;
        let chain = FallbackLlmProvider::new(vec![
            anthropic(primary.uri()),
            openai(fallback.uri()),
            compat(format!("{}/v1", router.uri()), "router-model"),
        ]);
        let err = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .expect_err("nothing answers");
        let rendered = err.to_string();
        assert!(
            matches!(err, LlmError::FallbackQuotaExhausted { attempted: 3, .. }),
            "{rendered}"
        );
        assert!(
            rendered.contains("anthropic/claude-sonnet: quota-exhausted 400"),
            "{rendered}"
        );
        assert!(
            rendered.contains("openai/gpt-mini: quota-exhausted 429"),
            "{rendered}"
        );
        assert!(
            rendered.contains("openai-compat/router-model: quota-exhausted 402"),
            "{rendered}"
        );
        for leak in [
            ANTHROPIC_SECRET,
            OPENAI_SECRET,
            "credit balance",
            "Insufficient credits",
        ] {
            assert!(!rendered.contains(leak), "{leak} leaked: {rendered}");
        }
        assert!(!format!("{:?}", chain.candidate_health()).contains("credit balance"));
    }
}

/// A reserve built from its own profile keeps its own temperature and headers
/// on every entry point, the stream included, when a refusal hands it the call.
#[tokio::test]
async fn a_refused_call_reaches_the_reserve_with_its_own_temperature_and_headers() {
    use ai_memory_llm::{
        ExtraHeaders, ProviderAuth, ProviderChoice, ProviderConfig, build_provider,
    };

    let (first, second) = (MockServer::start().await, MockServer::start().await);
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(503)
                .insert_header("Retry-After", "1")
                .set_body_json(serde_json::json!({"error": {"type": "llm_capacity"}})),
        )
        .mount(&first)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_response_body("{}")))
        .mount(&second)
        .await;
    let candidate = |server: &MockServer, model: &str, temperature, header: &str| {
        let provider = build_provider(ProviderConfig {
            provider: ProviderChoice::OpenAiCompat,
            model: model.into(),
            auth: ProviderAuth::optional_api_key_from_env("LLM_API_KEY", None),
            base_url: Some(server.uri()),
            compat_strict: true,
            compat_disable_thinking: false,
            compat_stream: None,
            request_timeout_secs: 5,
            reasoning_effort: None,
            extra_headers: ExtraHeaders::parse([header]).unwrap(),
            request_metadata_headers: false,
            temperature,
        })
        .unwrap();
        assert!(provider.supports_images(), "{model}");
        Candidate::new("openai-compat", model, provider)
    };
    for entry in 0..3 {
        let chain = FallbackLlmProvider::new(vec![
            candidate(&first, "first", None, "x-team: primary"),
            candidate(&second, "second", Some(1.0), "x-team: reserve"),
        ]);
        let mut request = ChatRequest::user_prompt("hi");
        request.temperature = Some(0.5);
        match entry {
            0 => drop(chain.complete(request).await.unwrap()),
            1 => drop(
                chain
                    .complete_structured_raw(request, serde_json::json!({"type": "object"}))
                    .await
                    .unwrap(),
            ),
            // The body is no event stream; only the request matters here.
            _ => drop(chain.complete_stream(request).await),
        }
        for (server, team, temperature) in [(&first, "primary", 0.5), (&second, "reserve", 1.0)] {
            let sent = server.received_requests().await.unwrap();
            assert_eq!(sent.len(), entry + 1, "{team}");
            let last = &sent[entry];
            assert_eq!(last.headers["x-team"], team);
            let body: serde_json::Value = serde_json::from_slice(&last.body).unwrap();
            assert_eq!(body["temperature"], temperature, "{team}, entry {entry}");
        }
    }
}
