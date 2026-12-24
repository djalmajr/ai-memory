//! The exact bytes each chat provider sends for a request without images.
//! The literals were recorded before image support existed: a text-only
//! request must not change by one byte because the message type can now carry
//! images.

use ai_memory_llm::{
    AnthropicProvider, ChatMessage, ChatRequest, LlmProvider, OpenAiCompatProvider, OpenAiProvider,
};
use secrecy::SecretString;
use serde_json::json;
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn request() -> ChatRequest {
    ChatRequest {
        system: Some("Be brief.".into()),
        messages: vec![
            ChatMessage::user("Olá \"mundo\"\n"),
            ChatMessage::assistant("Oi"),
            ChatMessage::user("data:image/png;base64,AAAA"),
        ],
        max_tokens: 64,
        temperature: Some(0.5),
    }
}

/// Send the request plain, structured and streamed; return the bodies.
async fn bodies(provider: &dyn LlmProvider, server: &MockServer) -> Vec<String> {
    // Keys in alphabetical order, so the bytes do not depend on whether
    // `serde_json` keeps insertion order in this build.
    let schema = json!({"additionalProperties": true, "type": "object"});
    // The replies are irrelevant: only what was sent is asserted.
    let _ = provider.complete(request()).await;
    let _ = provider.complete_structured_raw(request(), schema).await;
    let _ = provider.complete_stream(request()).await;
    server
        .received_requests()
        .await
        .unwrap()
        .into_iter()
        .map(|r| String::from_utf8(r.body).unwrap())
        .collect()
}

async fn server() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_string("no"))
        .mount(&server)
        .await;
    server
}

const OPENAI_MESSAGES: &str = r#""messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Olá \"mundo\"\n"},{"role":"assistant","content":"Oi"},{"role":"user","content":"data:image/png;base64,AAAA"}]"#;

#[tokio::test]
async fn openai_text_only_bodies_are_unchanged() {
    let server = server().await;
    let provider = OpenAiProvider::new(SecretString::from("k"), "gpt-4o")
        .unwrap()
        .with_base_url(server.uri());
    let plain =
        format!(r#"{{"model":"gpt-4o",{OPENAI_MESSAGES},"max_tokens":64,"temperature":0.5}}"#);
    let structured = format!(
        r#"{{"model":"gpt-4o",{OPENAI_MESSAGES},"max_tokens":64,"temperature":0.5,"response_format":{{"type":"json_schema","json_schema":{{"name":"Result","schema":{{"additionalProperties":false,"type":"object"}},"strict":true}}}}}}"#
    );
    assert_eq!(
        bodies(&provider, &server).await,
        [plain.clone(), structured, plain]
    );
}

#[tokio::test]
async fn openai_compat_text_only_bodies_are_unchanged() {
    let server = server().await;
    let provider = OpenAiCompatProvider::new(server.uri(), None, "local")
        .unwrap()
        .with_strict(true);
    let plain =
        format!(r#"{{"model":"local",{OPENAI_MESSAGES},"max_tokens":64,"temperature":0.5}}"#);
    let structured = format!(
        r#"{{"model":"local",{OPENAI_MESSAGES},"max_tokens":64,"temperature":0.5,"response_format":{{"type":"json_schema","json_schema":{{"name":"Result","schema":{{"additionalProperties":false,"type":"object"}},"strict":true}}}}}}"#
    );
    let streamed = format!(
        r#"{{"model":"local",{OPENAI_MESSAGES},"stream":true,"max_tokens":64,"temperature":0.5}}"#
    );
    assert_eq!(
        bodies(&provider, &server).await,
        [plain, structured, streamed]
    );
}

#[tokio::test]
async fn anthropic_text_only_bodies_are_unchanged() {
    let server = server().await;
    let provider = AnthropicProvider::new(SecretString::from("k"), "claude-haiku-4-5")
        .unwrap()
        .with_base_url(server.uri());
    const HEAD: &str = r#"{"model":"claude-haiku-4-5","max_tokens":64,"system":"Be brief.","messages":[{"role":"user","content":"Olá \"mundo\"\n"},{"role":"assistant","content":"Oi"},{"role":"user","content":"data:image/png;base64,AAAA"}],"temperature":0.5"#;
    let plain = format!("{HEAD}}}");
    let structured = format!(
        r#"{HEAD},"tools":[{{"name":"result","description":"Emit the structured result.","input_schema":{{"additionalProperties":true,"type":"object"}}}}],"tool_choice":{{"type":"tool","name":"result"}}}}"#
    );
    assert_eq!(
        bodies(&provider, &server).await,
        [plain.clone(), structured, plain]
    );
}

/// The error of a request without images shows the provider's body as it came,
/// cut at 1 KiB, even when that body holds image data.
#[tokio::test]
async fn errors_without_images_keep_the_provider_text() {
    let short = r#"{"error":{"message":"bad data:image/png;base64,AAECAwQFBgcICQoLDA0ODxAREhM=","type":"Odd Type"}}"#;
    let long = format!(
        r#"{{"error":{{"message":"monthly quota {}","type":"quota_unavailable"}}}}"#,
        "x".repeat(2_000)
    );
    for (body, shown) in [
        (short.to_string(), short.to_string()),
        (long.clone(), format!("{}…", &long[..1_024])),
    ] {
        for status in [400, 429, 503] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(status)
                        .insert_header("Retry-After", "1")
                        .set_body_string(&body),
                )
                .mount(&server)
                .await;
            let openai = OpenAiProvider::new(SecretString::from("k"), "gpt-4o")
                .unwrap()
                .with_base_url(server.uri());
            let compat = OpenAiCompatProvider::new(server.uri(), None, "local").unwrap();
            let anthropic = AnthropicProvider::new(SecretString::from("k"), "claude-opus-5-6")
                .unwrap()
                .with_base_url(server.uri());
            for provider in [&openai as &dyn LlmProvider, &compat, &anthropic] {
                let error = provider.complete(request()).await.unwrap_err();
                assert_eq!(
                    error.to_string(),
                    format!("provider error {status}: {shown}"),
                    "{}",
                    provider.name()
                );
            }
        }
    }
}
