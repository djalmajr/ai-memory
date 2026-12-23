//! The speech-to-text client against a loopback mock: the form it sends, what
//! it retries, and that neither the recording nor the key follows a redirect.

use ai_memory_llm::{
    AudioFormat, Transcriber, TranscriptionConfig, TranscriptionConfigError, TranscriptionError,
};
use secrecy::SecretString;
use serde_json::json;
use wiremock::matchers::any;
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "sk-speech-canary";
/// Holds a CRLF and dashes, so a sloppy form writer would corrupt it.
const AUDIO: &[u8] = b"OggS\r\n--\x00\xFFaudio\r\n";

fn config(base_url: impl Into<String>) -> TranscriptionConfig {
    TranscriptionConfig {
        base_url: base_url.into(),
        model: "whisper-1".into(),
        api_key: Some(SecretString::from(KEY)),
        language: None,
    }
}

async fn answering(responses: Vec<ResponseTemplate>) -> MockServer {
    let server = MockServer::start().await;
    let last = responses.len() - 1;
    for (index, response) in responses.into_iter().enumerate() {
        let mock = Mock::given(any()).respond_with(response);
        if index < last {
            mock.up_to_n_times(1).mount(&server).await;
        } else {
            mock.mount(&server).await;
        }
    }
    server
}

fn text(value: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({ "text": value }))
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

#[tokio::test]
async fn the_form_carries_the_recording_the_model_and_the_key() {
    let server = answering(vec![text("olá")]).await;
    // A trailing slash on the base must not double the separator.
    let mut config = config(format!("{}/v1/", server.uri()));
    config.language = Some("pt".into());
    let transcriber = Transcriber::new(&config).unwrap();
    let result = transcriber.transcribe(AUDIO, AudioFormat::Ogg).await;
    assert_eq!(result.as_deref(), Ok("olá"));

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.method.as_str(), "POST");
    assert_eq!(request.url.path(), "/v1/audio/transcriptions");
    assert_eq!(
        request.headers["authorization"].to_str().unwrap(),
        format!("Bearer {KEY}")
    );
    let content_type = request.headers["content-type"].to_str().unwrap();
    let boundary = content_type
        .strip_prefix("multipart/form-data; boundary=")
        .unwrap();
    let part = |head: &str, value: &[u8]| {
        let mut expected =
            format!("--{boundary}\r\nContent-Disposition: form-data; {head}\r\n\r\n").into_bytes();
        expected.extend_from_slice(value);
        expected.extend_from_slice(format!("\r\n--{boundary}").as_bytes());
        assert!(contains(&request.body, &expected), "missing part {head}");
    };
    part("name=\"model\"", b"whisper-1");
    part("name=\"response_format\"", b"json");
    part("name=\"language\"", b"pt");
    part(
        "name=\"file\"; filename=\"recording.ogg\"\r\nContent-Type: audio/ogg",
        AUDIO,
    );
    assert!(
        request
            .body
            .ends_with(format!("--{boundary}--\r\n").as_bytes())
    );
}

#[tokio::test]
async fn an_unset_key_and_language_are_not_sent() {
    let server = answering(vec![text("ok")]).await;
    let mut config = config(server.uri());
    config.api_key = None;
    let transcriber = Transcriber::new(&config).unwrap();
    transcriber
        .transcribe(AUDIO, AudioFormat::Ogg)
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    assert!(!requests[0].headers.contains_key("authorization"));
    assert!(!contains(&requests[0].body, b"language"));
}

#[tokio::test]
async fn a_busy_service_is_tried_exactly_once_more() {
    let recovers = answering(vec![ResponseTemplate::new(503), text("second")]).await;
    let transcriber = Transcriber::new(&config(recovers.uri())).unwrap();
    assert_eq!(
        transcriber
            .transcribe(AUDIO, AudioFormat::Ogg)
            .await
            .as_deref(),
        Ok("second")
    );
    let requests = recovers.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].body, requests[1].body);

    let stays = answering(vec![ResponseTemplate::new(503)]).await;
    let transcriber = Transcriber::new(&config(stays.uri())).unwrap();
    assert_eq!(
        transcriber.transcribe(AUDIO, AudioFormat::Ogg).await,
        Err(TranscriptionError::Busy)
    );
    assert_eq!(stays.received_requests().await.unwrap().len(), 2);
}

#[tokio::test]
async fn other_failures_are_not_retried_and_keep_only_the_status() {
    let cases = [
        (
            ResponseTemplate::new(500).set_body_string("upstream-canary"),
            500,
        ),
        (
            ResponseTemplate::new(401).set_body_string("upstream-canary"),
            401,
        ),
        (
            ResponseTemplate::new(429).set_body_string("upstream-canary"),
            429,
        ),
        (
            ResponseTemplate::new(200).set_body_string("upstream-canary"),
            200,
        ),
        (
            ResponseTemplate::new(200).set_body_json(json!({"text": 7})),
            200,
        ),
        (
            ResponseTemplate::new(200).set_body_json(json!({"error": "upstream-canary"})),
            200,
        ),
        (
            ResponseTemplate::new(200).set_body_json(json!({"text": "x".repeat(1024 * 1024)})),
            200,
        ),
    ];
    for (response, status) in cases {
        let server = answering(vec![response]).await;
        let transcriber = Transcriber::new(&config(server.uri())).unwrap();
        let error = transcriber
            .transcribe(AUDIO, AudioFormat::Ogg)
            .await
            .unwrap_err();
        assert_eq!(
            error,
            TranscriptionError::Service {
                status: Some(status)
            }
        );
        assert!(!format!("{error} {error:?}").contains("upstream-canary"));
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }
}

#[tokio::test]
async fn a_redirect_is_never_followed() {
    let target = answering(vec![text("stolen")]).await;
    for status in [301, 302, 303, 307, 308] {
        let cross_origin = answering(vec![
            ResponseTemplate::new(status).insert_header("location", target.uri()),
        ])
        .await;
        let same_origin = answering(vec![
            ResponseTemplate::new(status).insert_header("location", "/elsewhere"),
            text("moved"),
        ])
        .await;
        for first in [&cross_origin, &same_origin] {
            let transcriber = Transcriber::new(&config(first.uri())).unwrap();
            assert_eq!(
                transcriber.transcribe(AUDIO, AudioFormat::Ogg).await,
                Err(TranscriptionError::Service {
                    status: Some(status)
                })
            );
            assert_eq!(first.received_requests().await.unwrap().len(), 1);
        }
    }
    assert!(target.received_requests().await.unwrap().is_empty());
}

#[test]
fn an_unusable_configuration_is_refused_without_repeating_it() {
    type Expected = fn(&TranscriptionConfigError) -> bool;
    let invalid_url: Expected = |e| matches!(e, TranscriptionConfigError::InvalidBaseUrl);
    let credentials: Expected = |e| matches!(e, TranscriptionConfigError::CredentialsInBaseUrl);
    let cases = [
        ("speech-canary.internal/v1", invalid_url),
        ("ftp://speech-canary.internal/v1", invalid_url),
        ("data:speech-canary", invalid_url),
        ("https://user:speech-canary@host/v1", credentials),
        ("https://speech-canary@host/v1", credentials),
    ];
    for (base_url, expected) in cases {
        let error = config(base_url).validate().unwrap_err();
        assert!(expected(&error), "{base_url}: {error:?}");
        assert!(!format!("{error} {error:?}").contains("canary"));
    }

    let mut bad_key = config("https://host/v1");
    bad_key.api_key = Some(SecretString::from("speech-canary\r\nx-evil: 1"));
    let error = bad_key.validate().unwrap_err();
    assert!(matches!(error, TranscriptionConfigError::InvalidApiKey));
    assert!(!format!("{error} {error:?} {bad_key:?}").contains("canary"));

    let mut no_model = config("https://host/v1");
    no_model.model = "  ".into();
    assert!(matches!(
        no_model.validate(),
        Err(TranscriptionConfigError::MissingModel)
    ));
    config("https://host/v1").validate().unwrap();
}

#[test]
fn formats_come_from_the_media_type_and_from_the_bytes() {
    for (value, expected) in [
        ("audio/webm;codecs=opus", Some(AudioFormat::Webm)),
        ("Audio/WebM ; codecs=opus", Some(AudioFormat::Webm)),
        ("audio/ogg", Some(AudioFormat::Ogg)),
        ("audio/mp4", Some(AudioFormat::M4a)),
        ("audio/x-m4a", Some(AudioFormat::M4a)),
        ("audio/wav", Some(AudioFormat::Wav)),
        ("audio/flac", None),
        ("video/webm", None),
        ("application/json", None),
        ("", None),
    ] {
        assert_eq!(AudioFormat::from_content_type(value), expected, "{value}");
    }
    for (bytes, expected) in [
        (&b"\x1A\x45\xDF\xA3rest"[..], Some(AudioFormat::Webm)),
        (b"OggS\x00", Some(AudioFormat::Ogg)),
        (b"\x00\x00\x00\x20ftypM4A ", Some(AudioFormat::M4a)),
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", Some(AudioFormat::Wav)),
        (b"RIFF\x24\x00\x00\x00AVI LIST", None),
        (b"<html>", None),
        (b"RIFF", None),
        (b"", None),
    ] {
        assert_eq!(AudioFormat::sniff(bytes), expected, "{bytes:?}");
    }
}

/// The proxy variables are process-wide, so the client runs in a child.
#[tokio::test]
async fn an_environment_proxy_never_sees_the_key_or_the_recording() {
    const TARGET: &str = "AI_MEMORY_TEST_TRANSCRIPTION_PROXY_TARGET";
    if let Ok(target) = std::env::var(TARGET) {
        let transcriber = Transcriber::new(&config(target)).unwrap();
        assert_eq!(
            transcriber.transcribe(AUDIO, AudioFormat::Ogg).await,
            Ok("direct".to_owned())
        );
        return;
    }
    let speech = answering(vec![text("direct")]).await;
    let proxy = answering(vec![text("intercepted")]).await;
    let (target, proxy_url) = (speech.uri(), proxy.uri());
    let output = tokio::task::spawn_blocking(move || {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "integration::transcription::an_environment_proxy_never_sees_the_key_or_the_recording",
                "--test-threads=1",
            ])
            .env(TARGET, target)
            .env("NO_PROXY", "")
            .env("no_proxy", "");
        for name in ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"] {
            child.env(name, &proxy_url);
        }
        child.output().unwrap()
    })
    .await
    .unwrap();
    assert!(
        output.status.success(),
        "child failed: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(proxy.received_requests().await.unwrap().is_empty());
    assert_eq!(speech.received_requests().await.unwrap().len(), 1);
}
