//! `POST /api/v1/assistant/transcribe`: one recording in, its text out.
//!
//! The recording lives in memory for the length of the request and nowhere
//! else. Neither the answer nor the log repeats what the speech service said:
//! a failure is one of the fixed [`Refusal`]s, and the log line has the size,
//! the duration and the outcome.

use std::sync::Arc;
use std::time::{Duration, Instant};

use ai_memory_core::{ActorContext, AuthorizedViewer};
use ai_memory_llm::{AudioFormat, TranscriptionError};
use axum::Json;
use axum::body::Body;
use axum::extract::{Extension, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;

use crate::state::WebState;
use crate::transcription::TranscriptionService;

/// Every way the route says no. The codes are a public contract
/// (`docs/frontend-api.md` §4.18).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refusal {
    NotConfigured,
    UnsupportedAudio,
    UnreadableBody,
    EmptyAudio,
    InvalidAudio,
    TooLarge,
    Busy,
    ServiceFailed,
    TimedOut,
}

impl Refusal {
    const fn parts(self) -> (StatusCode, &'static str, &'static str) {
        match self {
            Self::NotConfigured => (
                StatusCode::SERVICE_UNAVAILABLE,
                "not_configured",
                "transcription unavailable: the server has no speech service configured",
            ),
            Self::UnsupportedAudio => (
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported_audio",
                "Content-Type must be WebM, Ogg, MP4/M4A or WAV audio",
            ),
            Self::UnreadableBody => (
                StatusCode::BAD_REQUEST,
                "unreadable_body",
                "the recording could not be read",
            ),
            Self::EmptyAudio => (
                StatusCode::BAD_REQUEST,
                "empty_audio",
                "the recording is empty",
            ),
            Self::InvalidAudio => (
                StatusCode::BAD_REQUEST,
                "invalid_audio",
                "the body is not a WebM, Ogg, MP4/M4A or WAV recording",
            ),
            Self::TooLarge => (
                StatusCode::PAYLOAD_TOO_LARGE,
                "too_large",
                "the recording exceeds the size limit",
            ),
            Self::Busy => (
                StatusCode::SERVICE_UNAVAILABLE,
                "busy",
                "transcription is busy; try again in a moment",
            ),
            Self::ServiceFailed => (
                StatusCode::BAD_GATEWAY,
                "service_failed",
                "the speech service could not transcribe the recording",
            ),
            Self::TimedOut => (
                StatusCode::GATEWAY_TIMEOUT,
                "timeout",
                "the transcription exceeded its time limit",
            ),
        }
    }
}

impl IntoResponse for Refusal {
    fn into_response(self) -> Response {
        let (status, code, message) = self.parts();
        let body = Json(serde_json::json!({ "error": message, "code": code }));
        (status, body).into_response()
    }
}

/// The log line of one accepted recording, written when the request ends,
/// including when the client hangs up and the handler is dropped.
struct CallLog {
    bytes: usize,
    called_at: Option<Instant>,
    service_status: Option<u16>,
    outcome: &'static str,
}

impl Drop for CallLog {
    fn drop(&mut self) {
        let elapsed = self.called_at.map_or(Duration::ZERO, |at| at.elapsed());
        tracing::info!(
            bytes = self.bytes,
            elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
            service_status = ?self.service_status,
            outcome = self.outcome,
            "assistant transcription finished"
        );
    }
}

/// `POST /api/v1/assistant/transcribe`. Sign-in and CSRF are the host's
/// `/api/v1` layers, the same ones `/assistant/turn` sits behind.
pub(super) async fn transcribe_handler(
    State(state): State<Arc<WebState>>,
    viewer: Option<Extension<AuthorizedViewer>>,
    actor: Option<Extension<ActorContext>>,
    req: Request<Body>,
) -> Response {
    let person = person_key(viewer, actor);
    let response = match transcribe(state.transcription.as_deref(), person, req).await {
        Ok(text) => Json(serde_json::json!({ "text": text })).into_response(),
        Err(refusal) => refusal.into_response(),
    };
    super::api::with_no_store(response)
}

/// Who a per-person limit counts. Callers the server cannot tell apart
/// share one slot.
pub(super) fn person_key(
    viewer: Option<Extension<AuthorizedViewer>>,
    actor: Option<Extension<ActorContext>>,
) -> String {
    if let Some(Extension(viewer)) = viewer {
        return format!("id:{}", viewer.user());
    }
    actor
        .and_then(|Extension(actor)| actor.identity_key())
        .map_or_else(
            || "unidentified".to_owned(),
            |identity| format!("actor:{}", identity.storage_key()),
        )
}

async fn transcribe(
    service: Option<&TranscriptionService>,
    person: String,
    req: Request<Body>,
) -> Result<String, Refusal> {
    let service = service.ok_or(Refusal::NotConfigured)?;
    if !names_accepted_audio(req.headers()) {
        return Err(Refusal::UnsupportedAudio);
    }
    if declared_length(req.headers()).is_some_and(|length| length > service.max_bytes as u64) {
        return Err(Refusal::TooLarge);
    }
    let _slot = service.slots.try_take(person).ok_or(Refusal::Busy)?;
    let mut log = CallLog {
        bytes: 0,
        called_at: None,
        service_status: None,
        outcome: "cancelled",
    };
    let call = read_and_send(service, req.into_body(), &mut log);
    let result = tokio::time::timeout(service.time_limit, call)
        .await
        .unwrap_or(Err(Refusal::TimedOut));
    log.outcome = match &result {
        Ok(_) => "ok",
        Err(refusal) => refusal.parts().1,
    };
    result
}

async fn read_and_send(
    service: &TranscriptionService,
    body: Body,
    log: &mut CallLog,
) -> Result<String, Refusal> {
    let audio = read_limited(
        body,
        service.max_bytes,
        service.upload_idle_limit,
        &mut log.bytes,
    )
    .await?;
    if audio.is_empty() {
        return Err(Refusal::EmptyAudio);
    }
    // The bytes decide the format: a browser may label its container loosely.
    let format = AudioFormat::sniff(&audio).ok_or(Refusal::InvalidAudio)?;
    log.called_at = Some(Instant::now());
    service
        .transcriber
        .transcribe(&audio, format)
        .await
        .map_err(|error| match error {
            TranscriptionError::Busy => Refusal::Busy,
            TranscriptionError::Service { status } => {
                log.service_status = status;
                Refusal::ServiceFailed
            }
        })
}

fn names_accepted_audio(headers: &HeaderMap) -> bool {
    headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(AudioFormat::from_content_type)
        .is_some()
}

pub(super) fn declared_length(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .parse()
        .ok()
}

/// Collect the body, stopping at the first chunk that crosses `max_bytes`.
/// `received` counts what arrived, also when the upload is refused or stalls.
/// `axum::body::to_bytes` reports that and a broken upload as one opaque
/// error, and the two need different answers.
async fn read_limited(
    body: Body,
    max_bytes: usize,
    idle_limit: Duration,
    received: &mut usize,
) -> Result<Vec<u8>, Refusal> {
    let mut audio = Vec::new();
    let mut chunks = body.into_data_stream();
    while let Some(chunk) = tokio::time::timeout(idle_limit, chunks.next())
        .await
        .map_err(|_| Refusal::TimedOut)?
    {
        let chunk = chunk.map_err(|_| Refusal::UnreadableBody)?;
        *received = received.saturating_add(chunk.len());
        if audio.len().saturating_add(chunk.len()) > max_bytes {
            return Err(Refusal::TooLarge);
        }
        audio.extend_from_slice(&chunk);
    }
    Ok(audio)
}
