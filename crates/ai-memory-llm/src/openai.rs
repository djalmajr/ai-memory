//! OpenAI Chat Completions client (with `response_format` JSON schema for
//! structured output).

use std::path::PathBuf;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

use crate::api_key_file::ApiKeyFile;
use crate::error::{LlmError, LlmResult};
use crate::images::{DataUrl, ensure_images_accepted, hide_image_data, hide_image_data_in_stream};
use crate::provider::{DeltaStream, LlmProvider};
use crate::response::{provider_error, response_json_limited};
use reqwest::header::{HeaderName, HeaderValue};

use crate::types::{
    ChatMessage, ChatRequest, ChatResponse, ExtraHeaders, LlmOperationId, ReasoningEffort,
    StructuredResponse, Usage,
};

/// Default OpenAI API base.
pub const DEFAULT_BASE_URL: &str = "https://api.openai.com";

/// Name embedded in the `json_schema` envelope of every structured-output
/// request OpenAI / openai-compat send. OpenAI's docs use "Result" as the
/// canonical sample name; we standardise on the same literal so the
/// schema-name surface stays one source of truth across the
/// `OpenAiProvider`, the openai-compat strict path (which delegates to
/// this provider), the Copilot provider, and any future fork. Local
/// engines (vLLM / LM Studio) sometimes echo this name in error
/// messages and logs — naming it makes those messages discoverable.
pub(crate) const STRUCTURED_OUTPUT_SCHEMA_NAME: &str = "Result";

/// `X-Request-Id` header the `openai-compat` provider sends on every chat
/// attempt, carrying the [`LlmOperationId`] all attempts of one operation
/// share (strict-to-tolerant fallbacks and the admission replay included).
/// A gateway that records it (for example as `req=<id>`) can correlate
/// every attempt of the same operation and forward it to the engine. The
/// factory enables it only for the configured `openai-compat` provider and
/// refuses a static `AI_MEMORY_LLM_HEADERS` entry for this name there;
/// the official OpenAI and OpenCode providers keep their own contracts.
pub(crate) const REQUEST_ID_HEADER: &str = "x-request-id";

/// Request metadata headers the `openai-compat` provider sends next to
/// [`REQUEST_ID_HEADER`] when `llm_request_metadata_headers` is on: the
/// operation's [`crate::LlmWorkload`] label, then the workspace, project and
/// username of its [`crate::LlmSubject`], each only when the call site named
/// one. Reserved the same way: the factory refuses a static
/// `AI_MEMORY_LLM_HEADERS` entry for any of them on that path.
pub(crate) const WORKLOAD_HEADER: &str = "x-ai-memory-workload";
pub(crate) const WORKSPACE_HEADER: &str = "x-ai-memory-workspace";
pub(crate) const PROJECT_HEADER: &str = "x-ai-memory-project";
pub(crate) const USER_HEADER: &str = "x-ai-memory-user";
pub(crate) const REQUEST_METADATA_HEADERS: [&str; 4] = [
    WORKLOAD_HEADER,
    WORKSPACE_HEADER,
    PROJECT_HEADER,
    USER_HEADER,
];

/// Build the full URL for an OpenAI-style endpoint. Tolerates the
/// conventions found in the wild:
///   * `https://api.openai.com`           (OpenAI's own docs)
///   * `https://openrouter.ai/api/v1`     (OpenRouter's docs)
///   * `http://localhost:11434/v1`        (Ollama's openai-compat path)
///   * `https://api.z.ai/api/coding/paas/v4` (Z.AI)
///
/// Without this, half the providers produce `…/v1/v1/…` 404s the
/// first time consolidation runs.
#[must_use]
pub fn normalize_openai_base(base: &str, endpoint: &str) -> String {
    let s = base.trim_end_matches('/');

    if s.ends_with(&format!("/{endpoint}")) {
        return s.to_string();
    }

    if last_segment_is_version(s) {
        return format!("{s}/{endpoint}");
    }

    format!("{s}/v1/{endpoint}")
}

fn last_segment_is_version(url: &str) -> bool {
    url.split('/').next_back().is_some_and(|seg| {
        let digits = seg.strip_prefix('v').unwrap_or("");
        !digits.is_empty() && digits.len() <= 2 && digits.chars().all(|c| c.is_ascii_digit())
    })
}

/// One Chat Completions streaming chunk. `choices[0].delta.content` and an
/// in-band `error` are read; `reasoning_content` and every other field are
/// deliberately not deserialized — they are ignored.
#[derive(Deserialize)]
struct StreamDeltaChunk {
    #[serde(default)]
    choices: Vec<StreamDeltaChoice>,
    /// An in-band provider error (`{"error": {...}}`): compat endpoints send
    /// these on a 200 stream, between deltas.
    #[serde(default)]
    error: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct StreamDeltaChoice {
    #[serde(default)]
    delta: Option<StreamDelta>,
}

#[derive(Deserialize)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
}

/// One SSE event's accumulated fields: the `data:` lines (joined with `\n`
/// per the SSE spec) and the `event:` name. `id:`/`retry:`/comments never
/// reach here.
#[derive(Default)]
struct SseEvent {
    data_lines: Vec<String>,
    event_name: Option<String>,
}

/// What a closed SSE event asks the stream to do.
enum SseDispatch {
    /// `data: [DONE]` — the stream ends, cleanly.
    Done,
    Yield(String),
    Fail(LlmError),
    /// Nothing to deliver (no data, or a chunk without content).
    Ignore,
}

/// Whether a gateway's `error` object says that no backend took the request,
/// for lack of room, of any backend, or of an answer about the caller's quota.
/// Any other type leaves the delivery uncertain.
fn is_refusal_before_delivery(error: &serde_json::Value) -> bool {
    matches!(
        error.get("type").and_then(serde_json::Value::as_str),
        Some(
            "llm_capacity"
                | "llm_backend_capacity"
                | "llm_unavailable"
                | "llm_media_capacity"
                | "llm_session_capacity"
                | "llm_cold_prefill_capacity"
                | "quota_unavailable"
        )
    )
}

/// `started` turns true at the first chunk of a completion: from then on a
/// model has the request, and no later error is a refusal before delivery.
fn dispatch_sse_event(event: SseEvent, status: u16, started: &mut bool) -> SseDispatch {
    let joined = event.data_lines.join("\n");
    // An `event: error` — with data, empty data, or whitespace-only data —
    // is the provider reporting a failure in-band: map it like `complete`
    // maps provider failures, and end the stream; later deltas must not be
    // delivered. This runs BEFORE the data-less ignore so an empty error
    // event is never swallowed.
    if event.event_name.as_deref() == Some("error") {
        if !*started
            && serde_json::from_str::<serde_json::Value>(&joined)
                .is_ok_and(|value| value.get("error").is_some_and(is_refusal_before_delivery))
        {
            return SseDispatch::Fail(LlmError::Capacity {
                body: joined,
                retry_after_secs: 0,
            });
        }
        return SseDispatch::Fail(LlmError::Provider {
            status,
            body: if joined.trim().is_empty() {
                "error event".to_string()
            } else {
                joined
            },
            retry_after: None,
        });
    }
    // An event without data — an event-only heartbeat, a comment block, an
    // empty `data:` — carries nothing to parse: ignore it instead of
    // erroring on it, so the deltas after it still arrive. (Error events
    // above are the exception.)
    if joined.trim().is_empty() {
        return SseDispatch::Ignore;
    }
    if joined.trim() == "[DONE]" {
        return SseDispatch::Done;
    }
    match serde_json::from_str::<StreamDeltaChunk>(&joined) {
        Ok(chunk) => {
            if let Some(error) = chunk.error {
                if !*started && is_refusal_before_delivery(&error) {
                    return SseDispatch::Fail(LlmError::Capacity {
                        body: serde_json::json!({ "error": error }).to_string(),
                        retry_after_secs: 0,
                    });
                }
                return SseDispatch::Fail(LlmError::Provider {
                    status,
                    body: error.to_string(),
                    retry_after: None,
                });
            }
            *started |= !chunk.choices.is_empty();
            match chunk
                .choices
                .into_iter()
                .next()
                .and_then(|choice| choice.delta)
                .and_then(|delta| delta.content)
            {
                Some(content) if !content.is_empty() => SseDispatch::Yield(content),
                _ => SseDispatch::Ignore,
            }
        }
        Err(error) => SseDispatch::Fail(LlmError::Serde(error.to_string())),
    }
}

/// Pull the next complete line: it ends at `\n`, `\r\n` or a lone `\r` (a
/// trailing `\r` at EOF counts). Lines may split across byte chunks — bytes
/// are decoded only once a whole line is buffered, so multibyte UTF-8 cut
/// between chunks stays intact. `Ok(None)` is a clean EOF; `Err` a transport
/// failure.
async fn next_sse_line<B, S>(
    buf: &mut Vec<u8>,
    chunks: &mut S,
) -> Result<Option<Vec<u8>>, reqwest::Error>
where
    B: AsRef<[u8]>,
    S: futures_util::Stream<Item = Result<B, reqwest::Error>> + Unpin,
{
    use futures_util::StreamExt;
    loop {
        if let Some(pos) = buf.iter().position(|b| *b == b'\n') {
            return Ok(Some(buf.drain(..=pos).collect()));
        }
        if let Some(pos) = buf.iter().position(|b| *b == b'\r')
            && pos + 1 < buf.len()
        {
            let end = if buf[pos + 1] == b'\n' {
                pos + 2
            } else {
                pos + 1
            };
            return Ok(Some(buf.drain(..end).collect()));
        }
        // A trailing `\r` at the buffer end: part of `\r\n` unless the
        // stream ends, which `next_sse_line`'s EOF arm settles.
        match chunks.next().await {
            Some(Ok(chunk)) => buf.extend_from_slice(chunk.as_ref()),
            Some(Err(error)) => return Err(error),
            None => {
                if buf.is_empty() {
                    return Ok(None);
                }
                // A final line without its terminator (or a lone trailing
                // `\r`) still counts as a line.
                return Ok(Some(std::mem::take(buf)));
            }
        }
    }
}

/// Parse a Chat Completions SSE body into text deltas, following the SSE
/// framing: `data:` lines of one event are joined with `\n` and parsed on
/// the blank line that closes it; `\n`, `\r\n` and a lone `\r` all end a
/// line; comments (`:`), `id:`, `retry:` and unknown fields are ignored;
/// `data:` without a space is accepted. The stream ends at `data: [DONE]`;
/// an in-band error event (or `event: error`) ends it with a mapped error
/// and nothing after; a body that ends without `[DONE]` is truncated. The
/// caller keeps the deltas already received.
fn sse_delta_stream(response: reqwest::Response, model: String) -> DeltaStream {
    use futures_util::stream::unfold;

    let status = response.status().as_u16();
    let chunks = response.bytes_stream();
    Box::pin(unfold(
        (
            chunks,
            Vec::<u8>::new(),
            SseEvent::default(),
            false,
            model,
            status,
            false,
        ),
        |(mut chunks, mut buf, mut event, done, model, status, mut started)| async move {
            if done {
                return None;
            }
            loop {
                let line = match next_sse_line(&mut buf, &mut chunks).await {
                    Ok(Some(line)) => line,
                    Ok(None) => {
                        // EOF: a pending event (e.g. a final `[DONE]`
                        // without its blank line) still dispatches; then
                        // the stream is truncated — it never said [DONE].
                        if !event.data_lines.is_empty() || event.event_name.is_some() {
                            match dispatch_sse_event(
                                std::mem::take(&mut event),
                                status,
                                &mut started,
                            ) {
                                SseDispatch::Done => return None,
                                SseDispatch::Yield(text) => {
                                    return Some((
                                        Ok(text),
                                        (chunks, buf, event, done, model, status, started),
                                    ));
                                }
                                SseDispatch::Fail(error) => {
                                    return Some((
                                        Err(error),
                                        (chunks, buf, event, true, model, status, started),
                                    ));
                                }
                                SseDispatch::Ignore => {}
                            }
                        }
                        return Some((
                            Err(LlmError::TruncatedResponse {
                                model: model.clone(),
                                completion_tokens: None,
                            }),
                            (chunks, buf, event, true, model, status, started),
                        ));
                    }
                    Err(error) => {
                        return Some((
                            Err(LlmError::from(error)),
                            (chunks, buf, event, true, model, status, started),
                        ));
                    }
                };
                let mut text = String::from_utf8_lossy(&line).into_owned();
                while text.ends_with('\n') || text.ends_with('\r') {
                    text.pop();
                }
                if text.is_empty() {
                    // A blank line closes the event.
                    match dispatch_sse_event(std::mem::take(&mut event), status, &mut started) {
                        SseDispatch::Done => return None,
                        SseDispatch::Yield(content) => {
                            return Some((
                                Ok(content),
                                (chunks, buf, event, done, model, status, started),
                            ));
                        }
                        SseDispatch::Fail(error) => {
                            return Some((
                                Err(error),
                                (chunks, buf, event, true, model, status, started),
                            ));
                        }
                        SseDispatch::Ignore => {}
                    }
                    continue;
                }
                if let Some(payload) = text.strip_prefix("data:") {
                    // One optional leading space belongs to the framing.
                    event
                        .data_lines
                        .push(payload.strip_prefix(' ').unwrap_or(payload).to_string());
                    continue;
                }
                if let Some(name) = text.strip_prefix("event:") {
                    event.event_name = Some(name.trim().to_string());
                    continue;
                }
                // Comments, `id:`, `retry:` and unknown fields: ignored.
            }
        },
    ))
}

/// Request dialect — picks which OpenAI quirks the provider applies.
///
/// `Official` targets `api.openai.com` and honours the model-family
/// rules that the real OpenAI Chat Completions endpoint enforces:
/// `max_completion_tokens` for gpt-5 / gpt-6 / o-series, model-family output
/// caps, omitted `temperature` for reasoning models, strict-mode JSON
/// schema normalisation.
///
/// `Compat` targets the OpenAI-compatible wire format spoken by
/// Ollama, vLLM, LM Studio, llama.cpp, and the long tail of local /
/// proxy backends. Those backends almost universally implement the
/// legacy `max_tokens` dialect, ignore OpenAI-specific output caps,
/// and accept any temperature value — so we keep the request shape
/// stable and let the engine clamp / coerce as it sees fit. Forcing
/// the official dialect onto compat backends would break working
/// Ollama / vLLM setups (issue raised in PR review).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestDialect {
    /// Official `api.openai.com`. Apply per-model quirks.
    Official,
    /// Local / proxy `openai-compat` (Ollama, vLLM, LM Studio, …).
    /// Legacy `max_tokens` only, no caps, no temperature massaging.
    Compat,
}

/// OpenAI Chat Completions-backed provider.
pub struct OpenAiProvider {
    client: reqwest::Client,
    api_key: SecretString,
    /// When set, the key comes from this file instead of `api_key`: read on
    /// first use, re-read once after a `401` (see [`Self::post`]).
    api_key_file: Option<ApiKeyFile>,
    base_url: String,
    model: String,
    dialect: RequestDialect,
    timeout: Duration,
    stream: Option<bool>,
    reasoning_effort: Option<ReasoningEffort>,
    /// Operator-configured headers from `AI_MEMORY_LLM_HEADERS`. Applied
    /// last, so an explicit entry wins over any default below.
    extra_headers: ExtraHeaders,
    /// Caller-identifying defaults a provider opts into. Layered *under*
    /// `extra_headers`.
    client_headers: Option<ClientHeaders>,
    /// OpenAI-compat only: send [`REQUEST_ID_HEADER`] with the logical
    /// operation id on every chat attempt. Off by default; the factory
    /// turns it on only for the configured `openai-compat` provider, so
    /// the official OpenAI and OpenCode providers never gain the header.
    request_id_header: bool,
    /// OpenAI-compat only: send [`REQUEST_METADATA_HEADERS`] on every chat
    /// attempt. Off unless the operator opts in, and, like
    /// `request_id_header`, only ever turned on for `openai-compat`.
    request_metadata_headers: bool,
    /// OpenAI-compat only: send `chat_template_kwargs` with every chat
    /// request (see [`Self::with_disable_thinking`]). Ignored by the
    /// `Official` dialect, which would 400 on the unknown parameter.
    disable_thinking: bool,
}

/// Defaults for a provider whose gateway wants the caller identified: an
/// agent string, and the header name to report the logical operation under.
#[derive(Debug, Clone, Copy)]
struct ClientHeaders {
    user_agent: &'static str,
    operation_id: &'static str,
}

impl OpenAiProvider {
    /// Construct a provider given an API key + model id. Defaults to
    /// the `Official` dialect (targeting `api.openai.com`). Override
    /// with [`with_dialect`] when wrapping for `openai-compat`.
    ///
    /// # Errors
    /// Returns a `reqwest::Error` if the HTTP client cannot be built.
    pub fn new(api_key: SecretString, model: impl Into<String>) -> LlmResult<Self> {
        let client = reqwest::Client::builder()
            .redirect(crate::redirect::same_origin_redirects())
            .build()?;
        Ok(Self {
            client,
            api_key,
            api_key_file: None,
            base_url: DEFAULT_BASE_URL.to_string(),
            model: model.into(),
            dialect: RequestDialect::Official,
            timeout: Duration::from_secs(crate::DEFAULT_REQUEST_TIMEOUT_SECS),
            stream: None,
            reasoning_effort: None,
            extra_headers: ExtraHeaders::default(),
            client_headers: None,
            request_id_header: false,
            request_metadata_headers: false,
            disable_thinking: false,
        })
    }

    /// Override the API base URL (tests; or pointing at an
    /// OpenAI-compatible mirror).
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Read the API key from `path` instead of the key given to
    /// [`Self::new`], so a key rotated in the file reaches a running server.
    #[must_use]
    pub(crate) fn with_api_key_file(mut self, path: impl Into<PathBuf>) -> Self {
        self.api_key_file = Some(ApiKeyFile::new(path));
        self
    }

    /// Override the per-request timeout (default
    /// [`crate::DEFAULT_REQUEST_TIMEOUT_SECS`]). Applied per request,
    /// so the HTTP client itself stays connection-pool friendly.
    #[must_use]
    pub fn with_timeout_secs(mut self, secs: u64) -> Self {
        self.timeout = Duration::from_secs(secs);
        self
    }

    /// Set the optional Chat Completions `stream` request field.
    #[must_use]
    pub(crate) fn with_stream(mut self, stream: Option<bool>) -> Self {
        self.stream = stream;
        self
    }

    /// Currently configured per-request timeout. Test-visible so
    /// wrapper tests (`OpenAiCompatProvider`, `OpenCodeProvider`)
    /// can assert the delegation without exposing the field.
    #[cfg(test)]
    pub(crate) fn request_timeout(&self) -> Duration {
        self.timeout
    }

    /// Switch request dialect. See [`RequestDialect`].
    #[must_use]
    pub fn with_dialect(mut self, dialect: RequestDialect) -> Self {
        self.dialect = dialect;
        self
    }

    /// Set reasoning effort. `None` omits the field so the model default
    /// applies. Official Chat Completions send `reasoning_effort`; OpenRouter
    /// and xAI hosts use their native shapes.
    #[must_use]
    pub fn with_reasoning_effort(mut self, effort: Option<ReasoningEffort>) -> Self {
        self.reasoning_effort = effort;
        self
    }

    /// Attach operator-configured headers to every chat request. The factory
    /// calls this with `ProviderConfig::extra_headers`.
    #[must_use]
    pub fn with_extra_headers(mut self, headers: ExtraHeaders) -> Self {
        self.extra_headers = headers;
        self
    }

    /// Opt this provider into caller-identifying defaults: `user_agent` as
    /// the agent string, and `operation_id` as the header *name* to report
    /// each logical operation under. Both are defaults — an
    /// `AI_MEMORY_LLM_HEADERS` entry for either name takes precedence.
    pub(crate) fn with_client_headers(
        mut self,
        user_agent: &'static str,
        operation_id: &'static str,
    ) -> Self {
        self.client_headers = Some(ClientHeaders {
            user_agent,
            operation_id,
        });
        self
    }

    /// Send [`REQUEST_ID_HEADER`] with the logical operation id on every
    /// chat attempt. The id is created before the first attempt and reused
    /// by every fallback, so all attempts of one operation carry exactly
    /// the same value. Enabled by the factory only for the configured
    /// `openai-compat` provider; a static `AI_MEMORY_LLM_HEADERS` entry
    /// for this name is refused there at startup, and
    /// [`ExtraHeaders::apply`] replaces per name either way, so one value
    /// always reaches the wire.
    #[must_use]
    pub(crate) fn with_request_id_header(mut self) -> Self {
        self.request_id_header = true;
        self
    }

    /// Send [`REQUEST_METADATA_HEADERS`] on every chat attempt, carried by
    /// the operation id the same way [`REQUEST_ID_HEADER`] is, so every
    /// attempt of one operation sends the same values.
    #[must_use]
    pub(crate) fn with_request_metadata_headers(mut self, enabled: bool) -> Self {
        self.request_metadata_headers = enabled;
        self
    }

    /// Send `chat_template_kwargs: {"enable_thinking": false}` with every
    /// chat request. Thinking-capable local engines (vLLM / SGLang serving
    /// Qwen3-class models) otherwise spend the output budget on a reasoning
    /// pass before the structured payload and can truncate it. The
    /// `Official` dialect never emits the field — api.openai.com rejects
    /// unknown top-level parameters — so the flag only ever reaches the
    /// wire through the openai-compat wrapper
    /// (`AI_MEMORY_LLM_COMPAT_DISABLE_THINKING`).
    #[must_use]
    pub(crate) fn with_disable_thinking(mut self, enabled: bool) -> Self {
        self.disable_thinking = enabled;
        self
    }

    /// Test-visible state so wrapper tests (`OpenAiCompatProvider`) can
    /// assert the thinking switch reached the inner client without
    /// exposing the field.
    #[cfg(test)]
    pub(crate) fn disable_thinking(&self) -> bool {
        self.disable_thinking
    }

    /// Endpoint the client will call. Test-visible so wrappers that default
    /// the base URL and let it be overridden can assert which one is set.
    #[cfg(test)]
    pub(crate) fn base_url(&self) -> &str {
        &self.base_url
    }
}

#[derive(Debug, Serialize)]
struct OpenAiRequest<'a> {
    model: &'a str,
    messages: Vec<OpenAiMsg<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<OpenAiResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<OpenAiReasoning>,
    /// vLLM / SGLang / llama.cpp chat-template overrides. Emitted only by
    /// the `Compat` dialect with the thinking switch on (see
    /// [`OpenAiProvider::with_disable_thinking`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
}

/// Chat-template override payload for local engines.
///
/// Today this carries only the thinking switch: Qwen3-class thinking
/// models on a local engine otherwise emit `reasoning_content` (or
/// think blocks inside `content`) that consume the output budget and
/// truncate the structured payload that follows.
#[derive(Debug, Serialize)]
struct ChatTemplateKwargs {
    /// `false` turns the engine's thinking pass off.
    enable_thinking: bool,
}

#[derive(Debug, Serialize)]
struct OpenAiReasoning {
    effort: ReasoningEffort,
    /// OpenRouter: keep thinking tokens out of `message.content` so
    /// structured-output parse is not polluted.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    exclude: bool,
}

#[derive(Debug, Serialize)]
struct OpenAiMsg<'a> {
    role: &'a str,
    content: OpenAiContent<'a>,
}

/// A message's `content`: a plain string, or parts when it has images.
/// <https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create>
#[derive(Debug, Serialize)]
#[serde(untagged)]
enum OpenAiContent<'a> {
    Text(&'a str),
    Parts(Vec<OpenAiPart<'a>>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAiPart<'a> {
    Text { text: &'a str },
    ImageUrl { image_url: OpenAiImageUrl<'a> },
}

#[derive(Debug, Serialize)]
struct OpenAiImageUrl<'a> {
    url: DataUrl<'a>,
}

impl<'a> OpenAiContent<'a> {
    fn of(message: &'a ChatMessage) -> Self {
        if message.images.is_empty() {
            return Self::Text(&message.content);
        }
        let text = (!message.content.trim().is_empty()).then_some(OpenAiPart::Text {
            text: &message.content,
        });
        let images = message.images.iter().map(|image| OpenAiPart::ImageUrl {
            image_url: OpenAiImageUrl {
                url: DataUrl(image),
            },
        });
        Self::Parts(text.into_iter().chain(images).collect())
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAiResponseFormat {
    JsonSchema { json_schema: OpenAiJsonSchema },
}

#[derive(Debug, Serialize)]
struct OpenAiJsonSchema {
    name: String,
    schema: serde_json::Value,
    strict: bool,
}

#[derive(Debug, Deserialize)]
struct OpenAiResponse {
    choices: Vec<OpenAiChoice>,
    model: String,
    #[serde(default)]
    usage: Option<OpenAiUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAiChoice {
    message: OpenAiMessageResponse,
    /// Why the engine stopped generating: `stop`, `length`, `tool_calls`,
    /// `content_filter`, … Engines that predate the field omit it, so the
    /// value is optional.
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessageResponse {
    content: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAiUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
}

impl From<OpenAiUsage> for Usage {
    fn from(usage: OpenAiUsage) -> Self {
        Self {
            input_tokens: usage.prompt_tokens,
            output_tokens: usage.completion_tokens,
        }
    }
}

#[async_trait]
impl LlmProvider for OpenAiProvider {
    fn name(&self) -> &'static str {
        "openai"
    }

    fn model(&self) -> &str {
        &self.model
    }

    fn supports_images(&self) -> bool {
        true
    }

    async fn complete(&self, request: ChatRequest) -> LlmResult<ChatResponse> {
        self.complete_with_operation_id(request, LlmOperationId::new())
            .await
    }

    async fn complete_with_operation_id(
        &self,
        request: ChatRequest,
        operation_id: LlmOperationId,
    ) -> LlmResult<ChatResponse> {
        ensure_images_accepted(self, &request)?;
        let response = self
            .post(&self.build_request(&request, None), operation_id)
            .await
            .map_err(|error| hide_image_data(error, request.has_images()))?;
        Ok(self.to_chat_response(response))
    }

    async fn complete_structured_raw(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
    ) -> LlmResult<serde_json::Value> {
        self.complete_structured_raw_with_operation_id(request, schema, LlmOperationId::new())
            .await
    }

    async fn complete_structured_raw_with_operation_id(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
        operation_id: LlmOperationId,
    ) -> LlmResult<serde_json::Value> {
        Ok(self
            .complete_structured_with_usage(request, schema, Some(operation_id))
            .await?
            .value)
    }

    async fn complete_structured_with_usage(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
        operation_id: Option<LlmOperationId>,
    ) -> LlmResult<StructuredResponse> {
        ensure_images_accepted(self, &request)?;
        let had_images = request.has_images();
        let operation_id = operation_id.unwrap_or_default();
        self.complete_structured(request, schema, operation_id)
            .await
            .map_err(|error| hide_image_data(error, had_images))
    }
}

impl OpenAiProvider {
    /// Plain chat completion that also reports the engine's
    /// `finish_reason` for the first choice, so the openai-compat tolerant
    /// path can classify a `length`-truncated response before trying to
    /// parse it. The [`LlmProvider`] [`Self::complete_with_operation_id`]
    /// path deliberately drops the field: prose cut at the token budget is
    /// a normal outcome there, not an error.
    pub(crate) async fn complete_with_operation_id_and_finish_reason(
        &self,
        request: ChatRequest,
        operation_id: LlmOperationId,
    ) -> LlmResult<(ChatResponse, Option<String>)> {
        ensure_images_accepted(self, &request)?;
        let response = self
            .post(&self.build_request(&request, None), operation_id)
            .await
            .map_err(|error| hide_image_data(error, request.has_images()))?;
        let finish_reason = response
            .choices
            .first()
            .and_then(|c| c.finish_reason.clone());
        Ok((self.to_chat_response(response), finish_reason))
    }

    async fn complete_structured(
        &self,
        request: ChatRequest,
        mut schema: serde_json::Value,
        operation_id: LlmOperationId,
    ) -> LlmResult<StructuredResponse> {
        // Strict-mode normalisation is an `Official` concern — compat
        // backends typically ignore `response_format` entirely and fall
        // back to "parse the first JSON object out of the text".
        if self.dialect == RequestDialect::Official {
            enforce_strict_object_schemas(&mut schema);
        }
        let response_format = OpenAiResponseFormat::JsonSchema {
            json_schema: OpenAiJsonSchema {
                name: STRUCTURED_OUTPUT_SCHEMA_NAME.into(),
                schema,
                strict: true,
            },
        };
        let response = self
            .post(
                &self.build_request(&request, Some(response_format)),
                operation_id,
            )
            .await?;
        // A `length` stop on a structured response means the engine hit
        // its output budget before the JSON could finish (observed on
        // vLLM-hosted Qwen3 with the thinking pass on). Surface a
        // terminal, content-free error: a tolerant retry would just
        // re-truncate and double the token spend, and a parse failure is
        // the wrong class — nothing is wrong with the JSON, it is cut
        // short.
        let finish_reason = response
            .choices
            .first()
            .and_then(|c| c.finish_reason.clone());
        if is_length_truncated(finish_reason.as_deref()) {
            return Err(LlmError::TruncatedResponse {
                model: self.model.clone(),
                completion_tokens: response.usage.as_ref().map(|u| u.completion_tokens),
            });
        }
        // No content at all (missing, empty, or whitespace-only) is a
        // distinct terminal failure, not a JSON parse error: there is
        // nothing to parse and no retry can conjure output.
        let Some(text) = response
            .choices
            .first()
            .and_then(|c| c.message.content.as_deref())
            .filter(|t| !t.trim().is_empty())
        else {
            return Err(LlmError::EmptyContent {
                model: self.model.clone(),
            });
        };
        Ok(StructuredResponse {
            value: serde_json::from_str(text)?,
            usage: response.usage.map(Usage::from),
        })
    }

    fn build_request<'a>(
        &'a self,
        request: &'a ChatRequest,
        response_format: Option<OpenAiResponseFormat>,
    ) -> OpenAiRequest<'a> {
        let mut messages: Vec<OpenAiMsg<'a>> = Vec::new();
        if let Some(sys) = request.system.as_deref() {
            messages.push(OpenAiMsg {
                role: "system",
                content: OpenAiContent::Text(sys),
            });
        }
        for m in &request.messages {
            messages.push(OpenAiMsg {
                role: m.role.as_str(),
                content: OpenAiContent::of(m),
            });
        }
        // `Compat` backends (Ollama, vLLM, LM Studio, …) speak the
        // legacy OpenAI wire format only: always `max_tokens`, never
        // OpenAI-side caps, never temperature-omission. The engine
        // itself clamps oversized requests; forcing the official
        // dialect onto them is the regression Akita flagged in review.
        let (max_tokens, max_completion_tokens, temperature) = match self.dialect {
            RequestDialect::Compat => (Some(request.max_tokens), None, request.temperature),
            RequestDialect::Official => {
                let capped = request.max_tokens.min(max_output_tokens_for(&self.model));
                let (mt, mct) = if model_requires_max_completion_tokens(&self.model) {
                    (None, Some(capped))
                } else {
                    (Some(capped), None)
                };
                // gpt-5, gpt-6 and o-series reject any non-default temperature
                // with `Unsupported value: temperature does not support
                // 0.2 with this model. Only the default (1) is
                // supported.` The lint / consolidate / bootstrap call
                // sites all pass 0.1-0.2; omit the field entirely so
                // the API uses its model-specific default.
                let temp = if model_requires_default_temperature(&self.model) {
                    None
                } else {
                    request.temperature
                };
                (mt, mct, temp)
            }
        };
        let (reasoning_effort, reasoning) = self.chat_reasoning_fields();
        // Only the `Compat` dialect may carry chat-template overrides —
        // api.openai.com rejects unknown top-level parameters, so the
        // `Official` dialect must never emit this even if the flag was
        // set on a wrapped client.
        let chat_template_kwargs = (self.dialect == RequestDialect::Compat
            && self.disable_thinking)
            .then_some(ChatTemplateKwargs {
                enable_thinking: false,
            });
        OpenAiRequest {
            model: &self.model,
            messages,
            stream: self.stream,
            max_tokens,
            max_completion_tokens,
            temperature,
            response_format,
            reasoning_effort,
            reasoning,
            chat_template_kwargs,
        }
    }

    /// Native reasoning payload for this host / dialect.
    ///
    /// Official OpenAI and generic openai-compat send top-level
    /// `reasoning_effort`. OpenRouter's Chat Completions docs use
    /// `reasoning: { effort, exclude }`. xAI Grok Chat Completions uses
    /// `reasoning_effort` with a clamped value set (cannot disable).
    fn chat_reasoning_fields(&self) -> (Option<ReasoningEffort>, Option<OpenAiReasoning>) {
        self.reasoning_effort
            .map(|effort| ReasoningHost::detect(self.dialect, &self.base_url).fields(effort))
            .unwrap_or((None, None))
    }

    fn to_chat_response(&self, response: OpenAiResponse) -> ChatResponse {
        let text = response
            .choices
            .into_iter()
            .next()
            .and_then(|c| c.message.content)
            .unwrap_or_default();
        ChatResponse {
            text,
            usage: response.usage.map(Usage::from),
            model: response.model,
        }
    }

    async fn post<B: Serialize>(
        &self,
        body: &B,
        operation_id: LlmOperationId,
    ) -> LlmResult<OpenAiResponse> {
        let resp = self.send_resolved(body, &operation_id).await?;
        if !resp.status().is_success() {
            return Err(provider_error(resp).await);
        }
        response_json_limited::<OpenAiResponse>(resp).await
    }

    /// Resolve the API key (including the key-file 401 retry) and send;
    /// status checking and body handling stay with the caller. Shared by
    /// `post` and `complete_stream` so both keep one transport contract.
    async fn send_resolved<B: Serialize>(
        &self,
        body: &B,
        operation_id: &LlmOperationId,
    ) -> LlmResult<reqwest::Response> {
        match &self.api_key_file {
            None => self.send(body, operation_id, &self.api_key).await,
            Some(file) => {
                let key = file.current().await?;
                let resp = self.send(body, operation_id, &key).await?;
                // One retry, and only when the file now holds a different
                // key: a file still holding the rejected key returns the
                // 401 as is, so a stale token never loops.
                if resp.status() != reqwest::StatusCode::UNAUTHORIZED {
                    Ok(resp)
                } else {
                    match file.rotated(&key).await {
                        Ok(Some(rotated)) => self.send(body, operation_id, &rotated).await,
                        Ok(None) => Ok(resp),
                        // The 401 is the failure to report; an unreadable
                        // file mid-rewrite is only why it was not retried.
                        Err(error) => {
                            tracing::warn!(%error, "API key file not re-read after a 401");
                            Ok(resp)
                        }
                    }
                }
            }
        }
    }

    /// Real streaming over the Chat Completions wire format: `stream: true`
    /// on THIS call only (the configured `stream` field still gates
    /// `complete`, and the compat builder still refuses `Some(true)`), with
    /// the same client, timeout, headers, auth and status/error handling as
    /// `post`. The returned stream yields `choices[0].delta.content` pieces
    /// until `data: [DONE]`; `reasoning_content` is ignored.
    pub(crate) async fn complete_stream(
        &self,
        request: ChatRequest,
        operation_id: LlmOperationId,
    ) -> LlmResult<DeltaStream> {
        ensure_images_accepted(self, &request)?;
        let had_images = request.has_images();
        let mut body = self.build_request(&request, None);
        body.stream = Some(true);
        let resp = self
            .send_resolved(&body, &operation_id)
            .await
            .map_err(|error| hide_image_data(error, had_images))?;
        if !resp.status().is_success() {
            return Err(hide_image_data(provider_error(resp).await, had_images));
        }
        Ok(hide_image_data_in_stream(
            sse_delta_stream(resp, self.model.clone()),
            had_images,
        ))
    }

    async fn send<B: Serialize>(
        &self,
        body: &B,
        operation_id: &LlmOperationId,
        api_key: &SecretString,
    ) -> LlmResult<reqwest::Response> {
        let url = normalize_openai_base(&self.base_url, "chat/completions");
        // One structured line per HTTP attempt at a production-visible
        // level, so an operator can correlate client attempts with the
        // gateway's `req=<id>` record. `operation_id` is the shared
        // correlation value; status/class and duration describe the
        // outcome. Prompt, response body, error body, header values,
        // tokens, and the URL (which may carry a query) are never
        // logged — that is why this replaces the old `debug!(url, …)`.
        let started = Instant::now();
        info!(operation_id = %operation_id, "LLM chat attempt starting");
        let builder = self
            .client
            .post(&url)
            .timeout(self.timeout)
            .bearer_auth(api_key.expose_secret())
            .header("content-type", "application/json");
        // Both header layers go on in one `apply`, which replaces per name.
        // Adding them separately with `RequestBuilder::header` would *append*
        // — two `user-agent` values whenever the operator configures one, and
        // a duplicate is worse than either value alone. `set_default` leaves
        // an operator entry untouched, so the layering is explicit here
        // rather than dependent on call order. The dynamic `x-request-id`
        // is the one header ai-memory *owns* on this path: `insert`
        // (not `set_default`) plus the factory's refuse-up-front keep
        // exactly one value on the wire, the operation's.
        let request = match self.client_headers {
            None => {
                let mut headers = self.extra_headers.clone();
                if self.request_id_header {
                    // A UUID is always a valid header value; on the
                    // impossible failure, omitting a correlation header
                    // beats failing the consolidation pass that carries it.
                    if let Ok(value) = HeaderValue::from_str(&operation_id.to_string()) {
                        headers.insert(HeaderName::from_static(REQUEST_ID_HEADER), value);
                    }
                }
                if self.request_metadata_headers {
                    insert_request_metadata(&mut headers, operation_id);
                }
                headers.apply(builder)
            }
            Some(client) => {
                let mut headers = self.extra_headers.clone();
                headers.set_default(
                    reqwest::header::USER_AGENT,
                    HeaderValue::from_static(client.user_agent),
                );
                // Both are our own constants, so an invalid name is a bug to
                // surface in the first test run, not a runtime branch.
                let name = HeaderName::from_static(client.operation_id);
                // A UUID is always a valid header value; on the impossible
                // failure, omitting a correlation header beats failing the
                // consolidation pass that carries it.
                if let Ok(value) = HeaderValue::from_str(&operation_id.to_string()) {
                    headers.set_default(name, value);
                }
                headers.apply(builder)
            }
        };
        let response = match request.json(body).send().await {
            Ok(response) => response,
            Err(error) => {
                let timed_out = error.is_timeout();
                let error = LlmError::from(error);
                let duration_ms = started.elapsed().as_millis() as u64;
                if timed_out {
                    warn!(
                        operation_id = %operation_id,
                        class = error.class(),
                        duration_ms,
                        "LLM chat attempt timed out"
                    );
                } else {
                    warn!(
                        operation_id = %operation_id,
                        class = error.class(),
                        duration_ms,
                        "LLM chat attempt failed"
                    );
                }
                return Err(error);
            }
        };
        let status = response.status();
        if !status.is_success() && status != reqwest::StatusCode::UNAUTHORIZED {
            // `provider_error` is the one reader of the provider's retry
            // hint; the typed rejections below only reclassify its result.
            let error = match provider_error(response).await {
                // Exhausted quota needs the quota cooldown, with no delayed
                // rate-limit replay, even when the provider reports it as 429.
                error if error.is_quota_exhausted() => error,
                LlmError::Provider {
                    body, retry_after, ..
                } if status == reqwest::StatusCode::TOO_MANY_REQUESTS => LlmError::RateLimited {
                    body,
                    retry_after_secs: retry_after.map(whole_seconds_rounded_up),
                },
                LlmError::Provider {
                    body,
                    retry_after: Some(retry_after),
                    ..
                } if status == reqwest::StatusCode::SERVICE_UNAVAILABLE
                    && serde_json::from_str::<serde_json::Value>(&body)
                        .ok()
                        .is_some_and(|value| {
                            value.get("error").is_some_and(is_refusal_before_delivery)
                        }) =>
                {
                    LlmError::Capacity {
                        body,
                        retry_after_secs: whole_seconds_rounded_up(retry_after),
                    }
                }
                error => error,
            };
            warn!(
                operation_id = %operation_id,
                status = status.as_u16(),
                class = error.class(),
                duration_ms = started.elapsed().as_millis() as u64,
                "LLM chat attempt failed"
            );
            return Err(error);
        }
        let duration_ms = started.elapsed().as_millis() as u64;
        if status.is_success() {
            info!(
                operation_id = %operation_id,
                status = status.as_u16(),
                duration_ms,
                "LLM chat attempt completed"
            );
        } else {
            // Leave the unauthorized response intact for key rotation.
            warn!(
                operation_id = %operation_id,
                status = status.as_u16(),
                class = "provider",
                duration_ms,
                "LLM chat attempt failed"
            );
        }
        Ok(response)
    }
}

/// Add the opt-in request metadata for one attempt: the workload label
/// always, and each subject value only when the call site named one. A value
/// that is not a valid header value (a non-ASCII project name) is left out
/// like an unknown one: the operation is worth more than its annotation.
fn insert_request_metadata(headers: &mut ExtraHeaders, operation_id: &LlmOperationId) {
    let subject = operation_id.subject();
    let values = [
        (WORKLOAD_HEADER, Some(operation_id.workload().as_str())),
        (
            WORKSPACE_HEADER,
            subject.and_then(|s| s.workspace.as_deref()),
        ),
        (PROJECT_HEADER, subject.and_then(|s| s.project.as_deref())),
        (USER_HEADER, subject.and_then(|s| s.user.as_deref())),
    ];
    for (name, value) in values {
        if let Some(Ok(value)) = value.map(HeaderValue::from_str) {
            headers.insert(HeaderName::from_static(name), value);
        }
    }
}

/// A provider retry hint in the whole seconds the typed rejections carry,
/// rounded up so a sub-second hint never becomes an immediate replay.
/// Saturates: the hint is provider-controlled, and a wrapped sum would turn
/// the longest possible delay into a zero-second one.
fn whole_seconds_rounded_up(delay: Duration) -> u64 {
    delay
        .as_secs()
        .saturating_add(u64::from(delay.subsec_nanos() > 0))
}

/// `true` when the engine reports the output stopped at the token budget
/// rather than at a natural end. OpenAI and the local engines spell it
/// `length`. Some OpenAI-compatible gateways in front of Claude (seen with
/// 9router relaying Claude Haiku) pass Anthropic's own `max_tokens` stop
/// reason through unchanged
/// (<https://docs.anthropic.com/en/api/handling-stop-reasons>). Engines that
/// omit the field report `None` and are never truncated by this classifier.
pub(crate) fn is_length_truncated(finish_reason: Option<&str>) -> bool {
    finish_reason.is_some_and(|reason| {
        let reason = reason.trim();
        reason.eq_ignore_ascii_case("length") || reason.eq_ignore_ascii_case("max_tokens")
    })
}

/// Recursively normalise a JSON schema for OpenAI Structured Outputs
/// (`strict: true`). The endpoint rejects schemas missing either:
///
/// 1. `additionalProperties: false` on every object node — without it:
///    `'additionalProperties' is required to be supplied and to be false`.
///
/// 2. `required` listing **every** key in `properties` (strict mode does
///    not support optional fields; callers that need optionality express
///    it via a nullable type instead, e.g. `["string", "null"]`). Without
///    a complete `required` array: `'required' is required to be supplied
///    and to be an array including every key in properties`.
///
/// Numeric `format` annotations are also removed. OpenAI-compatible strict
/// endpoints commonly reject schemars' `float`, `double`, `int32`, and
/// `int64` hints even though they accept the underlying `number` or `integer`.
/// String formats such as `date-time` remain intact.
///
/// The object rules are unconditional here: every caller of this helper emits
/// an OpenAI-shaped strict schema. Any caller-supplied
/// `additionalProperties: true` or trimmed `required` array is
/// overwritten — preserving them would let invalid schemas through
/// and re-introduce the 400 this function exists to prevent. Callers
/// that need looser schemas should use the `Compat` dialect (which
/// skips this normalisation entirely) or a non-strict path.
pub(crate) fn enforce_strict_object_schemas(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            // OpenAI's structured-output subset rejects any sibling
            // keyword next to `$ref` with a 400. schemars 1.x emits a
            // field-level `description` next to `$ref` for doc-commented
            // fields typed as external enums (e.g. `tier: Tier` on
            // `ConsolidatedPageUpdate`); without this strip,
            // `memory_consolidate multi_page=true` fails before the model
            // runs. In our generated schemas those siblings are
            // annotations, not validation constraints, so the referenced
            // definition remains the source of truth.
            if map.contains_key("$ref") {
                map.retain(|k, _| k == "$ref");
                return;
            }
            // OpenAI strict mode rejects `oneOf` outright but accepts
            // `anyOf`. schemars 1.x emits `oneOf` for closed Rust enums
            // such as `Tier` and `PageKind` under `$defs` in
            // `ConsolidatedBatch`; their const branches are disjoint, so
            // the rewrite preserves the generated schema's accepted set.
            if let Some(one_of) = map.remove("oneOf") {
                map.insert("anyOf".to_string(), one_of);
            }
            let numeric = map.get("type").is_some_and(|schema_type| {
                let is_numeric = |value: &serde_json::Value| {
                    matches!(value.as_str(), Some("number" | "integer"))
                };
                is_numeric(schema_type)
                    || schema_type
                        .as_array()
                        .is_some_and(|types| types.iter().any(is_numeric))
            });
            if numeric {
                map.remove("format");
            }
            let is_object = map
                .get("type")
                .and_then(|t| t.as_str())
                .is_some_and(|t| t == "object")
                || map.contains_key("properties");
            if is_object {
                // Force-set both: a caller-supplied `true` would defeat
                // the entire purpose of the strict-mode normalisation.
                map.insert("additionalProperties".to_string(), serde_json::json!(false));
                // OpenAI strict mode rejects ANY incomplete `required` —
                // even an explicit subset. The only way to express
                // optionality is via a nullable type at the value site
                // (e.g. `["string", "null"]`). Overwrite unconditionally
                // when `properties` is present so a caller-supplied
                // partial list doesn't sneak through.
                if let Some(props) = map.get("properties").and_then(|p| p.as_object()) {
                    let keys: Vec<serde_json::Value> =
                        props.keys().map(|k| serde_json::json!(k)).collect();
                    map.insert("required".to_string(), serde_json::Value::Array(keys));
                }
            }
            for (_, v) in map.iter_mut() {
                enforce_strict_object_schemas(v);
            }
        }
        serde_json::Value::Array(items) => {
            for v in items {
                enforce_strict_object_schemas(v);
            }
        }
        _ => {}
    }
}

/// Models that require `max_completion_tokens` instead of `max_tokens`.
/// OpenAI introduced this rename starting with the reasoning-capable o1
/// family and made it mandatory across the gpt-5 and gpt-6 lines. Sending the legacy
/// `max_tokens` to these models returns a 400 with
/// `Unsupported parameter: 'max_tokens'`.
fn model_requires_max_completion_tokens(model: &str) -> bool {
    let m = model.to_ascii_lowercase();
    m.starts_with("gpt-5")
        || m.starts_with("gpt-6")
        || m.starts_with("o1")
        || m.starts_with("o3")
        || m.starts_with("o4")
}

/// Models that reject any non-default `temperature` value.
///
/// gpt-5, gpt-6 and the o-series reasoning models accept only the model
/// default (1.0). Any caller-supplied value — including the 0.1-0.2
/// passed by lint / bootstrap / consolidation — returns a 400:
/// `Unsupported value: 'temperature' does not support 0.2 with this
/// model. Only the default (1) is supported.` Omitting the field
/// entirely lets the API apply its own default and unblocks those
/// models without forcing every call site to be model-aware.
fn model_requires_default_temperature(model: &str) -> bool {
    // Same family as `max_completion_tokens` — keep aligned: any future
    // family that adopts the new rename also tends to lock temperature.
    model_requires_max_completion_tokens(model)
}

pub(crate) fn is_openrouter_base(url: &str) -> bool {
    url.to_ascii_lowercase().contains("openrouter.ai")
}

fn is_xai_base(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    lower.contains("api.x.ai") || lower.contains("://x.ai/") || lower.contains(".x.ai/")
}

/// Which reasoning object this Chat Completions host expects.
#[derive(Debug, Clone, Copy)]
enum ReasoningHost {
    OpenAi,
    OpenRouter,
    Grok,
}

impl ReasoningHost {
    fn detect(dialect: RequestDialect, base_url: &str) -> Self {
        match dialect {
            RequestDialect::Compat if is_openrouter_base(base_url) => Self::OpenRouter,
            RequestDialect::Compat if is_xai_base(base_url) => Self::Grok,
            RequestDialect::Official | RequestDialect::Compat => Self::OpenAi,
        }
    }

    fn fields(self, effort: ReasoningEffort) -> (Option<ReasoningEffort>, Option<OpenAiReasoning>) {
        match self {
            Self::OpenRouter => (
                None,
                Some(OpenAiReasoning {
                    effort: effort.openai_wire_effort(),
                    exclude: true,
                }),
            ),
            Self::Grok => (Some(effort.grok_chat_effort()), None),
            Self::OpenAi => (Some(effort.openai_wire_effort()), None),
        }
    }
}

/// Per-model output-token ceiling for the `Official` dialect.
///
/// OpenAI rejects requests above the model's published limit with
/// `400 max_tokens is too large`, instead of silently truncating.
/// Callers (e.g. bootstrap) deliberately ask for very large budgets
/// (64K) so Anthropic / Haiku-class models don't truncate mid-JSON;
/// the same request blows up on gpt-4o-mini without this defensive
/// cap. The cap is informed but conservative: gpt-4-turbo's real
/// limit is 4096 (smaller than what we use here), so a max-budget
/// bootstrap call to gpt-4-turbo will still 400 with the same
/// model-specific message — at which point the operator can lower
/// `max_tokens` or switch model. The cap exists to unblock the
/// common case (gpt-4o family at 16384), not to paper over every
/// model. Reasoning models in the gpt-5 / gpt-6 / o-series have much larger
/// caps (128K+), so we leave their requests untouched.
fn max_output_tokens_for(model: &str) -> u32 {
    if model_requires_max_completion_tokens(model) {
        // gpt-5 / o-series: documented at 128K output; gpt-6 gets the
        // same handling. Leave the caller's value alone — they know what they're asking for.
        u32::MAX
    } else {
        // gpt-4o family published cap. gpt-4-turbo / gpt-3.5 have a
        // lower cap (4096) and will still 400 — this is intentional;
        // they're outside the strict-mode target audience.
        16_384
    }
}

#[cfg(test)]
mod tests {
    use super::{
        OpenAiJsonSchema, OpenAiProvider, OpenAiResponse, OpenAiResponseFormat, REQUEST_ID_HEADER,
        RequestDialect, STRUCTURED_OUTPUT_SCHEMA_NAME, enforce_strict_object_schemas,
        is_length_truncated, model_requires_max_completion_tokens, normalize_openai_base,
        whole_seconds_rounded_up,
    };
    use crate::provider::LlmProvider;
    use crate::types::{ChatMessage, ChatRequest, LlmOperationId, ReasoningEffort, Role};
    use rstest::rstest;
    use schemars::JsonSchema;
    use secrecy::SecretString;
    use serde::{Deserialize, Serialize};
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn provider_for(model: &str) -> OpenAiProvider {
        OpenAiProvider::new(SecretString::new("test-key".into()), model).unwrap()
    }

    #[test]
    fn request_timeout_defaults_and_is_overridable() {
        let provider = provider_for("gpt-4o-mini");
        assert_eq!(
            provider.timeout,
            std::time::Duration::from_secs(crate::DEFAULT_REQUEST_TIMEOUT_SECS)
        );
        let provider = provider.with_timeout_secs(900);
        assert_eq!(provider.timeout, std::time::Duration::from_secs(900));
    }

    fn chat_request() -> ChatRequest {
        ChatRequest {
            system: None,
            messages: vec![ChatMessage {
                role: Role::User,
                content: "hi".to_string(),
                images: Vec::new(),
            }],
            max_tokens: 256,
            temperature: None,
        }
    }

    #[test]
    fn enforce_strict_injects_additional_properties_false_on_root() {
        let mut schema = json!({
            "type": "object",
            "properties": { "summary": { "type": "string" } },
            "required": ["summary"]
        });
        enforce_strict_object_schemas(&mut schema);
        assert_eq!(schema["additionalProperties"], json!(false));
    }

    #[test]
    fn enforce_strict_recurses_into_nested_objects() {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "page": {
                    "type": "object",
                    "properties": { "title": { "type": "string" } }
                },
                "tags": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": { "name": { "type": "string" } }
                    }
                }
            }
        });
        enforce_strict_object_schemas(&mut schema);
        assert_eq!(schema["additionalProperties"], json!(false));
        assert_eq!(
            schema["properties"]["page"]["additionalProperties"],
            json!(false)
        );
        assert_eq!(
            schema["properties"]["tags"]["items"]["additionalProperties"],
            json!(false)
        );
    }

    #[test]
    fn enforce_strict_removes_numeric_formats_but_keeps_string_formats() {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "confidence": { "type": "number", "format": "float" },
                "count": { "type": ["integer", "null"], "format": "int64" },
                "created_at": { "type": "string", "format": "date-time" }
            }
        });
        enforce_strict_object_schemas(&mut schema);

        assert!(schema["properties"]["confidence"].get("format").is_none());
        assert!(schema["properties"]["count"].get("format").is_none());
        assert_eq!(
            schema["properties"]["created_at"]["format"],
            json!("date-time")
        );
    }

    #[test]
    fn enforce_strict_fills_required_with_all_property_keys() {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "title": { "type": "string" },
                "body": { "type": "string" },
                "tags": { "type": "array", "items": { "type": "string" } }
            }
        });
        enforce_strict_object_schemas(&mut schema);
        let required = schema["required"].as_array().expect("required is array");
        let names: Vec<&str> = required.iter().map(|v| v.as_str().unwrap()).collect();
        assert!(names.contains(&"title"));
        assert!(names.contains(&"body"));
        assert!(names.contains(&"tags"));
        assert_eq!(names.len(), 3);
    }

    /// Recursively assert every object node an enforced schema produces has
    /// `additionalProperties: false` and a `required` array that is exactly
    /// its `properties` keys — no key in `required` that `properties` lacks.
    fn assert_strict_invariant(node: &serde_json::Value) {
        if let Some(map) = node.as_object() {
            if map.contains_key("$ref") {
                return;
            }
            if let Some(props) = map.get("properties").and_then(|p| p.as_object()) {
                assert_eq!(
                    map.get("additionalProperties"),
                    Some(&json!(false)),
                    "every object must set additionalProperties:false; got {map:?}"
                );
                let required: std::collections::BTreeSet<&str> = map
                    .get("required")
                    .and_then(|r| r.as_array())
                    .into_iter()
                    .flatten()
                    .filter_map(|v| v.as_str())
                    .collect();
                let keys: std::collections::BTreeSet<&str> =
                    props.keys().map(String::as_str).collect();
                assert_eq!(
                    required, keys,
                    "required must equal properties keys (the #628 drift symptom is required \
                     carrying a key properties lacks)"
                );
            }
            for v in map.values() {
                assert_strict_invariant(v);
            }
        } else if let Some(items) = node.as_array() {
            for v in items {
                assert_strict_invariant(v);
            }
        }
    }

    /// #628 guard: a `BTreeMap`-typed field (schemars emits
    /// `additionalProperties: {schema}`, an open map) is normalized to
    /// `additionalProperties: false`, NOT recursed into. OpenAI strict mode
    /// forbids open/arbitrary-key maps — emitting `additionalProperties:{schema}`
    /// would 400 on every strict provider. This test pins that behavior so the
    /// map value-schema is never "revived": the correct way to make a map field
    /// model-producible under strict mode is a fixed-shape array of objects, not
    /// an open map.
    #[test]
    fn enforce_strict_closes_open_maps_and_keeps_required_consistent() {
        // Shape mirrors ConsolidatedPage: scalar fields plus a `relations`
        // BTreeMap<String, Vec<String>> rendered as an open map.
        let mut schema = json!({
            "type": "object",
            "properties": {
                "title": { "type": "string" },
                "body_markdown": { "type": "string" },
                "relations": {
                    "type": "object",
                    "additionalProperties": { "type": "array", "items": { "type": "string" } }
                }
            }
        });
        enforce_strict_object_schemas(&mut schema);
        // The map field is closed, not preserved as an open map.
        assert_eq!(
            schema["properties"]["relations"]["additionalProperties"],
            json!(false),
            "an open map must be closed for strict mode, not left as additionalProperties:{{schema}}"
        );
        // And the whole schema satisfies the strict invariant end to end.
        assert_strict_invariant(&schema);
    }

    #[test]
    fn enforce_strict_overwrites_incomplete_required() {
        // OpenAI strict mode rejects partial `required` arrays — even an
        // explicit subset from the caller. Optionality at the value site
        // (nullable union types) is the only supported escape hatch.
        let mut schema = json!({
            "type": "object",
            "properties": {
                "a": { "type": "string" },
                "b": { "type": "string" }
            },
            "required": ["a"]
        });
        enforce_strict_object_schemas(&mut schema);
        let required = schema["required"].as_array().expect("required is array");
        let names: Vec<&str> = required.iter().map(|v| v.as_str().unwrap()).collect();
        assert!(names.contains(&"a"));
        assert!(names.contains(&"b"));
        assert_eq!(names.len(), 2);
    }

    #[test]
    fn enforce_strict_strips_sibling_keywords_next_to_ref() {
        // OpenAI's structured-output validator rejects any sibling
        // keyword next to `$ref` with a 400. schemars 1.x emits a
        // field-level `description` next to `$ref` whenever a
        // doc-commented field is typed as an external enum (e.g.
        // `tier: Tier` in `ConsolidatedPageUpdate`). Without this
        // strip, `memory_consolidate multi_page=true` 400s on every
        // call against gpt-4o-mini. In our generated schemas those
        // siblings are annotations, not validation constraints.
        let mut schema = json!({
            "type": "object",
            "properties": {
                "tier": {
                    "$ref": "#/$defs/Tier",
                    "description": "Tier classification."
                }
            }
        });
        enforce_strict_object_schemas(&mut schema);
        let tier = &schema["properties"]["tier"];
        assert_eq!(tier["$ref"], json!("#/$defs/Tier"));
        assert!(
            tier.get("description").is_none(),
            "description must be stripped from a $ref node"
        );
        assert_eq!(
            tier.as_object().unwrap().len(),
            1,
            "only $ref should remain on the node"
        );
    }

    #[test]
    fn enforce_strict_renames_oneof_to_anyof() {
        // OpenAI structured-output strict mode rejects `oneOf` outright
        // ("In context=(), 'oneOf' is not permitted") while accepting
        // `anyOf`. schemars 1.x emits `oneOf` for every Rust enum with
        // tagged variants — e.g. the `Tier` and `PageKind` enums under
        // `$defs` in `ConsolidatedBatch`. For closed enum sets where
        // exactly one branch matches per value, `anyOf` is semantically
        // equivalent (no two branches overlap), so the rewrite is
        // lossless.
        let mut schema = json!({
            "type": "object",
            "$defs": {
                "Tier": {
                    "oneOf": [
                        { "type": "string", "const": "working" },
                        { "type": "string", "const": "episodic" }
                    ]
                }
            },
            "properties": { "tier": { "$ref": "#/$defs/Tier" } }
        });
        enforce_strict_object_schemas(&mut schema);
        let tier_def = &schema["$defs"]["Tier"];
        assert!(
            tier_def.get("oneOf").is_none(),
            "oneOf must be rewritten away"
        );
        let any_of = tier_def.get("anyOf").expect("oneOf must become anyOf");
        assert_eq!(any_of.as_array().unwrap().len(), 2);
    }

    #[test]
    fn enforce_strict_normalizes_schemars_enum_refs() {
        #[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
        struct Fixture {
            /// Doc-commented enum field, matching the schemars shape that
            /// triggered OpenAI's `$ref` sibling rejection.
            tier: FixtureTier,
            /// Array of the same enum, covering `$ref` under `items`.
            tiers: Vec<FixtureTier>,
        }

        #[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
        #[serde(rename_all = "snake_case")]
        enum FixtureTier {
            Working,
            Episodic,
        }

        let mut schema = serde_json::to_value(schemars::schema_for!(Fixture)).unwrap();
        enforce_strict_object_schemas(&mut schema);

        assert_no_one_of(&schema);
        assert_no_ref_siblings(&schema);
        assert_eq!(schema["additionalProperties"], json!(false));
    }

    #[test]
    fn enforce_strict_strips_ref_siblings_inside_array_items() {
        // OpenAI applies the same `$ref` sibling restriction anywhere a
        // ref appears, not just on direct object properties. schemars
        // emits this shape inside `items` for `Vec<EnumType>` too.
        let mut schema = json!({
            "type": "array",
            "items": {
                "$ref": "#/$defs/Tier",
                "description": "Each element classified."
            }
        });
        enforce_strict_object_schemas(&mut schema);
        let items = &schema["items"];
        assert_eq!(items["$ref"], json!("#/$defs/Tier"));
        assert!(items.get("description").is_none());
    }

    fn assert_no_one_of(value: &serde_json::Value) {
        match value {
            serde_json::Value::Object(map) => {
                assert!(map.get("oneOf").is_none(), "oneOf remains in {value}");
                for child in map.values() {
                    assert_no_one_of(child);
                }
            }
            serde_json::Value::Array(items) => {
                for child in items {
                    assert_no_one_of(child);
                }
            }
            _ => {}
        }
    }

    fn assert_no_ref_siblings(value: &serde_json::Value) {
        match value {
            serde_json::Value::Object(map) => {
                if map.contains_key("$ref") {
                    assert_eq!(map.len(), 1, "$ref has siblings in {value}");
                }
                for child in map.values() {
                    assert_no_ref_siblings(child);
                }
            }
            serde_json::Value::Array(items) => {
                for child in items {
                    assert_no_ref_siblings(child);
                }
            }
            _ => {}
        }
    }

    #[test]
    fn enforce_strict_overwrites_caller_additional_properties_true() {
        // OpenAI strict mode requires `additionalProperties: false` on
        // every object node — preserving an explicit `true` would
        // re-introduce the 400 this function exists to prevent. The
        // PR-review version of this test had the opposite assertion
        // and was incompatible with the function's own contract.
        let mut schema = json!({
            "type": "object",
            "properties": { "anything": { "type": "string" } },
            "additionalProperties": true
        });
        enforce_strict_object_schemas(&mut schema);
        assert_eq!(
            schema["additionalProperties"],
            json!(false),
            "strict mode requires false; caller's true must be overwritten"
        );
    }

    #[test]
    fn enforce_strict_ignores_non_object_nodes() {
        let mut schema = json!({ "type": "string" });
        enforce_strict_object_schemas(&mut schema);
        assert!(schema.get("additionalProperties").is_none());
    }

    #[test]
    fn model_requires_max_completion_tokens_matches_gpt5_and_o_series() {
        assert!(model_requires_max_completion_tokens("gpt-5"));
        assert!(model_requires_max_completion_tokens("gpt-5-mini"));
        assert!(model_requires_max_completion_tokens("gpt-5.4-nano"));
        assert!(model_requires_max_completion_tokens("GPT-5"));
        assert!(model_requires_max_completion_tokens("o1-mini"));
        assert!(model_requires_max_completion_tokens("o3"));
        assert!(model_requires_max_completion_tokens("o4-mini"));
        assert!(model_requires_max_completion_tokens("gpt-6-luna"));
    }

    #[test]
    fn model_requires_max_completion_tokens_passes_gpt4_through() {
        assert!(!model_requires_max_completion_tokens("gpt-4o-mini"));
        assert!(!model_requires_max_completion_tokens("gpt-4-turbo"));
        assert!(!model_requires_max_completion_tokens("gpt-3.5-turbo"));
        assert!(!model_requires_max_completion_tokens("claude-haiku-4-5"));
    }

    #[test]
    fn build_request_uses_max_tokens_for_gpt4() {
        let p = provider_for("gpt-4o-mini");
        let req_input = chat_request();
        let req = p.build_request(&req_input, None);
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["max_tokens"], json!(256));
        assert!(json.get("max_completion_tokens").is_none());
    }

    #[test]
    fn build_request_uses_max_completion_tokens_for_gpt5() {
        let p = provider_for("gpt-5.4-nano");
        let req_input = chat_request();
        let req = p.build_request(&req_input, None);
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["max_completion_tokens"], json!(256));
        assert!(json.get("max_tokens").is_none());
    }

    #[test]
    fn build_request_caps_huge_max_tokens_on_gpt4o() {
        // Bootstrap requests 64K output to avoid mid-JSON truncation on
        // Anthropic Haiku-class models. OpenAI gpt-4o family caps at
        // 16384 and rejects above; cap silently so the caller doesn't
        // need to know per-model limits.
        let p = provider_for("gpt-4o-mini");
        let req_input = ChatRequest {
            system: None,
            messages: vec![ChatMessage {
                role: Role::User,
                content: "x".into(),
                images: Vec::new(),
            }],
            max_tokens: 64_000,
            temperature: None,
        };
        let req = p.build_request(&req_input, None);
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["max_tokens"], json!(16_384));
    }

    #[test]
    fn build_request_omits_temperature_for_gpt5() {
        // gpt-5 / o-series reject any non-default temperature. The
        // `Official` dialect must omit the field so the API uses its
        // model-specific default.
        let p = provider_for("gpt-5.4-nano");
        let req_input = ChatRequest {
            system: None,
            messages: vec![ChatMessage {
                role: Role::User,
                content: "x".into(),
                images: Vec::new(),
            }],
            max_tokens: 256,
            temperature: Some(0.2),
        };
        let req = p.build_request(&req_input, None);
        let json = serde_json::to_value(&req).unwrap();
        assert!(
            json.get("temperature").is_none(),
            "temperature must be omitted for gpt-5/o-series under the Official dialect"
        );
    }

    #[test]
    fn build_request_omits_temperature_for_gpt6() {
        let p = provider_for("gpt-6-luna");
        let req_input = ChatRequest {
            system: None,
            messages: vec![ChatMessage {
                role: Role::User,
                content: "x".into(),
                images: Vec::new(),
            }],
            max_tokens: 64_000,
            temperature: Some(0.2),
        };
        let json = serde_json::to_value(p.build_request(&req_input, None)).unwrap();
        assert!(json.get("temperature").is_none());
        assert!(json.get("max_tokens").is_none());
        // Above the 16,384 cap applied to non-reasoning models.
        assert_eq!(json["max_completion_tokens"], 64_000);
    }

    #[test]
    fn build_request_keeps_temperature_for_gpt4() {
        // gpt-4 family accepts any temperature; forwarding the
        // caller's value is the legacy behaviour and stays.
        let p = provider_for("gpt-4o-mini");
        let req_input = ChatRequest {
            system: None,
            messages: vec![ChatMessage {
                role: Role::User,
                content: "x".into(),
                images: Vec::new(),
            }],
            max_tokens: 256,
            temperature: Some(0.2),
        };
        let req = p.build_request(&req_input, None);
        let json = serde_json::to_value(&req).unwrap();
        let temp = json["temperature"].as_f64().unwrap();
        assert!(
            (temp - 0.2).abs() < 1e-6,
            "temperature must be ~0.2, got {temp}"
        );
    }

    #[test]
    fn build_request_compat_dialect_keeps_max_tokens_and_temperature() {
        // `Compat` (Ollama / vLLM / LM Studio) speaks the legacy
        // wire format only — even when the model id starts with
        // `gpt-5*`, because the local engine doesn't implement the
        // new dialect. Akita flagged this regression in PR review.
        let p = OpenAiProvider::new(SecretString::new("dummy".into()), "gpt-5-mini")
            .unwrap()
            .with_dialect(RequestDialect::Compat);
        let req_input = ChatRequest {
            system: None,
            messages: vec![ChatMessage {
                role: Role::User,
                content: "x".into(),
                images: Vec::new(),
            }],
            max_tokens: 64_000,
            temperature: Some(0.2),
        };
        let req = p.build_request(&req_input, None);
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(
            json["max_tokens"],
            json!(64_000),
            "compat dialect must use legacy max_tokens, uncapped"
        );
        assert!(
            json.get("max_completion_tokens").is_none(),
            "compat dialect must not emit max_completion_tokens"
        );
        let temp = json["temperature"].as_f64().unwrap();
        assert!(
            (temp - 0.2).abs() < 1e-6,
            "compat dialect must forward temperature unchanged, got {temp}"
        );
    }

    #[test]
    fn build_request_compat_omits_chat_template_kwargs_by_default() {
        // The thinking switch is opt-in: an unconfigured vLLM / Ollama /
        // LM Studio setup must see a byte-identical request shape, so the
        // key is absent entirely rather than false.
        let p = OpenAiProvider::new(SecretString::new("dummy".into()), "qwen3.8-27b")
            .unwrap()
            .with_dialect(RequestDialect::Compat);
        let json = serde_json::to_value(p.build_request(&chat_request(), None)).unwrap();
        assert!(
            json.get("chat_template_kwargs").is_none(),
            "no chat_template_kwargs without opt-in, got {json}"
        );
    }

    #[test]
    fn build_request_compat_sends_enable_thinking_false_when_opted_in() {
        let p = OpenAiProvider::new(SecretString::new("dummy".into()), "qwen3.8-27b")
            .unwrap()
            .with_dialect(RequestDialect::Compat)
            .with_disable_thinking(true);
        let json = serde_json::to_value(p.build_request(&chat_request(), None)).unwrap();
        assert_eq!(
            json["chat_template_kwargs"],
            json!({ "enable_thinking": false }),
            "opt-in must send the vLLM/SGLang thinking switch verbatim"
        );
    }

    #[test]
    fn build_request_official_never_emits_chat_template_kwargs() {
        // api.openai.com rejects unknown top-level parameters; the dialect
        // gate must hold even if the flag somehow reaches an official
        // client (only the openai-compat wrapper sets it today).
        let p = provider_for("gpt-4o-mini").with_disable_thinking(true);
        let json = serde_json::to_value(p.build_request(&chat_request(), None)).unwrap();
        assert!(
            json.get("chat_template_kwargs").is_none(),
            "the Official dialect must never send chat_template_kwargs, got {json}"
        );
    }

    #[test]
    fn build_request_structured_request_keeps_chat_template_kwargs() {
        // The thinking switch is per-request-body, not per-endpoint: the
        // structured path (response_format set) carries it too.
        let p = OpenAiProvider::new(SecretString::new("dummy".into()), "qwen3.8-27b")
            .unwrap()
            .with_dialect(RequestDialect::Compat)
            .with_disable_thinking(true);
        let response_format = OpenAiResponseFormat::JsonSchema {
            json_schema: OpenAiJsonSchema {
                name: STRUCTURED_OUTPUT_SCHEMA_NAME.into(),
                schema: json!({
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"]
                }),
                strict: true,
            },
        };
        let json =
            serde_json::to_value(p.build_request(&chat_request(), Some(response_format))).unwrap();
        assert_eq!(
            json["chat_template_kwargs"],
            json!({ "enable_thinking": false }),
            "the structured request must carry the thinking switch alongside response_format"
        );
        assert_eq!(json["response_format"]["type"], "json_schema");
    }

    #[test]
    fn is_length_truncated_classifies_engine_values() {
        assert!(is_length_truncated(Some("length")));
        // Defensive: an engine that pads or uppercases the value must
        // still classify, and every other stop reason must not.
        assert!(is_length_truncated(Some(" length ")));
        assert!(is_length_truncated(Some("LENGTH")));
        // Anthropic's spelling, relayed as-is by some compatible gateways.
        assert!(is_length_truncated(Some("max_tokens")));
        assert!(is_length_truncated(Some("MAX_TOKENS")));
        assert!(!is_length_truncated(None));
        assert!(!is_length_truncated(Some("stop")));
        assert!(!is_length_truncated(Some("tool_calls")));
        assert!(!is_length_truncated(Some("content_filter")));
        assert!(!is_length_truncated(Some("")));
    }

    #[test]
    fn response_without_finish_reason_or_usage_deserializes() {
        // Engines that predate the field omit it; the shape must stay
        // backwards compatible and classify as not truncated.
        let body = r#"{"choices":[{"message":{"role":"assistant","content":"hi"}}],"model":"m"}"#;
        let resp: OpenAiResponse = serde_json::from_str(body).expect("deserialises");
        let finish_reason = resp.choices.first().and_then(|c| c.finish_reason.clone());
        assert_eq!(finish_reason, None);
        assert!(!is_length_truncated(finish_reason.as_deref()));
    }

    #[test]
    fn build_request_omits_stream_by_default() {
        let request = chat_request();
        let default_provider = provider_for("gpt-4o-mini");
        let omitted = default_provider.build_request(&request, None);
        assert!(
            serde_json::to_value(omitted)
                .unwrap()
                .get("stream")
                .is_none(),
            "stream must remain omitted when the operator did not configure it"
        );
    }

    #[test]
    fn build_request_forwards_configured_stream() {
        for stream in [false, true] {
            let provider = provider_for("gpt-4o-mini").with_stream(Some(stream));
            let chat = chat_request();
            let request = provider.build_request(&chat, None);
            assert_eq!(serde_json::to_value(request).unwrap()["stream"], stream);
        }
    }

    #[test]
    fn build_request_does_not_cap_gpt5() {
        // Reasoning models have a much larger output cap (128K+); leave
        // the caller's value alone.
        let p = provider_for("gpt-5.4-nano");
        let req_input = ChatRequest {
            system: None,
            messages: vec![ChatMessage {
                role: Role::User,
                content: "x".into(),
                images: Vec::new(),
            }],
            max_tokens: 64_000,
            temperature: None,
        };
        let req = p.build_request(&req_input, None);
        let json = serde_json::to_value(&req).unwrap();
        assert_eq!(json["max_completion_tokens"], json!(64_000));
    }

    fn chat_reasoning_json(
        dialect: RequestDialect,
        base_url: Option<&str>,
        model: &str,
        effort: Option<ReasoningEffort>,
    ) -> serde_json::Value {
        let mut provider = OpenAiProvider::new(SecretString::new("test-key".into()), model)
            .unwrap()
            .with_dialect(dialect)
            .with_reasoning_effort(effort);
        if let Some(url) = base_url {
            provider = provider.with_base_url(url);
        }
        serde_json::to_value(provider.build_request(&chat_request(), None)).unwrap()
    }

    #[rstest]
    #[case::official_low(
        RequestDialect::Official,
        None,
        "gpt-5.4-mini",
        Some(ReasoningEffort::Low),
        Some("low"),
        None
    )]
    #[case::official_unset(RequestDialect::Official, None, "gpt-5.4-mini", None, None, None)]
    #[case::openrouter_excludes_content(
        RequestDialect::Compat,
        Some("https://openrouter.ai/api/v1"),
        "anthropic/claude-sonnet-4.6",
        Some(ReasoningEffort::High),
        None,
        Some("high")
    )]
    #[case::xai_none_clamps_low(
        RequestDialect::Compat,
        Some("https://api.x.ai/v1"),
        "grok-4.6",
        Some(ReasoningEffort::None),
        Some("low"),
        None
    )]
    #[case::official_ultra_clamps_max(
        RequestDialect::Official,
        None,
        "gpt-5.4-mini",
        Some(ReasoningEffort::Ultra),
        Some("max"),
        None
    )]
    fn chat_request_uses_native_reasoning_shape(
        #[case] dialect: RequestDialect,
        #[case] base_url: Option<&str>,
        #[case] model: &str,
        #[case] effort: Option<ReasoningEffort>,
        #[case] reasoning_effort: Option<&str>,
        #[case] reasoning_object: Option<&str>,
    ) {
        let json = chat_reasoning_json(dialect, base_url, model, effort);
        match reasoning_effort {
            Some(expected) => assert_eq!(json["reasoning_effort"], json!(expected)),
            None => assert!(json.get("reasoning_effort").is_none()),
        }
        match reasoning_object {
            Some(expected) => {
                assert_eq!(json["reasoning"]["effort"], json!(expected));
                assert_eq!(json["reasoning"]["exclude"], json!(true));
            }
            None => assert!(json.get("reasoning").is_none()),
        }
    }

    #[test]
    fn normalize_openai_base_chat_completions() {
        let ep = "chat/completions";

        assert_eq!(
            normalize_openai_base("https://api.openai.com", ep),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            normalize_openai_base("https://api.openai.com/", ep),
            "https://api.openai.com/v1/chat/completions"
        );
        assert_eq!(
            normalize_openai_base("https://openrouter.ai/api/v1", ep),
            "https://openrouter.ai/api/v1/chat/completions"
        );
        assert_eq!(
            normalize_openai_base("http://localhost:11434/v1", ep),
            "http://localhost:11434/v1/chat/completions"
        );
        // /v123 must not be treated as a version segment.
        assert_eq!(
            normalize_openai_base("https://example.com/v123", ep),
            "https://example.com/v123/v1/chat/completions"
        );
        // Z.AI-style: non-v1 version segment in the path.
        assert_eq!(
            normalize_openai_base("https://api.z.ai/api/coding/paas/v4", ep),
            "https://api.z.ai/api/coding/paas/v4/chat/completions"
        );
        // Full endpoint URL already provided (Z.AI or GitHub Copilot style).
        assert_eq!(
            normalize_openai_base("https://api.z.ai/api/coding/paas/v4/chat/completions", ep),
            "https://api.z.ai/api/coding/paas/v4/chat/completions"
        );
        assert_eq!(
            normalize_openai_base("https://api.githubcopilot.com/chat/completions", ep),
            "https://api.githubcopilot.com/chat/completions"
        );
    }

    #[test]
    fn normalize_openai_base_embeddings() {
        let ep = "embeddings";

        assert_eq!(
            normalize_openai_base("https://api.openai.com", ep),
            "https://api.openai.com/v1/embeddings"
        );
        assert_eq!(
            normalize_openai_base("https://openrouter.ai/api/v1", ep),
            "https://openrouter.ai/api/v1/embeddings"
        );
        assert_eq!(
            normalize_openai_base("http://localhost:11434/v1", ep),
            "http://localhost:11434/v1/embeddings"
        );
        assert_eq!(
            normalize_openai_base("https://example.com/v123", ep),
            "https://example.com/v123/v1/embeddings"
        );
        assert_eq!(
            normalize_openai_base("https://api.z.ai/api/coding/paas/v4", ep),
            "https://api.z.ai/api/coding/paas/v4/embeddings"
        );
        assert_eq!(
            normalize_openai_base("https://api.z.ai/api/coding/paas/v4/embeddings", ep),
            "https://api.z.ai/api/coding/paas/v4/embeddings"
        );
    }

    // ── per-attempt structured logs (acceptance f) ─────────────────────────

    /// Acceptance (e): the official OpenAI provider keeps its contract —
    /// without the openai-compat opt-in it never sends `x-request-id`.
    #[tokio::test]
    async fn the_official_provider_sends_no_request_id_header() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "gpt-4o-mini",
                "choices": [{ "message": { "content": "ok" } }],
            })))
            .mount(&server)
            .await;

        let provider = OpenAiProvider::new(SecretString::from("sk-test"), "gpt-4o-mini")
            .unwrap()
            .with_base_url(server.uri());
        provider
            .complete_with_operation_id(ChatRequest::user_prompt("hi"), LlmOperationId::new())
            .await
            .expect("completion succeeds");

        let requests = server.received_requests().await.expect("requests");
        assert_eq!(requests.len(), 1);
        assert!(
            requests[0].headers.get(REQUEST_ID_HEADER).is_none(),
            "the official provider must not gain the openai-compat header"
        );
    }

    /// Collects everything a subscriber writes so a test can assert on it.
    #[derive(Clone, Default)]
    struct CapturedLog(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl CapturedLog {
        fn text(&self) -> String {
            String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
        }
    }

    impl std::io::Write for CapturedLog {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for CapturedLog {
        type Writer = Self;

        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    /// Keeps the capture installed. Fields drop in order, so the companion
    /// outlives the default guard.
    struct CaptureGuard {
        _default: tracing::subscriber::DefaultGuard,
        _companion: tracing::Dispatch,
    }

    /// tracing-core caches each callsite's interest process-wide. While one
    /// dispatcher is registered, a parallel test hitting the same `warn!` from
    /// a subscriber-less thread pins `Interest::never`, and the emission never
    /// reaches this capture. A second live `Dispatch` makes the cache read the
    /// registered dispatchers instead of the calling thread, and the rebuild
    /// heals a callsite poisoned before the companion came alive. It must be a
    /// distinct `Dispatch` and must outlive the capture.
    fn install_capture() -> (CapturedLog, CaptureGuard) {
        let captured = CapturedLog::default();
        let companion = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_writer(CapturedLog::default())
                .with_max_level(tracing::Level::INFO)
                .with_ansi(false)
                .finish(),
        );
        let subscriber = tracing_subscriber::fmt()
            .with_writer(captured.clone())
            .with_max_level(tracing::Level::INFO)
            .with_ansi(false)
            .finish();
        let default = tracing::subscriber::set_default(subscriber);
        tracing::callsite::rebuild_interest_cache();
        (
            captured,
            CaptureGuard {
                _default: default,
                _companion: companion,
            },
        )
    }

    /// Acceptance (f): the success log is production-visible (INFO), carries
    /// the operation id, the HTTP status and a duration — and none of the
    /// prompt, the response payload, or the API key.
    #[tokio::test]
    async fn the_success_log_carries_the_id_status_and_no_payload_or_secret() {
        let (captured, _guard) = install_capture();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "model-x",
                "choices": [{ "message": { "content": "ANSWER-PAYLOAD-MARKER" } }],
            })))
            .mount(&server)
            .await;

        let api_key = "sk-request-id-log-test-key";
        let provider = OpenAiProvider::new(SecretString::from(api_key), "model-x")
            .unwrap()
            .with_dialect(RequestDialect::Compat)
            .with_base_url(server.uri())
            .with_request_id_header();
        let operation_id = LlmOperationId::new();
        provider
            .complete_with_operation_id(
                ChatRequest::user_prompt("PROMPT-PAYLOAD-MARKER"),
                operation_id.clone(),
            )
            .await
            .expect("completion succeeds");

        let logged = captured.text();
        let id = operation_id.to_string();
        let start = logged
            .lines()
            .find(|line| line.contains("LLM chat attempt starting"))
            .unwrap_or_else(|| panic!("start line missing; log was: {logged}"));
        assert!(start.contains(&format!("operation_id={id}")), "{start}");
        let success = logged
            .lines()
            .find(|line| line.contains("LLM chat attempt completed"))
            .unwrap_or_else(|| panic!("success line missing; log was: {logged}"));
        assert!(
            success.contains(" INFO "),
            "visible in production: {success}"
        );
        assert!(success.contains(&format!("operation_id={id}")), "{success}");
        assert!(success.contains("status=200"), "{success}");
        assert!(success.contains("duration_ms="), "{success}");
        // Nothing that is not meant for a log line:
        assert!(!logged.contains("PROMPT-PAYLOAD-MARKER"), "{logged}");
        assert!(!logged.contains("ANSWER-PAYLOAD-MARKER"), "{logged}");
        assert!(!logged.contains(api_key), "{logged}");
        // The old `debug!(url, …)` line is gone: no URL is logged.
        assert!(
            !logged.contains(server.uri().as_str()),
            "no URL in logs: {logged}"
        );
    }

    /// Acceptance (f): a rejected attempt logs the operation id, the HTTP
    /// status and the redacted error class — never the error body.
    #[tokio::test]
    async fn the_failure_log_carries_the_id_status_and_class_not_the_body() {
        let (captured, _guard) = install_capture();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("ERROR-BODY-MARKER"))
            .mount(&server)
            .await;

        let provider = OpenAiProvider::new(SecretString::from("sk-test"), "model-x")
            .unwrap()
            .with_dialect(RequestDialect::Compat)
            .with_base_url(server.uri())
            .with_request_id_header();
        let operation_id = LlmOperationId::new();
        let error = provider
            .complete_with_operation_id(ChatRequest::user_prompt("hi"), operation_id.clone())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            crate::LlmError::Provider { status: 500, .. }
        ));

        let logged = captured.text();
        let id = operation_id.to_string();
        let failed = logged
            .lines()
            .find(|line| line.contains("LLM chat attempt failed"))
            .unwrap_or_else(|| panic!("failure line missing; log was: {logged}"));
        assert!(failed.contains(" WARN "), "{failed}");
        assert!(failed.contains(&format!("operation_id={id}")), "{failed}");
        assert!(failed.contains("status=500"), "{failed}");
        assert!(failed.contains("class=\"provider\""), "{failed}");
        assert!(failed.contains("duration_ms="), "{failed}");
        assert!(
            !logged.contains("ERROR-BODY-MARKER"),
            "no error body: {logged}"
        );
    }

    /// Acceptance (f): a timed-out attempt is logged as its own outcome with
    /// the operation id and the redacted class, and the error still classifies
    /// as an ambiguous delivery (the replay policy is untouched).
    #[tokio::test]
    async fn the_timeout_log_carries_the_id_and_class() {
        let (captured, _guard) = install_capture();
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_delay(std::time::Duration::from_millis(2_000)),
            )
            .mount(&server)
            .await;

        let provider = OpenAiProvider::new(SecretString::from("sk-test"), "model-x")
            .unwrap()
            .with_dialect(RequestDialect::Compat)
            .with_base_url(server.uri())
            .with_timeout_secs(1)
            .with_request_id_header();
        let operation_id = LlmOperationId::new();
        let error = provider
            .complete_with_operation_id(ChatRequest::user_prompt("hi"), operation_id.clone())
            .await
            .unwrap_err();
        assert!(
            error.is_ambiguous_delivery(),
            "the replay policy is unchanged: {error}"
        );
        let crate::LlmError::Http(reqwest_error) = &error else {
            panic!("expected a transport error, got {error}");
        };
        assert!(
            reqwest_error.is_timeout(),
            "the failure is a real reqwest timeout"
        );

        let logged = captured.text();
        let id = operation_id.to_string();
        let timed_out = logged
            .lines()
            .find(|line| line.contains("LLM chat attempt timed out"))
            .unwrap_or_else(|| panic!("timeout line missing; log was: {logged}"));
        assert!(timed_out.contains(" WARN "), "{timed_out}");
        assert!(
            timed_out.contains(&format!("operation_id={id}")),
            "{timed_out}"
        );
        assert!(timed_out.contains("class=\"http\""), "{timed_out}");
        assert!(timed_out.contains("duration_ms="), "{timed_out}");
    }

    #[tokio::test]
    async fn official_structured_completion_classifies_whitespace_as_empty_content() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "gpt-empty",
                "choices": [{
                    "message": { "content": "  \n\t" },
                    "finish_reason": "stop"
                }]
            })))
            .mount(&server)
            .await;
        let provider = OpenAiProvider::new(SecretString::from("sk-test"), "gpt-empty")
            .unwrap()
            .with_base_url(server.uri());

        let error = provider
            .complete_structured_raw(
                ChatRequest::user_prompt("return JSON"),
                serde_json::json!({"type": "object", "properties": {}}),
            )
            .await
            .expect_err("whitespace-only output must be empty content");

        assert_eq!(error.class(), "empty-content");
        assert!(
            matches!(error, crate::error::LlmError::EmptyContent { model } if model == "gpt-empty")
        );
    }

    async fn compat_error_for(response: ResponseTemplate) -> crate::LlmError {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(response)
            .mount(&server)
            .await;
        OpenAiProvider::new(SecretString::from("sk-test"), "model-x")
            .unwrap()
            .with_dialect(RequestDialect::Compat)
            .with_base_url(server.uri())
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap_err()
    }

    // The shared hint parser also reads a RetryInfo delay from the body; the
    // typed 429 rounds a fractional delay up so the replay never comes early.
    #[tokio::test]
    async fn a_body_retry_info_delay_reaches_the_typed_rate_limit_rounded_up() {
        let error = compat_error_for(ResponseTemplate::new(429).set_body_json(json!({
            "error": {
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "1.2s"
                }]
            }
        })))
        .await;
        assert!(
            matches!(
                error,
                crate::LlmError::RateLimited {
                    retry_after_secs: Some(2),
                    ..
                }
            ),
            "{error:?}"
        );
    }

    #[test]
    fn retry_hint_seconds_round_up_and_saturate_at_the_largest_hint() {
        use std::time::Duration;

        assert_eq!(whole_seconds_rounded_up(Duration::ZERO), 0);
        assert_eq!(whole_seconds_rounded_up(Duration::from_secs(1)), 1);
        assert_eq!(whole_seconds_rounded_up(Duration::from_millis(1_200)), 2);
        assert_eq!(
            whole_seconds_rounded_up(Duration::new(u64::MAX, 500_000_000)),
            u64::MAX
        );
    }

    #[tokio::test]
    async fn a_gateway_capacity_503_with_retry_after_is_typed_capacity() {
        let error = compat_error_for(
            ResponseTemplate::new(503)
                .insert_header("Retry-After", "3")
                .set_body_json(json!({"error": {"type": "llm_capacity"}})),
        )
        .await;
        assert!(
            matches!(
                error,
                crate::LlmError::Capacity {
                    retry_after_secs: 3,
                    ..
                }
            ),
            "{error:?}"
        );
    }

    /// What a gateway with no backend at all answers.
    const UNAVAILABLE: &str =
        r#"{"error":{"type":"llm_unavailable","message":"no backend is ready"}}"#;

    /// What a gateway that could not read the caller's quota answers. The
    /// message holds a phrase that means exhausted quota elsewhere.
    const QUOTA_UNAVAILABLE: &str =
        r#"{"error":{"type":"quota_unavailable","message":"could not check the monthly quota"}}"#;

    #[tokio::test]
    async fn only_a_typed_503_with_retry_after_is_a_refusal_before_delivery() {
        for (status, retry_after, body, refused) in [
            (503, true, UNAVAILABLE, true),
            (
                503,
                true,
                r#"{"error":{"type":"llm_backend_capacity"}}"#,
                true,
            ),
            (
                503,
                true,
                r#"{"error":{"type":"llm_media_capacity"}}"#,
                true,
            ),
            (
                503,
                true,
                r#"{"error":{"type":"llm_session_capacity"}}"#,
                true,
            ),
            (
                503,
                true,
                r#"{"error":{"type":"llm_cold_prefill_capacity"}}"#,
                true,
            ),
            (503, true, QUOTA_UNAVAILABLE, true),
            (503, false, QUOTA_UNAVAILABLE, false),
            (
                503,
                true,
                r#"{"error":{"type":"token_metering_unavailable"}}"#,
                false,
            ),
            (503, false, UNAVAILABLE, false),
            (502, true, UNAVAILABLE, false),
            (500, true, UNAVAILABLE, false),
            (504, true, UNAVAILABLE, false),
            (503, true, r#"{"error":{"type":"server_error"}}"#, false),
            (503, true, r#"{"error":{"type":"LLM_UNAVAILABLE"}}"#, false),
            (
                503,
                true,
                r#"{"error":{"message":"llm_unavailable"}}"#,
                false,
            ),
            (503, true, r#"{"error":{"type":503}}"#, false),
            (503, true, r#"{"error":"llm_unavailable"}"#, false),
            (503, true, r#"{"type":"llm_unavailable"}"#, false),
            (503, true, r#"{"error":{"type":"llm_unavailable""#, false),
            (503, true, "", false),
        ] {
            let mut response = ResponseTemplate::new(status).set_body_raw(body, "application/json");
            if retry_after {
                response = response.insert_header("Retry-After", "5");
            }
            let error = compat_error_for(response).await;
            let case = format!("{status} retry_after={retry_after} {body}");
            assert_eq!(error.should_fail_over(), refused, "{case}: {error:?}");
            assert_eq!(error.is_ambiguous_delivery(), !refused, "{case}: {error:?}");
            assert_eq!(error.http_status(), Some(status), "{case}");
            if refused {
                assert_eq!(error.class(), "capacity", "{case}");
            }
        }
    }

    /// With no other candidate, the refusal ends the call at once instead of
    /// being quarantined and replayed.
    #[tokio::test]
    async fn an_unavailable_gateway_without_a_reserve_fails_without_waiting() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(503)
                    .insert_header("Retry-After", "5")
                    .set_body_raw(UNAVAILABLE, "application/json"),
            )
            .mount(&server)
            .await;
        let provider = OpenAiProvider::new(SecretString::from("sk-test"), "model-x")
            .unwrap()
            .with_dialect(RequestDialect::Compat)
            .with_base_url(server.uri());
        let admitted =
            crate::AdmittedLlmProvider::new(std::sync::Arc::new(provider), None, None).unwrap();
        let started = std::time::Instant::now();
        let error = admitted
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap_err();
        let elapsed = started.elapsed();
        println!("time to the error: {elapsed:?} ({})", error.class());
        assert!(error.is_provider_unavailable(), "{error:?}");
        assert!(elapsed < std::time::Duration::from_secs(10), "{elapsed:?}");
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }
}
