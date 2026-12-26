//! OpenAI-compatible client (Ollama, vLLM, LM Studio, llama.cpp).
//!
//! Uses the same wire format as [`crate::openai::OpenAiProvider`] but
//! with a configurable base URL (and no key required for most local
//! deployments). Structured output defaults to "parse first JSON object
//! out of the text" because many local engines lack reliable
//! `response_format` honour; operators can opt into strict
//! `response_format=json_schema` for engines that support it.

use std::sync::LazyLock;

use ai_memory_core::Sanitizer;
use async_trait::async_trait;
use regex::Regex;
use secrecy::SecretString;
use tracing::debug;

use crate::error::{LlmError, LlmResult};
use crate::images::hide_image_data;
use crate::openai::{
    OpenAiProvider, RequestDialect, enforce_strict_object_schemas, is_length_truncated,
};
use crate::provider::{DeltaStream, LlmProvider};
use crate::text::{suffix_within_bytes, truncate_with_ellipsis};
use crate::types::{ChatRequest, ChatResponse, LlmOperationId, StructuredResponse};

// Scan reasoning tags and JSON starts in order.
// A reasoning block consumes its draft JSON, but a JSON value encountered
// first must survive intact even when its strings contain reasoning tags.
static REASONING_OR_JSON_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:</?(?:think|thinking|analysis|reasoning)>|[\{\[])").unwrap()
});

static REASONING_CLOSE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)</(?:think|thinking|analysis|reasoning)>").unwrap());

// Matches an outermost ```json ... ``` or ``` ... ``` markdown fence.
static CODE_FENCE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?s)\A\s*```(?:json)?\s*\n(.*?)\n\s*```\s*\z").unwrap());

/// Head/tail excerpt of a failed tolerant parse, for the debug log.
/// Scrubbed with the built-in sanitizer *before* the cut — the same
/// order `provider_error` uses — so a secret straddling the boundary is
/// redacted whole instead of leaking as a recognisable fragment.
/// Provider output can echo prompt content, prompt content can carry
/// page text, and debug logs get shared for support.
fn tolerant_failure_excerpt(cleaned: &str) -> (String, String) {
    let scrubbed = Sanitizer::builtin().scrub(cleaned);
    (
        truncate_with_ellipsis(&scrubbed, 2000),
        suffix_within_bytes(&scrubbed, 2000).to_string(),
    )
}

/// Remove `<think>`, `<thinking>`, `<analysis>`, and `<reasoning>` blocks
/// (case-insensitive) outside JSON values in `s`, then unwrap any surrounding
/// markdown code fence. JSON string contents are copied verbatim.
pub(crate) fn strip_reasoning_blocks(s: &str) -> String {
    let mut stripped = String::with_capacity(s.len());
    let mut cursor = 0;
    let mut saw_unopened_close = false;
    let mut no_closing_tag: Vec<&str> = Vec::new();
    while let Some(token) = REASONING_OR_JSON_RE.find_at(s, cursor) {
        stripped.push_str(&s[cursor..token.start()]);
        cursor = token.end();
        if matches!(token.as_str(), "{" | "[") {
            // JSON strings may contain these literal tags (RFC 8259 §7):
            // https://www.rfc-editor.org/rfc/rfc8259#section-7
            // Let serde locate the end, honoring escapes and nested values,
            // rather than matching a tag inside the answer as a wrapper.
            let mut json = serde_json::Deserializer::from_str(&s[token.start()..])
                .into_iter::<serde_json::Value>();
            if matches!(json.next(), Some(Ok(_))) {
                cursor = token.start() + json.byte_offset();
                stripped.push_str(&s[token.start()..cursor]);
            } else {
                stripped.push_str(token.as_str());
            }
        } else if token.as_str().starts_with("</") {
            // Some chat templates supply the opening tag themselves. Keep
            // the existing first-close rule, unless the prefix already looks
            // like the answer. Closing tags inside JSON never reach this arm.
            if !saw_unopened_close && !stripped.trim_start().starts_with(['{', '[', '`']) {
                stripped.clear();
            } else {
                stripped.push_str(token.as_str());
            }
            saw_unopened_close = true;
        } else {
            let tag = &token.as_str()[1..token.len() - 1];
            if !no_closing_tag
                .iter()
                .any(|seen| seen.eq_ignore_ascii_case(tag))
            {
                let close = REASONING_CLOSE_RE
                    .find_iter(&s[cursor..])
                    .find(|close| close.as_str()[2..close.len() - 1].eq_ignore_ascii_case(tag));
                if let Some(close) = close {
                    cursor += close.end();
                    continue;
                }
                // The cursor only moves forward. Cache each of the four
                // missing closes so repeated unfinished tags cannot rescan
                // the remaining response once per opening tag.
                no_closing_tag.push(tag);
            }
            stripped.push_str(token.as_str());
        }
    }
    stripped.push_str(&s[cursor..]);
    // If the entire remaining payload is wrapped in a code fence, unwrap it
    // so `serde_json::from_str` can see the bare JSON directly.
    if let Some(caps) = CODE_FENCE_RE.captures(stripped.as_ref()) {
        caps[1].trim().to_string()
    } else {
        stripped.trim().to_string()
    }
}

/// OpenAI-compatible provider, parameterised by base URL.
pub struct OpenAiCompatProvider {
    inner: OpenAiProvider,
    name_tag: &'static str,
    /// When `true`, structured output sends a strict `response_format`
    /// instead of the tolerant parser. Set by the factory from
    /// `ProviderConfig::compat_strict` (sourced once by `Config::load`).
    strict: bool,
}

impl OpenAiCompatProvider {
    /// Construct a provider pointed at `base_url` (`LLM_BASE_URL` or
    /// `OLLAMA_HOST`). API key is optional; many local engines accept
    /// any non-empty string.
    ///
    /// # Errors
    /// Returns a `reqwest::Error` if the HTTP client cannot be built.
    pub fn new(
        base_url: impl Into<String>,
        api_key: Option<SecretString>,
        model: impl Into<String>,
    ) -> LlmResult<Self> {
        let key = api_key.unwrap_or_else(|| SecretString::from("dummy"));
        // Local / proxy engines speak the legacy OpenAI wire format
        // only — no `max_completion_tokens`, no model-family caps, no
        // temperature massaging. Swap dialect so the inner provider's
        // per-request quirks don't leak into Ollama / vLLM setups.
        let inner = OpenAiProvider::new(key, model)?
            .with_base_url(base_url)
            .with_dialect(RequestDialect::Compat);
        Ok(Self {
            inner,
            name_tag: "openai-compat",
            strict: false,
        })
    }

    /// Set strict mode. The factory calls this with
    /// `ProviderConfig::compat_strict`; `new` defaults it off so the
    /// tolerant parser stays the zero-config behaviour.
    #[must_use]
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Send `chat_template_kwargs: {"enable_thinking": false}` with every
    /// request, for thinking-capable local engines (vLLM / SGLang serving
    /// Qwen3-class models): the engine otherwise spends the output budget
    /// on a reasoning pass before the structured payload and can truncate
    /// it. The factory calls this with
    /// `ProviderConfig::compat_disable_thinking`; `new` defaults it off so
    /// existing vLLM / Ollama / LM Studio setups are unchanged. Forwarded
    /// to the inner Chat Completions client, where the `Compat` dialect
    /// gate keeps it off the wire for every other dialect.
    #[must_use]
    pub fn with_disable_thinking(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_disable_thinking(enabled);
        self
    }

    /// Repoint the wrapped [`OpenAiProvider`] at another base URL.
    ///
    /// For a wrapper that constructs with a product default and lets the
    /// operator override it — [`crate::OpenCodeProvider`] defaults to Go and
    /// accepts Zen this way. `new` already takes a base URL, so a direct
    /// caller has no need for this.
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.inner = self.inner.with_base_url(url);
        self
    }

    /// Override the per-request timeout on the wrapped
    /// [`OpenAiProvider`]. The factory calls this with
    /// `ProviderConfig::request_timeout_secs`.
    #[must_use]
    pub fn with_timeout_secs(mut self, secs: u64) -> Self {
        self.inner = self.inner.with_timeout_secs(secs);
        self
    }

    /// Omit `stream` or explicitly request a non-streaming JSON response.
    ///
    /// # Errors
    /// Returns [`LlmError::NotConfigured`] for `Some(true)` because this
    /// Chat Completions transport cannot decode SSE responses.
    pub fn with_stream(mut self, stream: Option<bool>) -> LlmResult<Self> {
        if stream == Some(true) {
            return Err(LlmError::NotConfigured(
                "AI_MEMORY_LLM_COMPAT_STREAM (llm_compat_stream) must be false or unset: \
                 openai-compat Chat Completions does not support SSE responses"
                    .into(),
            ));
        }
        self.inner = self.inner.with_stream(stream);
        Ok(self)
    }

    /// Forward reasoning effort to the inner Chat Completions client.
    /// OpenRouter and xAI hosts use their native request shapes.
    #[must_use]
    pub fn with_reasoning_effort(mut self, effort: Option<crate::ReasoningEffort>) -> Self {
        self.inner = self.inner.with_reasoning_effort(effort);
        self
    }

    /// Read the API key from `path` (`llm_api_key_file`) instead of the key
    /// given to [`Self::new`].
    #[must_use]
    pub(crate) fn with_api_key_file(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.inner = self.inner.with_api_key_file(path);
        self
    }

    /// Forward operator-configured headers to the inner client. Aggregators
    /// and gateways behind an OpenAI-compatible endpoint are the common case
    /// for caller-identifying headers.
    #[must_use]
    pub fn with_extra_headers(mut self, headers: crate::ExtraHeaders) -> Self {
        self.inner = self.inner.with_extra_headers(headers);
        self
    }

    /// Forward the caller-identifying defaults to the inner client. Only
    /// [`crate::OpenCodeProvider`] opts in today; the values sit under any
    /// operator-configured header of the same name.
    pub(crate) fn with_client_headers(
        mut self,
        user_agent: &'static str,
        operation_id: &'static str,
    ) -> Self {
        self.inner = self.inner.with_client_headers(user_agent, operation_id);
        self
    }

    /// Send `X-Request-Id` with the logical operation id on every chat
    /// attempt, for gateways that record it (for example as `req=<id>`) and
    /// forward it to the engine. The id is shared by every attempt of one
    /// operation — the strict-to-tolerant fallback reuses it, so one
    /// operation is correlatable end to end. Enabled by the factory only
    /// for the configured `openai-compat` provider;
    /// [`crate::OpenCodeProvider`] keeps its own `x-opencode-session`
    /// contract and does not set it. A static `AI_MEMORY_LLM_HEADERS` entry
    /// for this name is refused at startup on that path.
    #[must_use]
    pub(crate) fn with_request_id_header(mut self) -> Self {
        self.inner = self.inner.with_request_id_header();
        self
    }

    /// Send the `x-ai-memory-*` request metadata headers (workload, and the
    /// workspace, project and user the operation names) on every chat
    /// attempt, next to `X-Request-Id` and from the same operation id, so
    /// the strict-to-tolerant fallback repeats them. The factory calls this
    /// with `ProviderConfig::request_metadata_headers` for the configured
    /// `openai-compat` provider only; [`crate::OpenCodeProvider`] never
    /// does.
    #[must_use]
    pub(crate) fn with_request_metadata_headers(mut self, enabled: bool) -> Self {
        self.inner = self.inner.with_request_metadata_headers(enabled);
        self
    }
    /// Endpoint the inner client will call. Test-visible so
    /// [`crate::OpenCodeProvider`]'s tests can assert Go stays the default
    /// and a Zen override takes effect.
    #[cfg(test)]
    pub(crate) fn base_url(&self) -> &str {
        self.inner.base_url()
    }
}

#[async_trait]
impl LlmProvider for OpenAiCompatProvider {
    fn name(&self) -> &'static str {
        self.name_tag
    }

    fn model(&self) -> &str {
        self.inner.model()
    }

    fn supports_images(&self) -> bool {
        self.inner.supports_images()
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
        self.inner
            .complete_with_operation_id(request, operation_id)
            .await
    }

    async fn complete_stream(&self, request: ChatRequest) -> LlmResult<DeltaStream> {
        // Real SSE streaming through the inner OpenAI provider: same client,
        // headers, timeout, auth and error mapping as `complete` (they all
        // live there); `stream: true` is set per call, never from config.
        self.inner
            .complete_stream(request, LlmOperationId::new())
            .await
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
        let operation_id = operation_id.unwrap_or_default();
        self.complete_structured(request, schema, operation_id)
            .await
    }
}

impl OpenAiCompatProvider {
    async fn complete_structured(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
        operation_id: LlmOperationId,
    ) -> LlmResult<StructuredResponse> {
        // Strict mode: modern local engines
        // honour `response_format=json_schema`. Normalise the schema
        // to the strict subset (additionalProperties:false, full required, no
        // oneOf / no $ref siblings) — the same rewrite the Official dialect
        // applies — and delegate to the inner provider, which sends the
        // response_format. The dialect stays Compat, so the api.openai.com
        // token/temperature quirks do NOT leak into the local engine.
        //
        // Note: `enforce_strict_object_schemas` is invoked here because the
        // inner provider's own normalisation is gated on `RequestDialect::
        // Official` (see openai.rs::complete_structured_raw). The wrapper
        // owns the Compat-side rewrite so a refactor of the inner cannot
        // silently drop it.
        //
        // Fallback path:
        // Fallback on *parse-shape* failures, or when a compatibility endpoint
        // explicitly rejects `response_format` / `json_schema` before model
        // execution. Other provider and transport failures propagate: a
        // retry would hit the same wall and may double latency or token spend.
        //
        // The fallback itself is a SECOND HTTP call to the model — the
        // strict raw call returns parsed JSON or an error, not raw text,
        // so we can't reuse the response body. Operators on engines that
        // routinely fall back (e.g. reasoning models with `<think>` in
        // `content`) should keep `strict=false` to avoid the double call.
        if self.strict {
            let mut strict_schema = schema.clone();
            enforce_strict_object_schemas(&mut strict_schema);
            let strict_result = self
                .inner
                .complete_structured_with_usage(
                    request.clone(),
                    strict_schema,
                    Some(operation_id.clone()),
                )
                .await;
            match strict_result {
                Ok(response) if response.value.is_object() => return Ok(response),
                Ok(_) => {
                    debug!("compat strict: non-object response, falling back to tolerant parser");
                }
                Err(err) if is_parse_shape_error(&err) => {
                    debug!(error = %err, "compat strict parse-shape mismatch, falling back to tolerant parser");
                }
                Err(err) if is_response_format_rejection(&err) => {
                    debug!(error = %err, "compat endpoint rejected response_format, falling back to tolerant parser");
                }
                Err(err) => {
                    // Transport / 5xx / auth / rate-limit: a tolerant retry
                    // would hit the same failure. Propagate so the caller
                    // sees the real cause and can back off appropriately.
                    return Err(err);
                }
            }
        }
        // Default (and strict fallback): most older local engines don't
        // honour `response_format`. Put the schema in the prompt before
        // extracting the first balanced `{…}` object from the response.
        let request = with_tolerant_schema_prompt(request, &schema)?;
        let had_images = request.has_images();
        let (mut res, finish_reason) = self
            .inner
            .complete_with_operation_id_and_finish_reason(request, operation_id)
            .await?;
        if had_images {
            // The errors below name the model, and this one is the reply's.
            res.model = self.inner.model().to_string();
        }
        // A `length` stop means the engine hit its output budget before
        // the JSON could finish (the Qwen3-with-thinking-on case this
        // guard exists for). Terminal and content-free: a tolerant retry
        // would just re-truncate and double the token spend, and the old
        // `unexpected-shape` / `serde` classes pointed at the wrong cause.
        if is_length_truncated(finish_reason.as_deref()) {
            crate::keep_cut_text(&res.text);
            return Err(LlmError::TruncatedResponse {
                model: res.model,
                completion_tokens: res.usage.as_ref().map(|u| u.output_tokens),
            });
        }
        // No content at all (missing, empty, or whitespace-only) is a
        // distinct terminal failure: nothing was produced to parse.
        if res.text.trim().is_empty() {
            return Err(LlmError::EmptyContent { model: res.model });
        }
        // Reasoning models (DeepSeek, Qwen, MiniMax M2.7, …) prepend
        // `<think>…</think>` before the JSON. Strip those blocks (and any
        // surrounding markdown fences) before trying to parse — otherwise
        // `first_json_object` latches onto a `{` inside the reasoning text.
        let cleaned = strip_reasoning_blocks(&res.text);
        let value = match serde_json::from_str::<serde_json::Value>(&cleaned) {
            Ok(v) if v.is_object() => v,
            _ => {
                let Some(slice) = first_json_object(&cleaned) else {
                    // Dump enough text to actually see what the model
                    // returned. 200 chars truncates inside code fences;
                    // 4 KB tells the full story for any reasonable
                    // structured-output response. Includes head + tail
                    // because some failures truncate the closing brace.
                    // A model can repeat its input, so the reply to a
                    // request with images is never logged.
                    if had_images {
                        debug!(total_len = cleaned.len(), "no balanced JSON object found");
                        return Err(no_json_object());
                    }
                    let (head, tail) = tolerant_failure_excerpt(&cleaned);
                    debug!(
                        head = %head,
                        tail = %tail,
                        total_len = cleaned.len(),
                        "no balanced JSON object found"
                    );
                    return Err(no_json_object());
                };
                serde_json::from_str(slice)
                    .map_err(|error| hide_image_data(error.into(), had_images))?
            }
        };
        Ok(StructuredResponse {
            value,
            usage: res.usage,
        })
    }
}

fn no_json_object() -> LlmError {
    LlmError::UnexpectedShape("openai-compat response did not contain a JSON object".into())
}

fn with_tolerant_schema_prompt(
    mut request: ChatRequest,
    schema: &serde_json::Value,
) -> LlmResult<ChatRequest> {
    let schema = serde_json::to_string(schema)?;
    let instruction =
        format!("Return ONE JSON object matching this JSON Schema exactly:\n\n{schema}");
    request.system = Some(match request.system.take() {
        Some(system) if !system.trim().is_empty() => format!("{system}\n\n{instruction}"),
        _ => instruction,
    });
    Ok(request)
}

/// True for errors where a *retry without structured-output coercion*
/// has a real chance of succeeding — i.e. the upstream returned a
/// response, but it wasn't in the shape we wanted. Transport / HTTP /
/// auth errors are excluded because they would just reproduce.
fn is_parse_shape_error(err: &LlmError) -> bool {
    matches!(err, LlmError::UnexpectedShape(_) | LlmError::Serde(_))
}

/// True only when a compatibility endpoint rejected structured-output syntax
/// before generation. 400/422 are the usual rejection; 501 Not Implemented is
/// an engine declaring the capability missing (`structured output is
/// unavailable`). Generic errors are deliberately excluded so auth, quota,
/// model, and malformed-request failures retain their original cause.
fn is_response_format_rejection(err: &LlmError) -> bool {
    let LlmError::Provider { status, body, .. } = err else {
        return false;
    };
    rejects_response_format(*status, body)
}

/// [`is_response_format_rejection`] on the status and the body.
pub(crate) fn rejects_response_format(status: u16, body: &str) -> bool {
    if !matches!(status, 400 | 422 | 501) {
        return false;
    }
    let body = body.to_ascii_lowercase();
    body.contains("response_format")
        || body.contains("json_schema")
        || body.contains("structured output")
        || body.contains("structured-output")
}

/// Find the first balanced `{...}` object in a string, skipping
/// braces that appear inside JSON string literals.
///
/// The naive implementation (only count `{` / `}`) breaks when the
/// model returns markdown content inside a JSON string value — the
/// content commonly contains `{` and `}` in code examples,
/// JSON-as-prose, etc. That throws the depth counter off and
/// either truncates the object early or never closes it. This
/// version tracks whether we're inside a `"..."` literal and
/// honours backslash escapes the JSON spec defines.
///
/// A balanced span that does not parse as a JSON object is braced prose (a
/// `{title}` placeholder before the answer), so the search moves past it to
/// the next one. When none parses, the first balanced span is returned as
/// before, so a malformed answer still surfaces its own parse error.
pub(crate) fn first_json_object(s: &str) -> Option<&str> {
    let start = s.find('{')?;
    let first = &s[start..=balanced_end(s, start)?];
    let mut span = first;
    let mut end = start + first.len();
    loop {
        if serde_json::from_str::<serde_json::Value>(span).is_ok_and(|v| v.is_object()) {
            return Some(span);
        }
        let Some(next) = s[end..].find('{').map(|i| end + i) else {
            return Some(first);
        };
        let Some(close) = balanced_end(s, next) else {
            return Some(first);
        };
        span = &s[next..=close];
        end = close + 1;
    }
}

/// Byte index of the `}` closing the `{` at `start`, string-aware.
fn balanced_end(s: &str, start: usize) -> Option<usize> {
    let mut depth = 0_i32;
    let mut in_string = false;
    let mut escape = false;
    let bytes = s.as_bytes();
    for (i, &b) in bytes[start..].iter().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(start + i);
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use secrecy::SecretString;
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn chat_response_with_content(content: &str) -> serde_json::Value {
        json!({
            "model": "model-x",
            "choices": [{
                "message": { "content": content },
            }],
            "usage": { "prompt_tokens": 1, "completion_tokens": 1 },
        })
    }

    #[test]
    fn tolerant_failure_excerpt_scrubs_secrets_before_truncation() {
        // Provider output can echo prompt content; the debug excerpt must
        // be scrubbed before the head/tail cut, like provider_error does,
        // so a secret straddling the cut is still redacted whole.
        let secret = format!("ghp_{}", "FAKEfake0123".repeat(3));
        let cleaned = format!("prefix {secret} suffix without any json object");
        let (head, tail) = tolerant_failure_excerpt(&cleaned);
        assert!(!head.contains("ghp_"), "head leaked secret: {head}");
        assert!(!tail.contains("ghp_"), "tail leaked secret: {tail}");
        assert!(head.contains("[REDACTED"), "head not scrubbed: {head}");
    }

    fn request_id_of(request: &wiremock::Request) -> Option<String> {
        request
            .headers
            .get(crate::openai::REQUEST_ID_HEADER)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned)
    }

    fn request_body(request: &wiremock::Request) -> serde_json::Value {
        serde_json::from_slice(&request.body).expect("request body is JSON")
    }

    fn system_prompt(body: &serde_json::Value) -> &str {
        body["messages"][0]["content"]
            .as_str()
            .expect("system message content")
    }

    /// Acceptance (a): the header is present on the wire in the accepted
    /// format — a 36-character `[A-Za-z0-9._:-]` value (UUID v7 display
    /// string) well inside the 64-character header contract — and it carries
    /// exactly the operation's id, as a single value.
    #[tokio::test]
    async fn the_request_id_header_carries_the_operation_id() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(chat_response_with_content("ok")),
            )
            .mount(&server)
            .await;

        let provider = OpenAiCompatProvider::new(server.uri(), None, "model-x")
            .expect("provider builds")
            .with_request_id_header();
        let operation_id = LlmOperationId::new();
        provider
            .complete_with_operation_id(ChatRequest::user_prompt("hi"), operation_id.clone())
            .await
            .expect("completion succeeds");

        let requests = server.received_requests().await.expect("requests");
        assert_eq!(requests.len(), 1);
        let value = request_id_of(&requests[0]).expect("x-request-id is on the wire");
        assert_eq!(value, operation_id.to_string());
        // Exactly one value: `reqwest` appends, so a duplicate would be two.
        assert_eq!(
            requests[0]
                .headers
                .get_all(crate::openai::REQUEST_ID_HEADER)
                .into_iter()
                .count(),
            1
        );
        // Accepted format: 36-char UUID v7, inside the <=64 char contract.
        assert_eq!(value.len(), 36, "UUID display form is 36 characters");
        assert!(
            value
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '-')),
            "the gateway accepts [A-Za-z0-9._:-]: {value:?}"
        );
        let uuid = uuid::Uuid::parse_str(&value).expect("valid UUID");
        assert_eq!(uuid.get_version_num(), 7, "time-ordered v7 id");
    }

    /// Acceptance (b): the strict-to-tolerant fallback is a SECOND HTTP
    /// call of the same operation — both attempts must carry the same
    /// `x-request-id`, and only that value.
    #[tokio::test]
    async fn the_strict_fallback_reuses_the_request_id() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(|request: &wiremock::Request| {
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body).expect("request body is JSON");
                if body.get("response_format").is_some() {
                    ResponseTemplate::new(400)
                        .set_body_string("unsupported parameter: response_format")
                } else {
                    ResponseTemplate::new(200)
                        .set_body_json(chat_response_with_content(r#"{"ok":true}"#))
                }
            })
            .mount(&server)
            .await;

        let provider = OpenAiCompatProvider::new(server.uri(), None, "model-x")
            .expect("provider builds")
            .with_strict(true)
            .with_request_id_header();
        let operation_id = LlmOperationId::new();
        let schema = json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
        });
        let response = provider
            .complete_structured_with_usage(
                ChatRequest::user_prompt("emit JSON"),
                schema.clone(),
                Some(operation_id.clone()),
            )
            .await
            .expect("the tolerant fallback parses the JSON");

        assert_eq!(response.value, json!({ "ok": true }));
        let usage = response.usage.unwrap();
        assert_eq!((usage.input_tokens, usage.output_tokens), (1, 1));
        let requests = server.received_requests().await.expect("requests");
        assert_eq!(requests.len(), 2, "strict attempt + tolerant fallback");
        let strict_body = request_body(&requests[0]);
        let tolerant_body = request_body(&requests[1]);
        assert!(strict_body.get("response_format").is_some());
        assert!(tolerant_body.get("response_format").is_none());
        assert!(
            system_prompt(&tolerant_body)
                .contains(&serde_json::to_string(&schema).expect("schema serializes"))
        );
        let expected = operation_id.to_string();
        for request in &requests {
            assert_eq!(
                request_id_of(request),
                Some(expected.clone()),
                "every attempt of one operation carries the same id"
            );
            assert_eq!(
                request
                    .headers
                    .get_all(crate::openai::REQUEST_ID_HEADER)
                    .into_iter()
                    .count(),
                1
            );
        }
    }

    #[tokio::test]
    async fn tolerant_structured_request_includes_schema_in_system_prompt() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(chat_response_with_content(r#"{"proposals":[]}"#)),
            )
            .mount(&server)
            .await;

        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let schema = json!({
            "type": "object",
            "properties": {
                "proposals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "operation": { "type": "string" },
                            "kind": { "type": "string" },
                            "evidence": { "type": "array" },
                            "confidence": { "type": "number" },
                        },
                    },
                },
            },
        });
        let mut request = ChatRequest::user_prompt("review these observations");
        request.system = Some("Keep the existing review rules.".into());
        provider
            .complete_structured_raw(request, schema.clone())
            .await
            .expect("tolerant structured completion succeeds");

        let requests = server.received_requests().await.expect("requests");
        let body = request_body(&requests[0]);
        assert!(body.get("response_format").is_none());
        let system = system_prompt(&body);
        assert!(system.starts_with("Keep the existing review rules."));
        assert!(system.contains(&serde_json::to_string(&schema).expect("schema serializes")));
    }

    /// Acceptance (e): `opencode` routes through this wrapper internally but
    /// keeps its own `x-opencode-session` contract — it must NOT gain the
    /// `x-request-id` header.
    #[tokio::test]
    async fn the_opencode_transport_keeps_its_contract_without_a_request_id() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(chat_response_with_content("ok")),
            )
            .mount(&server)
            .await;

        let provider = crate::OpenCodeProvider::new(SecretString::from("sk-test"), "model-x")
            .expect("provider builds")
            .with_base_url(server.uri());
        let operation_id = LlmOperationId::new();
        provider
            .complete_with_operation_id(ChatRequest::user_prompt("hi"), operation_id.clone())
            .await
            .expect("completion succeeds");

        let requests = server.received_requests().await.expect("requests");
        assert_eq!(requests.len(), 1);
        assert_eq!(
            requests[0]
                .headers
                .get(crate::opencode::OPENCODE_SESSION_HEADER)
                .and_then(|value| value.to_str().ok()),
            Some(operation_id.to_string().as_str()),
            "the x-opencode-session contract is preserved"
        );
        assert!(
            requests[0]
                .headers
                .get(crate::openai::REQUEST_ID_HEADER)
                .is_none(),
            "opencode must not gain the openai-compat x-request-id header"
        );
    }

    fn header_values(request: &wiremock::Request, name: &str) -> Vec<String> {
        request
            .headers
            .get_all(name)
            .into_iter()
            .filter_map(|value| value.to_str().ok())
            .map(str::to_owned)
            .collect()
    }

    async fn ok_server() -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(chat_response_with_content("ok")),
            )
            .mount(&server)
            .await;
        server
    }

    fn metadata_provider(server: &MockServer, enabled: bool) -> OpenAiCompatProvider {
        OpenAiCompatProvider::new(server.uri(), None, "model-x")
            .expect("provider builds")
            .with_request_id_header()
            .with_request_metadata_headers(enabled)
    }

    /// Every workload label reaches the gateway as `x-ai-memory-workload`,
    /// together with the scope and user the call site named.
    #[tokio::test]
    async fn the_metadata_headers_carry_the_workload_and_subject() {
        for workload in [
            crate::LlmWorkload::Consolidation,
            crate::LlmWorkload::Profile,
            crate::LlmWorkload::Dream,
            crate::LlmWorkload::Lint,
            crate::LlmWorkload::Unspecified,
        ] {
            let server = ok_server().await;
            let operation_id =
                LlmOperationId::for_workload(workload).with_subject(crate::LlmSubject {
                    workspace: Some("acme".into()),
                    project: Some("billing-api".into()),
                    user: Some("alice".into()),
                });
            metadata_provider(&server, true)
                .complete_with_operation_id(ChatRequest::user_prompt("hi"), operation_id)
                .await
                .expect("completion succeeds");

            let requests = server.received_requests().await.expect("requests");
            assert_eq!(requests.len(), 1);
            for (name, expected) in [
                (crate::openai::WORKLOAD_HEADER, workload.as_str()),
                (crate::openai::WORKSPACE_HEADER, "acme"),
                (crate::openai::PROJECT_HEADER, "billing-api"),
                (crate::openai::USER_HEADER, "alice"),
            ] {
                assert_eq!(header_values(&requests[0], name), vec![expected], "{name}");
            }
        }
    }

    /// Off by default: a configured gateway sees no new header.
    #[tokio::test]
    async fn the_metadata_headers_stay_off_unless_enabled() {
        let server = ok_server().await;
        let operation_id = LlmOperationId::for_workload(crate::LlmWorkload::Dream).with_subject(
            crate::LlmSubject {
                workspace: Some("acme".into()),
                project: Some("billing-api".into()),
                user: Some("alice".into()),
            },
        );
        metadata_provider(&server, false)
            .complete_with_operation_id(ChatRequest::user_prompt("hi"), operation_id)
            .await
            .expect("completion succeeds");

        let requests = server.received_requests().await.expect("requests");
        assert!(request_id_of(&requests[0]).is_some());
        for name in crate::openai::REQUEST_METADATA_HEADERS {
            assert!(header_values(&requests[0], name).is_empty(), "{name}");
        }
    }

    /// An operation without a single scope or user sends only what it
    /// knows: never a guessed value, and never an empty header. A value
    /// that cannot be a header (a control character) is left out too.
    #[tokio::test]
    async fn the_metadata_headers_omit_what_the_operation_does_not_know() {
        let server = ok_server().await;
        let operation_id = LlmOperationId::for_workload(crate::LlmWorkload::Profile).with_subject(
            crate::LlmSubject {
                workspace: Some("acme".into()),
                project: Some("billing\napi".into()),
                user: None,
            },
        );
        metadata_provider(&server, true)
            .complete_with_operation_id(ChatRequest::user_prompt("hi"), operation_id)
            .await
            .expect("completion succeeds");
        metadata_provider(&server, true)
            .complete_with_operation_id(
                ChatRequest::user_prompt("hi"),
                LlmOperationId::for_workload(crate::LlmWorkload::QueryAnswer),
            )
            .await
            .expect("completion succeeds");
        metadata_provider(&server, true)
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .expect("completion succeeds");

        let requests = server.received_requests().await.expect("requests");
        assert_eq!(requests.len(), 3);
        assert_eq!(
            header_values(&requests[0], crate::openai::WORKLOAD_HEADER),
            vec!["profile"]
        );
        assert_eq!(
            header_values(&requests[0], crate::openai::WORKSPACE_HEADER),
            vec!["acme"]
        );
        assert!(header_values(&requests[0], crate::openai::PROJECT_HEADER).is_empty());
        assert!(header_values(&requests[0], crate::openai::USER_HEADER).is_empty());
        assert_eq!(
            header_values(&requests[1], crate::openai::WORKLOAD_HEADER),
            vec!["query-answer"]
        );
        assert_eq!(
            header_values(&requests[2], crate::openai::WORKLOAD_HEADER),
            vec!["unspecified"]
        );
        for request in &requests[1..] {
            for name in [
                crate::openai::WORKSPACE_HEADER,
                crate::openai::PROJECT_HEADER,
                crate::openai::USER_HEADER,
            ] {
                assert!(header_values(request, name).is_empty(), "{name}");
            }
        }
    }

    /// The strict-to-tolerant fallback is a second attempt of the same
    /// operation: it repeats every metadata header, once per name.
    #[tokio::test]
    async fn the_strict_fallback_repeats_the_metadata_headers_once() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(|request: &wiremock::Request| {
                let body: serde_json::Value =
                    serde_json::from_slice(&request.body).expect("request body is JSON");
                if body.get("response_format").is_some() {
                    ResponseTemplate::new(400)
                        .set_body_string("unsupported parameter: response_format")
                } else {
                    ResponseTemplate::new(200)
                        .set_body_json(chat_response_with_content(r#"{"ok":true}"#))
                }
            })
            .mount(&server)
            .await;

        let provider = metadata_provider(&server, true).with_strict(true);
        let operation_id = LlmOperationId::for_workload(crate::LlmWorkload::Consolidation)
            .with_subject(crate::LlmSubject {
                workspace: Some("acme".into()),
                project: Some("billing-api".into()),
                user: Some("alice".into()),
            });
        provider
            .complete_structured_raw_with_operation_id(
                ChatRequest::user_prompt("emit JSON"),
                json!({
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"],
                }),
                operation_id,
            )
            .await
            .expect("the tolerant fallback parses the JSON");

        let requests = server.received_requests().await.expect("requests");
        assert_eq!(requests.len(), 2, "strict attempt + tolerant fallback");
        for request in &requests {
            for (name, expected) in [
                (crate::openai::WORKLOAD_HEADER, "consolidation"),
                (crate::openai::WORKSPACE_HEADER, "acme"),
                (crate::openai::PROJECT_HEADER, "billing-api"),
                (crate::openai::USER_HEADER, "alice"),
            ] {
                assert_eq!(header_values(request, name), vec![expected], "{name}");
            }
        }
    }

    /// `opencode` routes through this wrapper but never opts in: its
    /// requests carry no `x-ai-memory-*` metadata.
    #[tokio::test]
    async fn the_opencode_transport_never_sends_the_metadata_headers() {
        let server = ok_server().await;
        let provider = crate::OpenCodeProvider::new(SecretString::from("sk-test"), "model-x")
            .expect("provider builds")
            .with_base_url(server.uri());
        let operation_id = LlmOperationId::for_workload(crate::LlmWorkload::Dream).with_subject(
            crate::LlmSubject {
                workspace: Some("acme".into()),
                project: Some("billing-api".into()),
                user: Some("alice".into()),
            },
        );
        provider
            .complete_with_operation_id(ChatRequest::user_prompt("hi"), operation_id)
            .await
            .expect("completion succeeds");

        let requests = server.received_requests().await.expect("requests");
        assert_eq!(requests.len(), 1);
        for name in crate::openai::REQUEST_METADATA_HEADERS {
            assert!(header_values(&requests[0], name).is_empty(), "{name}");
        }
    }

    /// The low-level constructor stays tolerant so wrappers can choose their
    /// own compatibility policy; runtime configuration supplies the default.
    #[test]
    fn strict_defaults_off_and_can_be_overridden() {
        let p = OpenAiCompatProvider::new("http://localhost:11434/v1", None, "mistral-nemo")
            .expect("provider builds");
        assert!(!p.strict);
        let p = p.with_strict(true);
        assert!(p.strict);
    }

    /// The thinking switch is opt-in at the wrapper too: `new` leaves it
    /// off (existing vLLM / Ollama / LM Studio setups are unchanged) and
    /// `with_disable_thinking` forwards it to the inner client.
    #[test]
    fn disable_thinking_defaults_off_and_reaches_the_inner_provider() {
        let p = OpenAiCompatProvider::new("http://localhost:11434/v1", None, "qwen3.8-27b")
            .expect("provider builds");
        assert!(!p.inner.disable_thinking());
        let p = p.with_disable_thinking(true);
        assert!(p.inner.disable_thinking());
    }

    #[test]
    fn compat_stream_builder_rejects_sse() {
        let provider = OpenAiCompatProvider::new("http://localhost:11434/v1", None, "model-x")
            .expect("provider builds");
        let error = provider
            .with_stream(Some(true))
            .err()
            .expect("SSE must be refused before any request");
        assert!(matches!(error, LlmError::NotConfigured(_)));
    }

    #[test]
    fn timeout_override_reaches_the_inner_provider() {
        let p = OpenAiCompatProvider::new("http://localhost:11434/v1", None, "mistral-nemo")
            .expect("provider builds")
            .with_timeout_secs(45);
        assert_eq!(
            p.inner.request_timeout(),
            std::time::Duration::from_secs(45)
        );
    }

    #[test]
    fn only_explicit_response_format_rejections_are_retryable() {
        assert!(is_response_format_rejection(&LlmError::Provider {
            status: 400,
            body: "unsupported parameter: response_format".into(),
            retry_after: None,
        }));
        assert!(is_response_format_rejection(&LlmError::Provider {
            status: 422,
            body: "json_schema is not supported".into(),
            retry_after: None,
        }));
        // Production shape: an engine without structured output answers 501.
        assert!(is_response_format_rejection(&LlmError::Provider {
            status: 501,
            body: r#"{"error":{"message":"structured output is unavailable","type":"api_error","param":null,"code":null}}"#.into(),
            retry_after: None,
        }));
        assert!(!is_response_format_rejection(&LlmError::Provider {
            status: 501,
            body: "not implemented".into(),
            retry_after: None,
        }));
        assert!(!is_response_format_rejection(&LlmError::Provider {
            status: 400,
            body: "unknown model".into(),
            retry_after: None,
        }));
        assert!(!is_response_format_rejection(&LlmError::Provider {
            status: 401,
            body: "response_format requires authentication".into(),
            retry_after: None,
        }));
    }

    /// Parse-shape failures are retryable. Provider capability rejection is
    /// classified separately; generic provider and transport failures are not.
    #[test]
    fn is_parse_shape_error_classifies_correctly() {
        // Shape failures → fall back.
        assert!(is_parse_shape_error(&LlmError::UnexpectedShape(
            "no JSON object".into()
        )));
        assert!(is_parse_shape_error(&LlmError::Serde(
            "trailing comma".into()
        )));
        // Transport / HTTP / auth → propagate.
        assert!(!is_parse_shape_error(&LlmError::Provider {
            status: 500,
            body: "engine boom".into(),
            retry_after: None,
        }));
        assert!(!is_parse_shape_error(&LlmError::Provider {
            status: 401,
            body: "unauthorized".into(),
            retry_after: None,
        }));
        assert!(!is_parse_shape_error(&LlmError::Provider {
            status: 429,
            body: "rate limited".into(),
            retry_after: None,
        }));
    }

    #[test]
    fn first_json_object_finds_balanced_object() {
        assert_eq!(first_json_object("noise {\"k\":1} more"), Some("{\"k\":1}"));
        assert_eq!(
            first_json_object("text {\"a\":{\"b\":2}} trailing"),
            Some("{\"a\":{\"b\":2}}"),
        );
        assert_eq!(first_json_object("no json here"), None);
    }

    /// Prose before the answer can carry its own braces (a `{title}`
    /// placeholder, a `{…}` aside). Those are balanced but not JSON, so the
    /// answer object after them must still be found.
    #[test]
    fn first_json_object_skips_braced_prose_before_the_answer() {
        assert_eq!(
            first_json_object("Fill the {title} field.\n{\"findings\":[]}"),
            Some("{\"findings\":[]}"),
        );
        // A truncated answer still finds nothing rather than an inner object.
        assert_eq!(first_json_object("{\"findings\":[{\"k\":1}"), None);
    }

    // ── strip_reasoning_blocks ───────────────────────────────────────────

    /// A `<think>` block whose body contains braces must be stripped so the
    /// real JSON object is found rather than a brace inside the think text.
    #[test]
    fn strip_think_block_with_braces_before_json() {
        let input = "<think>maybe {a:1} or {b:2}?</think>\n{\"findings\":[]}";
        let cleaned = strip_reasoning_blocks(input);
        let v: serde_json::Value =
            serde_json::from_str(&cleaned).expect("should parse to the real JSON object");
        assert!(v.is_object());
        assert_eq!(v["findings"], serde_json::json!([]));
    }

    /// A chat template that opens the reasoning block itself leaves the
    /// completion with reasoning text and a bare `</think>`. Without the
    /// opening tag the paired-block regex never matched, and the brace
    /// extractor took a draft object out of the reasoning instead of the
    /// answer.
    #[test]
    fn strip_reasoning_without_its_opening_tag() {
        let input = "Okay, the schema wants {\"findings\":[\"draft\"]} roughly.\n</think>\n\n{\"findings\":[]}";
        let cleaned = strip_reasoning_blocks(input);
        let v: serde_json::Value = serde_json::from_str(&cleaned).expect("the real answer");
        assert_eq!(v["findings"], serde_json::json!([]));

        let upper = strip_reasoning_blocks("Let me think.</THINKING>```json\n{\"a\":1}\n```");
        assert_eq!(upper, "{\"a\":1}");
    }

    /// A JSON answer that merely mentions a closing tag in a string value is
    /// not reasoning and must come through intact.
    #[test]
    fn closing_tag_inside_the_json_answer_is_kept() {
        let input = "{\"body\":\"models end reasoning with </think>\"}";
        assert_eq!(strip_reasoning_blocks(input), input);
        let fenced = "```json\n{\"body\":\"a </think> tag\"}\n```";
        assert_eq!(
            strip_reasoning_blocks(fenced),
            "{\"body\":\"a </think> tag\"}"
        );
    }

    #[test]
    fn reasoning_tags_in_json_members_and_nested_values_are_kept() {
        let input = r#"{"<think>key</think>":[{"body":"<analysis>nested</analysis>"}]}"#;
        assert_eq!(strip_reasoning_blocks(input), input);
    }

    /// An unmatched draft brace in reasoning must not hide the template's
    /// closing tag or prevent the following answer from being protected.
    #[test]
    fn malformed_reasoning_draft_still_reaches_the_answer() {
        let answer = r#"{"body":"<think>literal</think>"}"#;
        for prefix in [
            "Rough draft {not JSON</think>\n",
            "<analysis>Rough draft {not JSON</analysis>\n",
        ] {
            assert_eq!(strip_reasoning_blocks(&format!("{prefix}{answer}")), answer);
        }
    }

    #[test]
    fn a_literal_opening_tag_does_not_consume_a_later_reasoning_block() {
        let answer = r#"{"body":"an opening <think> tag"}"#;
        assert_eq!(
            strip_reasoning_blocks(&format!("{answer}<think>actual reasoning</think>")),
            answer
        );
    }

    #[test]
    fn many_unclosed_reasoning_tags_preserve_prose() {
        let input = "<think>{<thinking>[<analysis>{<REASONING>[".repeat(2048);
        assert_eq!(strip_reasoning_blocks(&input), input);
    }

    /// `<analysis>` prefix is also stripped.
    #[test]
    fn strip_analysis_block() {
        let input = "<analysis>I reviewed the pages.</analysis>\n{\"key\":\"value\"}";
        let cleaned = strip_reasoning_blocks(input);
        let v: serde_json::Value = serde_json::from_str(&cleaned).expect("parse");
        assert_eq!(v["key"], "value");
    }

    /// A lone ```` ```json\n{...}\n``` ```` fence is unwrapped so the JSON
    /// is directly parseable.
    #[test]
    fn strip_json_code_fence() {
        let input = "```json\n{\"answer\":42}\n```";
        let cleaned = strip_reasoning_blocks(input);
        let v: serde_json::Value = serde_json::from_str(&cleaned).expect("parse");
        assert_eq!(v["answer"], 42);
    }

    /// A plain JSON object with no reasoning prefix must survive unchanged
    /// (modulo trimming).
    #[test]
    fn plain_json_unchanged() {
        let input = "{\"hello\":\"world\"}";
        let cleaned = strip_reasoning_blocks(input);
        assert_eq!(cleaned, input);
    }

    /// Tag matching is case-insensitive — `<THINK>` is stripped just like
    /// `<think>`.
    #[test]
    fn strip_is_case_insensitive() {
        let input = "<THINK>uppercase</THINK>\n{\"ok\":true}";
        let cleaned = strip_reasoning_blocks(input);
        let v: serde_json::Value = serde_json::from_str(&cleaned).expect("parse");
        assert_eq!(v["ok"], true);
    }

    // ---- complete_stream: real SSE over the Chat Completions wire ----

    fn sse_body(chunks: &[&str]) -> String {
        let mut body = String::new();
        for chunk in chunks {
            body.push_str("data: ");
            body.push_str(chunk);
            body.push_str("\n\n");
        }
        body
    }

    async fn collect_deltas(mut stream: crate::DeltaStream) -> (Vec<String>, Vec<crate::LlmError>) {
        use futures_util::StreamExt;
        let mut texts = Vec::new();
        let mut errors = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(text) => texts.push(text),
                Err(error) => errors.push(error),
            }
        }
        (texts, errors)
    }

    #[tokio::test]
    async fn complete_stream_yields_delta_content_until_done() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(sse_body(&[
                r#"{"choices":[{"delta":{"content":"Hel"}}]}"#,
                r#"{"choices":[{"delta":{"content":"lo"}}]}"#,
                "[DONE]",
            ])))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["Hel".to_string(), "lo".to_string()]);
        // `stream: true` went out on THIS call.
        let requests = server.received_requests().await.expect("requests");
        assert_eq!(request_body(&requests[0])["stream"], json!(true));
    }

    #[tokio::test]
    async fn complete_stream_ignores_reasoning_content_and_non_data_lines() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_string(
                    ": ping\nevent: message\ndata: {\"choices\":[{\"delta\":{\"reasoning_content\":\"thinking\",\"content\":null}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n",
                ),
            )
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["x".to_string()], "reasoning is ignored");
    }

    #[tokio::test]
    async fn complete_stream_maps_http_errors_like_complete() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let error = match provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
        {
            Ok(_) => panic!("500 is an error"),
            Err(error) => error,
        };
        assert!(
            matches!(&error, crate::LlmError::Provider { status: 500, .. }),
            "{error:?}"
        );
    }

    #[tokio::test]
    async fn complete_stream_truncated_body_errors_after_the_deltas() {
        let server = MockServer::start().await;
        // One delta, then the body ends without `[DONE]`.
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_string("data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\n"),
            )
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert_eq!(texts, vec!["x".to_string()], "received deltas are kept");
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(
            matches!(&errors[0], crate::LlmError::TruncatedResponse { .. }),
            "{:?}",
            errors[0]
        );
    }

    #[tokio::test]
    async fn complete_stream_carries_the_same_auth_as_complete() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(sse_body(&["[DONE]"])))
            .mount(&server)
            .await;
        let provider = OpenAiCompatProvider::new(
            server.uri(),
            Some(SecretString::from("sk-stream")),
            "model-x",
        )
        .expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        collect_deltas(stream).await;
        let requests = server.received_requests().await.expect("requests");
        assert_eq!(
            requests[0]
                .headers
                .get("authorization")
                .and_then(|value| value.to_str().ok()),
            Some("Bearer sk-stream")
        );
    }

    // ---- review round: SSE error events + framing (F1/F2) ----

    /// The review's F1 probe, as a test: an error JSON between two deltas
    /// stops the stream — the later delta is never delivered.
    #[tokio::test]
    async fn probe_error_json_in_middle_is_not_ignored() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "data: {\"choices\":[{\"delta\":{\"content\":\"before\"}}]}\n\n\
                 data: {\"error\":{\"message\":\"boom\"}}\n\n\
                 data: {\"choices\":[{\"delta\":{\"content\":\"after\"}}]}\n\n\
                 data: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert_eq!(errors.len(), 1, "texts={texts:?}, errors={errors:?}");
        assert_eq!(texts, vec!["before".to_string()]);
    }

    /// The review's F2 probe, as a test: one JSON event split over two
    /// `data:` lines is reassembled (joined with `\n`) before parsing.
    #[tokio::test]
    async fn probe_multiline_data_event_is_reassembled() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "data: {\"choices\": [\n\
                 data: {\"delta\":{\"content\":\"x\"}}]}\n\n\
                 data: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "texts={texts:?}, errors={errors:?}");
        assert_eq!(texts, vec!["x".to_string()]);
    }

    #[tokio::test]
    async fn an_event_named_error_stops_the_stream() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "data: {\"choices\":[{\"delta\":{\"content\":\"before\"}}]}\n\n\
                 event: error\ndata: boom\n\n\
                 data: {\"choices\":[{\"delta\":{\"content\":\"after\"}}]}\n\n\
                 data: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert_eq!(errors.len(), 1, "texts={texts:?}, errors={errors:?}");
        assert_eq!(texts, vec!["before".to_string()]);
    }

    #[tokio::test]
    async fn sse_crlf_line_endings_are_accepted() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\r\n\r\ndata: [DONE]\r\n\r\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["x".to_string()]);
    }

    #[tokio::test]
    async fn sse_cr_only_line_endings_are_accepted() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\r\rdata: [DONE]\r\r",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["x".to_string()]);
    }

    #[tokio::test]
    async fn sse_data_without_a_space_is_accepted() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "data:{\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["x".to_string()]);
    }

    #[tokio::test]
    async fn sse_comments_id_and_retry_lines_are_ignored() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                ": ping\nid: 7\nretry: 5000\nevent: message\ndata: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["x".to_string()]);
    }

    /// A minimal HTTP server answering every request with `body`, written in
    /// `chunk_size` pieces with a tiny pause — the parser sees lines (and
    /// multibyte characters) split across byte chunks.
    async fn raw_sse_server(body: &str, chunk_size: usize) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let body = body.to_string();
        tokio::spawn(async move {
            // Serve every connection the client opens with the same body.
            while let Ok((mut socket, _)) = listener.accept().await {
                // Read the request head first so the request is delivered
                // before the response starts.
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while head.len() < 65536 {
                    if socket.read_exact(&mut byte).await.is_err() {
                        break;
                    }
                    head.push(byte[0]);
                    if head.ends_with(b"\r\n\r\n") {
                        break;
                    }
                }
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                if socket.write_all(head.as_bytes()).await.is_err() {
                    continue;
                }
                for chunk in body.as_bytes().chunks(chunk_size) {
                    if socket.write_all(chunk).await.is_err() {
                        break;
                    }
                    socket.flush().await.unwrap();
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
                let _ = socket.shutdown().await;
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn sse_lines_split_across_byte_chunks_are_reassembled() {
        // One byte at a time: every line (and the blank separators) split.
        let uri = raw_sse_server(
            "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n",
            1,
        )
        .await;
        let provider = OpenAiCompatProvider::new(uri, None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["x".to_string()]);
    }

    #[tokio::test]
    async fn sse_utf8_split_across_chunks_is_preserved() {
        // Byte-at-a-byte delivery cuts "café" mid-character.
        let uri = raw_sse_server(
            "data: {\"choices\":[{\"delta\":{\"content\":\"café ☕\"}}]}\n\ndata: [DONE]\n\n",
            1,
        )
        .await;
        let provider = OpenAiCompatProvider::new(uri, None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["café ☕".to_string()]);
    }

    // ---- review round 2: events without data are ignored (F1) ----

    /// The review's probe, as a test: an event-only heartbeat (`event:` with
    /// no `data:`) is ignored — it must not error the stream, and the delta
    /// after it still arrives.
    #[tokio::test]
    async fn probe_event_without_data_is_ignored() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "event: message\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["x".to_string()]);
    }

    /// A comment-only event block is ignored too.
    #[tokio::test]
    async fn a_comment_only_event_is_ignored() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                ": ping\n: pong\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["x".to_string()]);
    }

    /// An empty `data:` (alone, and after an `event:` line) is ignored.
    #[tokio::test]
    async fn an_empty_data_event_is_ignored() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "data:\n\nevent: message\ndata:\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["x".to_string()]);
    }

    // ---- review round 3: `event: error` with empty/whitespace data (F1) ----

    /// An `event: error` with EMPTY data still ends the stream with an
    /// error: the data-less ignore must not swallow a provider failure, and
    /// the delta after it is never delivered.
    #[tokio::test]
    async fn error_event_is_not_ignored() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "data: {\"choices\":[{\"delta\":{\"content\":\"before\"}}]}\n\n\
                 event: error\ndata:\n\n\
                 data: {\"choices\":[{\"delta\":{\"content\":\"after\"}}]}\n\n\
                 data: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert_eq!(errors.len(), 1, "texts={texts:?}, errors={errors:?}");
        assert_eq!(texts, vec!["before".to_string()]);
    }

    /// The whitespace-only variant: same obligation.
    #[tokio::test]
    async fn an_error_event_with_whitespace_only_data_is_not_ignored() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "data: {\"choices\":[{\"delta\":{\"content\":\"before\"}}]}\n\n\
                 event: error\ndata:   \n\n\
                 data: {\"choices\":[{\"delta\":{\"content\":\"after\"}}]}\n\n\
                 data: [DONE]\n\n",
            ))
            .mount(&server)
            .await;
        let provider =
            OpenAiCompatProvider::new(server.uri(), None, "model-x").expect("provider builds");
        let stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let (texts, errors) = collect_deltas(stream).await;
        assert_eq!(errors.len(), 1, "texts={texts:?}, errors={errors:?}");
        assert_eq!(texts, vec!["before".to_string()]);
    }

    /// What a model may write around, inside or instead of its JSON step.
    const REPLY_PARTS: [&str; 20] = [
        "{",
        "}",
        "[",
        "]",
        "\"",
        "\\",
        ":",
        ",",
        "\"kind\"",
        "\"tool\"",
        "null",
        "1e999",
        "é🦀",
        "```",
        "```json\n",
        "\n",
        "\r\n",
        "<think>",
        "</think>",
        "</",
    ];

    // Mutations captured: a slice cut one byte short, reasoning left in the
    // text the object is searched in.
    #[test]
    fn a_step_is_found_in_any_reply_and_no_reply_panics() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let reply = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let served = reply.clone();
        let server = runtime.block_on(async {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(move |_: &wiremock::Request| {
                    ResponseTemplate::new(200)
                        .set_body_json(chat_response_with_content(&served.lock().unwrap()))
                })
                .mount(&server)
                .await;
            server
        });
        let provider = OpenAiCompatProvider::new(server.uri(), None, "model-x").unwrap();
        ai_memory_test_support::prop::check("reply parser", 400, |g| {
            let noise = |g: &mut ai_memory_test_support::prop::Gen, most: usize| -> String {
                (0..g.below(most)).map(|_| g.pick(&REPLY_PARTS)).collect()
            };
            let step = g.once_in(2).then(|| {
                json!({"kind": "tool", "tool": "search",
                       "args": {"query": noise(g, 12), "é": [null, {"}": noise(g, 4)}]}})
            });
            let text = match &step {
                None => noise(g, 30),
                Some(step) => {
                    let thought = noise(g, 8).replace("think>", "");
                    let thought =
                        ["", &*format!("<think>{thought}</think>\n")][g.below(2)].to_owned();
                    let (open, close) = [
                        ("", ""),
                        ("```json\n", "\n```"),
                        ("Aqui está: ", "\nPronto."),
                    ][g.below(3)];
                    format!("{thought}{open}{step}{close}")
                }
            };
            *reply.lock().unwrap() = text.clone();
            let schema = json!({"type": "object"});
            let request = ChatRequest::user_prompt("step");
            let given = runtime.block_on(provider.complete_structured_raw(request, schema));
            match (&step, given) {
                (Some(step), Ok(value)) if value == *step => Ok(()),
                (None, Ok(value)) if value.is_object() => Ok(()),
                (None, Err(_)) => Ok(()),
                (_, given) => Err(format!("{text:?}\ngave {given:?}")),
            }
        });
    }
}
