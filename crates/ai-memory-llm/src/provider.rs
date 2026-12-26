//! [`LlmProvider`] trait — the only abstraction the rest of the
//! workspace depends on.

use std::sync::Arc;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;

use crate::error::LlmResult;
use crate::types::{ChatRequest, ChatResponse, LlmOperationId, StructuredResponse};

/// A streaming completion: text deltas as they arrive, in order. A failure
/// to establish the stream is the establishing call's own `LlmResult`;
/// failures during the stream surface as `Err` items (the caller may keep
/// the deltas already received). Sendable so it crosses task boundaries like
/// the rest of the trait's surface.
pub type DeltaStream =
    std::pin::Pin<Box<dyn futures_util::Stream<Item = LlmResult<String>> + Send>>;

/// Provider-agnostic chat-completion + structured-output API.
///
/// Implementations must be `Send + Sync` so the MCP server / hook
/// router can stash an `Arc<dyn LlmProvider>` and call it from any
/// tokio task. Errors map onto [`LlmError`](crate::LlmError).
///
/// To keep the trait dyn-compatible, the structured-output API takes
/// a raw `serde_json::Value` schema in and yields a raw value out.
/// Use the [`complete_structured`] free function for typed payloads.
#[async_trait]
pub trait LlmProvider: Send + Sync {
    /// Friendly provider name (e.g. `"anthropic"`).
    fn name(&self) -> &'static str;

    /// The model identifier this provider will hit.
    fn model(&self) -> &str;

    /// Whether a user message's images reach the model.
    ///
    /// This reports what the provider can send, not what the configured model
    /// can see. A provider that returns `false`, the default, refuses a
    /// request with images with
    /// [`LlmError::ImagesUnsupported`](crate::LlmError::ImagesUnsupported)
    /// before any network call. A wrapper must forward its inner provider's
    /// answer.
    fn supports_images(&self) -> bool {
        false
    }

    /// Plain text completion.
    async fn complete(&self, request: ChatRequest) -> LlmResult<ChatResponse>;

    /// Plain text completion associated with an existing logical operation.
    ///
    /// Providers that do not expose operation identity on the wire use the
    /// ordinary completion path unchanged.
    async fn complete_with_operation_id(
        &self,
        request: ChatRequest,
        _operation_id: LlmOperationId,
    ) -> LlmResult<ChatResponse> {
        self.complete(request).await
    }

    /// JSON-schema-constrained completion. Returns the unparsed
    /// JSON the provider produced.
    ///
    /// Implementations *must* reject responses with unknown fields at
    /// deserialisation time (cognee #2840 lesson: silent kwarg-drop in
    /// the wrapper is the #1 source of provider-drift bugs).
    async fn complete_structured_raw(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
    ) -> LlmResult<serde_json::Value>;

    /// Structured completion associated with an existing logical operation.
    ///
    /// The default preserves existing provider behavior. Providers with
    /// operation-aware request metadata override this method so retries and
    /// compatibility fallbacks retain one identifier.
    async fn complete_structured_raw_with_operation_id(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
        _operation_id: LlmOperationId,
    ) -> LlmResult<serde_json::Value> {
        self.complete_structured_raw(request, schema).await
    }

    /// Structured completion with optional provider-reported usage. Forward
    /// the caller's original entry point for providers that return JSON only.
    async fn complete_structured_with_usage(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
        operation_id: Option<LlmOperationId>,
    ) -> LlmResult<StructuredResponse> {
        let value = match operation_id {
            Some(id) => {
                self.complete_structured_raw_with_operation_id(request, schema, id)
                    .await?
            }
            None => self.complete_structured_raw(request, schema).await?,
        };
        Ok(StructuredResponse { value, usage: None })
    }

    /// Per-candidate health entries for an ordered LLM fallback chain.
    ///
    /// Empty for a plain, non-chained provider (the default). A wrapping
    /// decorator (health recording) must forward this to its inner
    /// provider; [`FallbackLlmProvider`](crate::fallback::FallbackLlmProvider)
    /// is the only implementation that returns a non-empty list.
    /// [`ProviderHealth`](crate::health::ProviderHealth) reads this at
    /// snapshot time — it never probes providers or generates traffic on
    /// its own.
    fn candidate_health(&self) -> Vec<crate::health::CandidateHealth> {
        Vec::new()
    }

    /// This provider admitted through the lane reserved for work a person
    /// waits on, when the server configured one
    /// (`llm_interactive_max_in_flight`). `None`, the default, means there is
    /// a single lane. A decorator above admission must forward this, wrapped
    /// in itself. Callers use [`interactive_lane`].
    fn interactive(&self) -> Option<Arc<dyn LlmProvider>> {
        None
    }

    /// How many calls the server's single background admission runs at once,
    /// when this provider goes through it. `None`, the default, means it does
    /// not: there is no admission, or this is the interactive lane, which has
    /// permits of its own.
    ///
    /// [`LlmSlotScheduler`](crate::LlmSlotScheduler) hands out no more slots
    /// than this to such calls, so one that would only queue below it never
    /// holds a slot an interactive call needs. A decorator above admission
    /// must forward this.
    fn shared_in_flight_limit(&self) -> Option<usize> {
        None
    }

    /// Streaming text completion: yields the answer text as deltas as the
    /// provider produces them.
    ///
    /// The default runs [`LlmProvider::complete`] and yields its text as a
    /// single delta, so every existing provider keeps working unchanged;
    /// providers with a real streaming wire format override it, and every
    /// wrapper must forward this to its inner provider (the default would
    /// otherwise swallow the streaming through a non-streaming `complete`).
    async fn complete_stream(&self, request: ChatRequest) -> LlmResult<DeltaStream> {
        let response = self.complete(request).await?;
        Ok(Box::pin(futures_util::stream::once(async move {
            Ok::<String, crate::LlmError>(response.text)
        })))
    }
}

/// Typed wrapper around [`LlmProvider::complete_structured_raw`].
///
/// Derives the JSON schema from `T` via `schemars`, calls the provider,
/// then deserialises the response into `T`.
///
/// # Errors
/// Propagates any HTTP, schema, or deserialisation error.
pub async fn complete_structured<T>(
    provider: &(dyn LlmProvider + 'static),
    request: ChatRequest,
) -> LlmResult<T>
where
    T: DeserializeOwned + JsonSchema + Send + 'static,
{
    let schema = serde_json::to_value(schemars::schema_for!(T))?;
    let value = provider.complete_structured_raw(request, schema).await?;
    serde_json::from_value::<T>(value).map_err(crate::LlmError::from)
}

/// [`complete_structured`] with the tokens of the call, when the provider tells.
///
/// # Errors
/// Propagates any HTTP, schema, or deserialisation error.
pub async fn complete_structured_counted<T>(
    provider: &(dyn LlmProvider + 'static),
    request: ChatRequest,
) -> LlmResult<(T, Option<crate::Usage>)>
where
    T: DeserializeOwned + JsonSchema + Send + 'static,
{
    let schema = serde_json::to_value(schemars::schema_for!(T))?;
    let response = provider
        .complete_structured_with_usage(request, schema, None)
        .await?;
    let value = serde_json::from_value::<T>(response.value)?;
    Ok((value, response.usage))
}

/// The provider an interactive request must call: its interactive lane, or
/// the provider itself when the server has a single lane.
#[must_use]
pub fn interactive_lane(provider: &Arc<dyn LlmProvider>) -> Arc<dyn LlmProvider> {
    provider.interactive().unwrap_or_else(|| provider.clone())
}

/// Typed structured completion associated with an existing logical operation.
///
/// # Errors
/// Propagates any HTTP, schema, or deserialisation error.
pub async fn complete_structured_with_operation_id<T>(
    provider: &(dyn LlmProvider + 'static),
    request: ChatRequest,
    operation_id: LlmOperationId,
) -> LlmResult<T>
where
    T: DeserializeOwned + JsonSchema + Send + 'static,
{
    let schema = serde_json::to_value(schemars::schema_for!(T))?;
    let value = provider
        .complete_structured_raw_with_operation_id(request, schema, operation_id)
        .await?;
    serde_json::from_value::<T>(value).map_err(crate::LlmError::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A provider that only implements `complete`: the trait's streaming
    /// default must still deliver its text, as one delta.
    struct CompleteOnly;

    #[async_trait]
    impl LlmProvider for CompleteOnly {
        fn name(&self) -> &'static str {
            "complete-only"
        }

        fn model(&self) -> &str {
            "co-1"
        }

        async fn complete(&self, _request: ChatRequest) -> LlmResult<ChatResponse> {
            Ok(ChatResponse {
                text: "one delta".into(),
                usage: None,
                model: "co-1".into(),
            })
        }

        async fn complete_structured_raw(
            &self,
            _request: ChatRequest,
            _schema: serde_json::Value,
        ) -> LlmResult<serde_json::Value> {
            Err(crate::LlmError::Serde("unused".into()))
        }
    }

    #[tokio::test]
    async fn the_stream_default_yields_complete_text_as_one_delta() {
        use futures_util::StreamExt;
        let provider = CompleteOnly;
        let mut stream = provider
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        let first = stream.next().await.expect("one delta").expect("ok");
        assert_eq!(first, "one delta");
        assert!(stream.next().await.is_none());
    }
}
