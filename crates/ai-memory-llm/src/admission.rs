//! One admission point for every chat request made by a server process.

use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use tokenizers::Tokenizer;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::time::Instant;
use tracing::{info, warn};

use crate::error::{LlmError, LlmResult};
use crate::images::{IMAGE_INPUT_TOKENS, ensure_images_accepted};
use crate::provider::{DeltaStream, LlmProvider};
use crate::types::{ChatRequest, ChatResponse, LlmOperationId, StructuredResponse};

const MAX_WAITERS: usize = 32;
/// Calls the background lane sends at once.
const BACKGROUND_IN_FLIGHT: usize = 1;
/// Largest accepted `llm_interactive_max_in_flight`.
const MAX_INTERACTIVE_IN_FLIGHT: usize = 8;
const AMBIGUOUS_COOLDOWN: Duration = Duration::from_secs(60);
const MAX_RETRY_AFTER_SECS: u64 = 300;
// The configured tokenizer counts each content field and schema separately.
// Reserve room for ChatML roles, separators, and provider-added framing.
const CHAT_OVERHEAD_TOKENS: usize = 1_024;
const MESSAGE_OVERHEAD_TOKENS: usize = 16;

/// Count one chat request's input tokens with the exact formula the
/// admission guard applies before every POST: a chat-framing reserve plus a
/// per-message reserve, then the tokenizer's own count of the system prompt,
/// every message body, and the serialized structured-output schema. Each
/// attached image adds the fixed [`IMAGE_INPUT_TOKENS`].
///
/// Extracted from [`AdmittedLlmProvider::count_input_tokens`] so off-guard
/// consumers (the map-reduce consolidation planner) count requests with the
/// same tokenizer and the same reserves the guard enforces — the planner
/// must never under-count, or it would size a request the guard rejects.
fn count_chat_tokens(
    tokenizer: &Tokenizer,
    request: &ChatRequest,
    schema: Option<&serde_json::Value>,
) -> LlmResult<usize> {
    let mut total = CHAT_OVERHEAD_TOKENS
        .saturating_add(MESSAGE_OVERHEAD_TOKENS.saturating_mul(request.messages.len() + 1))
        .saturating_add(IMAGE_INPUT_TOKENS.saturating_mul(request.image_count()));
    if let Some(system) = &request.system {
        total = total.saturating_add(
            tokenizer
                .encode(system.as_str(), false)
                .map_err(|_| LlmError::NotConfigured("LLM input tokenization failed".into()))?
                .len(),
        );
    }
    for message in &request.messages {
        total = total.saturating_add(
            tokenizer
                .encode(message.content.as_str(), false)
                .map_err(|_| LlmError::NotConfigured("LLM input tokenization failed".into()))?
                .len(),
        );
    }
    if let Some(schema) = schema {
        total = total.saturating_add(
            tokenizer
                .encode(schema.to_string(), false)
                .map_err(|_| LlmError::NotConfigured("LLM schema tokenization failed".into()))?
                .len(),
        );
    }
    Ok(total)
}

/// Tokenizer-backed request counter built from a model's
/// `tokenizer.json` file.
///
/// This is the same tokenizer and the same counting formula the
/// [`AdmittedLlmProvider`] guard uses before every POST. The map-reduce
/// consolidation planner builds requests with it so that every map,
/// reduction, and final call it schedules is already within the configured
/// `llm_max_input_tokens` ceiling before it reaches the guard — sizing and
/// enforcement cannot drift apart.
pub struct ChatTokenCounter {
    tokenizer: Tokenizer,
}

impl ChatTokenCounter {
    /// Load the model tokenizer from a Hugging Face `tokenizer.json` path.
    ///
    /// # Errors
    /// Returns a configuration error if the file is missing or unreadable.
    pub fn load(path: &Path) -> LlmResult<Self> {
        let tokenizer = Tokenizer::from_file(path)
            .map_err(|_| LlmError::NotConfigured("cannot load llm_tokenizer_path".into()))?;
        Ok(Self { tokenizer })
    }

    /// Count one request with the admission formula (see
    /// [`count_chat_tokens`]).
    ///
    /// # Errors
    /// Returns a configuration error if tokenization fails.
    pub fn count_request(
        &self,
        request: &ChatRequest,
        schema: Option<&serde_json::Value>,
    ) -> LlmResult<usize> {
        count_chat_tokens(&self.tokenizer, request, schema)
    }
}

/// Check a configured `llm_interactive_max_in_flight`.
///
/// # Errors
/// Returns a configuration error above the accepted maximum of 8.
pub fn validate_interactive_max_in_flight(permits: usize) -> LlmResult<()> {
    if permits > MAX_INTERACTIVE_IN_FLIGHT {
        return Err(LlmError::NotConfigured(format!(
            "llm_interactive_max_in_flight must be between 0 and {MAX_INTERACTIVE_IN_FLIGHT} \
             (got {permits}); AI_MEMORY_LLM_INTERACTIVE_MAX_IN_FLIGHT counts concurrent requests"
        )));
    }
    Ok(())
}

/// Process-local admission and tokenized input limit for one LLM chain.
///
/// Construct once around the *entire* primary/fallback chain, then clone the
/// resulting `Arc<dyn LlmProvider>` into every job. This keeps fallback
/// attempts under the same permit as the original call. A chain configured
/// for one workload joins through [`AdmittedLlmProvider::sharing`], so the
/// process still has one background request in flight however its jobs are
/// routed.
///
/// [`AdmittedLlmProvider::with_interactive_lane`] adds a second lane for work
/// a person waits on, reached through [`LlmProvider::interactive`]. Each lane
/// has its own permits and its own queue; every other rule is the same.
pub struct AdmittedLlmProvider {
    inner: Arc<dyn LlmProvider>,
    in_flight: Arc<Semaphore>,
    /// Size of `in_flight` on the background lane; `None` on the interactive
    /// one. See [`LlmProvider::shared_in_flight_limit`].
    shared_limit: Option<usize>,
    waiting: Arc<AtomicUsize>,
    max_waiters: usize,
    tokenizer: Option<Arc<Tokenizer>>,
    max_input_tokens: Option<usize>,
    ambiguous_cooldown: Duration,
    jitter_max_secs: u8,
    /// The lane for interactive work; `None` keeps one permit for everything.
    interactive: Option<InteractiveLane>,
}

/// Permits and waiting queue of the interactive lane, shared by every chain
/// of the process like the background ones.
#[derive(Clone)]
struct InteractiveLane {
    in_flight: Arc<Semaphore>,
    waiting: Arc<AtomicUsize>,
}

tokio::task_local! {
    static ADMISSION_WAIT_US: Arc<AtomicU64>;
}

/// Adds up the time one task spends queued for admission, whichever lane and
/// chain its calls go through.
#[derive(Clone, Default)]
pub struct AdmissionWaitMeter(Arc<AtomicU64>);

impl AdmissionWaitMeter {
    /// Run `future` with its admission waits counted here. A task spawned
    /// inside it is not counted.
    pub async fn measure<F: Future>(&self, future: F) -> F::Output {
        ADMISSION_WAIT_US.scope(self.0.clone(), future).await
    }

    /// Time queued so far, a wait cut short by cancellation included.
    #[must_use]
    pub fn total(&self) -> Duration {
        Duration::from_micros(self.0.load(Ordering::Acquire))
    }
}

/// Reports one queue wait to the task's meter when it ends, granted or
/// cancelled.
pub(crate) struct WaitClock(Instant);

impl WaitClock {
    pub(crate) fn start() -> Self {
        Self(Instant::now())
    }
}

impl Drop for WaitClock {
    fn drop(&mut self) {
        let waited = u64::try_from(self.0.elapsed().as_micros()).unwrap_or(u64::MAX);
        // No meter is the common case: background jobs do not measure.
        let _ = ADMISSION_WAIT_US.try_with(|total| total.fetch_add(waited, Ordering::AcqRel));
    }
}

struct Waiting<'a>(&'a AtomicUsize);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl AdmittedLlmProvider {
    /// Build a server-wide LLM admission boundary. A token cap requires the
    /// exact model tokenizer JSON; startup fails closed when it is missing.
    ///
    /// # Errors
    /// Returns a configuration error if the requested tokenizer cannot load.
    pub fn new(
        inner: Arc<dyn LlmProvider>,
        max_input_tokens: Option<usize>,
        tokenizer_path: Option<&Path>,
    ) -> LlmResult<Self> {
        let tokenizer = match (max_input_tokens, tokenizer_path) {
            (Some(0), _) => {
                return Err(LlmError::NotConfigured(
                    "llm_max_input_tokens must be greater than zero".into(),
                ));
            }
            (Some(_), Some(path)) => {
                Some(Arc::new(Tokenizer::from_file(path).map_err(|_| {
                    LlmError::NotConfigured("cannot load llm_tokenizer_path".into())
                })?))
            }
            (Some(_), None) => {
                return Err(LlmError::NotConfigured(
                    "llm_tokenizer_path is required with llm_max_input_tokens".into(),
                ));
            }
            (None, _) => None,
        };
        Ok(Self {
            inner,
            in_flight: Arc::new(Semaphore::new(BACKGROUND_IN_FLIGHT)),
            shared_limit: Some(BACKGROUND_IN_FLIGHT),
            waiting: Arc::new(AtomicUsize::new(0)),
            max_waiters: MAX_WAITERS,
            tokenizer,
            max_input_tokens,
            ambiguous_cooldown: AMBIGUOUS_COOLDOWN,
            jitter_max_secs: 16,
            interactive: None,
        })
    }

    /// Give interactive work `permits` of its own and a separate waiting
    /// queue. Zero keeps the single permit for everything. Call it before
    /// [`Self::sharing`], so every chain of the process sees one lane.
    #[must_use]
    pub fn with_interactive_lane(mut self, permits: usize) -> Self {
        self.interactive = (permits > 0).then(|| InteractiveLane {
            in_flight: Arc::new(Semaphore::new(permits)),
            waiting: Arc::new(AtomicUsize::new(0)),
        });
        self
    }

    /// Admit `inner` through this guard's in-flight permit, waiting queue
    /// and input cap. A separate guard per workload chain would let two
    /// chains reach the provider at once, which the process-local
    /// serialization exists to prevent.
    #[must_use]
    pub fn sharing(&self, inner: Arc<dyn LlmProvider>) -> Self {
        Self {
            inner,
            in_flight: self.in_flight.clone(),
            shared_limit: self.shared_limit,
            waiting: self.waiting.clone(),
            max_waiters: self.max_waiters,
            tokenizer: self.tokenizer.clone(),
            max_input_tokens: self.max_input_tokens,
            ambiguous_cooldown: self.ambiguous_cooldown,
            jitter_max_secs: self.jitter_max_secs,
            interactive: self.interactive.clone(),
        }
    }

    fn count_input_tokens(
        &self,
        request: &ChatRequest,
        schema: Option<&serde_json::Value>,
    ) -> LlmResult<usize> {
        let Some(tokenizer) = &self.tokenizer else {
            return Ok(0);
        };
        count_chat_tokens(tokenizer, request, schema)
    }

    fn enforce_input_limit(
        &self,
        request: &ChatRequest,
        schema: Option<&serde_json::Value>,
    ) -> LlmResult<()> {
        if let Some(max) = self.max_input_tokens {
            let tokens = self.count_input_tokens(request, schema)?;
            if tokens > max {
                return Err(LlmError::InputLimit { tokens, max });
            }
            tracing::debug!(tokens, max, "LLM input token check passed");
        }
        Ok(())
    }

    async fn acquire(&self) -> LlmResult<OwnedSemaphorePermit> {
        // Owned permit: a streaming caller must be able to keep it alive
        // with the stream it hands back (see `PermitHeldStream`).
        if let Ok(permit) = self.in_flight.clone().try_acquire_owned() {
            return Ok(permit);
        }
        self.waiting
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                (count < self.max_waiters).then_some(count + 1)
            })
            .map_err(|count| {
                warn!(queued = count, "LLM admission queue full");
                LlmError::AdmissionFull
            })?;
        let waiting = Waiting(&self.waiting);
        let started = Instant::now();
        let clock = WaitClock(started);
        let permit = self
            .in_flight
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| LlmError::AdmissionFull)?;
        drop(waiting);
        drop(clock);
        info!(
            wait_ms = started.elapsed().as_millis(),
            "LLM admission wait completed"
        );
        Ok(permit)
    }

    async fn execute<T, F, Fut>(
        &self,
        request: &ChatRequest,
        schema: Option<&serde_json::Value>,
        action: F,
    ) -> LlmResult<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = LlmResult<T>>,
    {
        match self.admit(request, schema, action).await {
            // The permit lives until this scope ends — exactly where the
            // old `drop(permit)` released it.
            Ok((result, _permit)) => Ok(result),
            Err(error) => Err(error),
        }
    }

    /// Admission around `action` with the quota/ambiguous/retry-after rules,
    /// returning the permit to the caller so a streaming caller can hold it
    /// for the life of the stream.
    async fn admit<T, F, Fut>(
        &self,
        request: &ChatRequest,
        schema: Option<&serde_json::Value>,
        mut action: F,
    ) -> LlmResult<(T, OwnedSemaphorePermit)>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = LlmResult<T>>,
    {
        // A call refused here reaches no candidate: it must not inherit the
        // note of the call before it.
        crate::outage::note(false);
        ensure_images_accepted(self, request)?;
        self.enforce_input_limit(request, schema)?;
        // Keep this permit across an ambiguous delivery's quarantine and
        // sole replay. The provider may still be decoding the first request;
        // admitting another job during that window would defeat the process-
        // local serialization guarantee.
        let permit = self.acquire().await?;
        let result = match action().await {
            Err(error) if error.is_quota_exhausted() => Err(error),
            Err(error) if error.is_ambiguous_delivery() => {
                let jitter = u64::from(uuid::Uuid::new_v4().as_bytes()[0] % self.jitter_max_secs);
                let delay = self.ambiguous_cooldown + Duration::from_secs(jitter);
                warn!(delay_secs = delay.as_secs(), class = error.class(), status = ?error.http_status(), "LLM delivery uncertain; delaying one replay");
                // The first failure may have reached the model. Even a safe
                // capacity response on the replay must not escape to an
                // outer retry loop, which would turn this into a third call.
                let earlier_outage = crate::outage::noted();
                tokio::time::sleep(delay).await;
                match action().await {
                    Ok(value) => Ok(value),
                    Err(last) => {
                        // The error below cannot say that a chain ended with
                        // no candidate left, so a 503 of the first try stays
                        // noted when the replay met none.
                        if earlier_outage && last.is_exhausted_chain() {
                            crate::outage::note(true);
                        }
                        Err(LlmError::AmbiguousRetryExhausted {
                            class: last.class(),
                            status: last.http_status(),
                        })
                    }
                }
            }
            Err(error) if error.retry_after_secs().is_some() => {
                let delay = error.retry_after_secs().unwrap_or_default();
                if delay > MAX_RETRY_AFTER_SECS {
                    return Err(error);
                }
                info!(delay_secs = delay, "LLM 429 requested delayed retry");
                // A rate-limited request is safe to replay after the server's
                // requested delay. If that one replay is ambiguous, make it
                // terminal so callers cannot immediately duplicate it again.
                tokio::time::sleep(Duration::from_secs(delay)).await;
                match action().await {
                    Ok(value) => Ok(value),
                    Err(last) if last.is_ambiguous_delivery() => {
                        Err(LlmError::AmbiguousRetryExhausted {
                            class: last.class(),
                            status: last.http_status(),
                        })
                    }
                    Err(last) => Err(last),
                }
            }
            other => other,
        };
        match result {
            // The permit rides out with the value; on an error it drops here,
            // exactly where the old `drop(permit)` released it.
            Ok(value) => Ok((value, permit)),
            Err(error) => Err(error),
        }
    }
}

/// A permit (admission's or the slot scheduler's) rides with the stream: released when the stream
/// delivers its terminal item — or when the caller drops it. An alive,
/// unfinished stream is really in flight; a finished or dropped one never
/// holds its permit. After the terminal item the stream is fused: it
/// keeps answering `None` without touching the inner stream.
pub(crate) struct PermitHeldStream<P> {
    inner: DeltaStream,
    permit: Option<P>,
    finished: bool,
}

impl<P> PermitHeldStream<P> {
    pub(crate) fn new(inner: DeltaStream, permit: P) -> Self {
        Self {
            inner,
            permit: Some(permit),
            finished: false,
        }
    }
}

impl<P: Unpin> futures_util::Stream for PermitHeldStream<P> {
    type Item = LlmResult<String>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.finished {
            return std::task::Poll::Ready(None);
        }
        match self.inner.as_mut().poll_next(cx) {
            std::task::Poll::Ready(Some(item)) => std::task::Poll::Ready(Some(item)),
            std::task::Poll::Ready(None) => {
                // Terminal item delivered: admission is released here, not
                // only at drop. An `Err` item passes through — the parser
                // ends the stream after a terminal one, so its `None`
                // releases the permit too.
                self.finished = true;
                drop(self.permit.take());
                std::task::Poll::Ready(None)
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

#[async_trait]
impl LlmProvider for AdmittedLlmProvider {
    fn name(&self) -> &'static str {
        self.inner.name()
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
        self.execute(&request, None, || {
            self.inner
                .complete_with_operation_id(request.clone(), operation_id.clone())
        })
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

    async fn complete_stream(&self, request: ChatRequest) -> LlmResult<DeltaStream> {
        // The same admission as `complete` — input limit, queue permit,
        // ambiguous-delivery replay — and the permit lives WITH the stream:
        // it is released when the stream finishes or is dropped, so one
        // stream is really in flight at a time. Mid-stream errors belong to
        // the stream itself and are not replayed.
        let (result, permit) = self
            .admit(&request, None, || {
                self.inner.complete_stream(request.clone())
            })
            .await?;
        Ok(Box::pin(PermitHeldStream::new(result, permit)))
    }

    async fn complete_structured_raw_with_operation_id(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
        operation_id: LlmOperationId,
    ) -> LlmResult<serde_json::Value> {
        self.execute(&request, Some(&schema), || {
            self.inner.complete_structured_raw_with_operation_id(
                request.clone(),
                schema.clone(),
                operation_id.clone(),
            )
        })
        .await
    }

    async fn complete_structured_with_usage(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
        operation_id: Option<LlmOperationId>,
    ) -> LlmResult<StructuredResponse> {
        // One id for the call and its replay, minted here when the caller
        // brought none.
        let operation_id = operation_id.unwrap_or_default();
        self.execute(&request, Some(&schema), || {
            self.inner.complete_structured_with_usage(
                request.clone(),
                schema.clone(),
                Some(operation_id.clone()),
            )
        })
        .await
    }

    fn candidate_health(&self) -> Vec<crate::health::CandidateHealth> {
        self.inner.candidate_health()
    }

    fn interactive(&self) -> Option<Arc<dyn LlmProvider>> {
        let lane = self.interactive.clone()?;
        // The same chain and the same rules, admitted by the other lane's
        // permits.
        let mut admitted = self.sharing(self.inner.clone());
        admitted.in_flight = lane.in_flight;
        admitted.shared_limit = None;
        admitted.waiting = lane.waiting;
        Some(Arc::new(admitted))
    }

    fn shared_in_flight_limit(&self) -> Option<usize> {
        self.shared_limit
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::{BTreeSet, HashMap, VecDeque};
    use std::sync::Mutex;

    use futures_util::StreamExt;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokio::sync::{Notify, mpsc};
    use wiremock::matchers::path;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::types::{ChatMessage, Usage};
    use ai_memory_test_support::prop::{Gen, check};

    struct ScriptedProvider {
        calls: AtomicUsize,
        replies: Mutex<VecDeque<LlmResult<ChatResponse>>>,
    }

    impl ScriptedProvider {
        fn new(replies: Vec<LlmResult<ChatResponse>>) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                replies: Mutex::new(replies.into()),
            }
        }
    }

    #[async_trait]
    impl LlmProvider for ScriptedProvider {
        fn name(&self) -> &'static str {
            "scripted"
        }

        fn model(&self) -> &str {
            "test"
        }

        async fn complete(&self, _request: ChatRequest) -> LlmResult<ChatResponse> {
            self.calls.fetch_add(1, Ordering::AcqRel);
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .expect("one scripted reply per call")
        }

        async fn complete_structured_raw(
            &self,
            request: ChatRequest,
            _schema: serde_json::Value,
        ) -> LlmResult<serde_json::Value> {
            self.complete(request).await?;
            Ok(serde_json::json!({"ok": true}))
        }
    }

    fn response() -> LlmResult<ChatResponse> {
        Ok(ChatResponse {
            text: "ok".into(),
            usage: Some(Usage {
                input_tokens: 1,
                output_tokens: 1,
            }),
            model: "test".into(),
        })
    }

    struct BlockingProvider {
        active: AtomicUsize,
        max_active: AtomicUsize,
        started: Notify,
        release: Semaphore,
    }

    #[async_trait]
    impl LlmProvider for BlockingProvider {
        fn name(&self) -> &'static str {
            "blocking"
        }

        fn model(&self) -> &str {
            "test"
        }

        async fn complete(&self, _request: ChatRequest) -> LlmResult<ChatResponse> {
            let active = self.active.fetch_add(1, Ordering::AcqRel) + 1;
            self.max_active.fetch_max(active, Ordering::AcqRel);
            self.started.notify_one();
            let permit = self.release.acquire().await.expect("test semaphore open");
            permit.forget();
            self.active.fetch_sub(1, Ordering::AcqRel);
            response()
        }

        async fn complete_structured_raw(
            &self,
            request: ChatRequest,
            _schema: serde_json::Value,
        ) -> LlmResult<serde_json::Value> {
            self.complete(request).await?;
            Ok(serde_json::json!({"ok": true}))
        }
    }

    // Mutation captured: removing the permit around provider awaits lets two
    // different LLM job types enter the provider concurrently.
    #[tokio::test]
    async fn plain_and_structured_calls_share_one_permit() {
        let inner = Arc::new(BlockingProvider {
            active: AtomicUsize::new(0),
            max_active: AtomicUsize::new(0),
            started: Notify::new(),
            release: Semaphore::new(0),
        });
        let guard = Arc::new(AdmittedLlmProvider::new(inner.clone(), None, None).unwrap());
        let first = {
            let guard = guard.clone();
            tokio::spawn(async move { guard.complete(ChatRequest::user_prompt("first")).await })
        };
        inner.started.notified().await;
        let second = {
            let guard = guard.clone();
            tokio::spawn(async move {
                guard
                    .complete_structured_raw(
                        ChatRequest::user_prompt("second"),
                        serde_json::json!({"type":"object"}),
                    )
                    .await
            })
        };
        tokio::task::yield_now().await;
        assert_eq!(inner.active.load(Ordering::Acquire), 1);
        inner.release.add_permits(2);
        first.await.unwrap().unwrap();
        second.await.unwrap().unwrap();
        assert_eq!(inner.max_active.load(Ordering::Acquire), 1);
    }

    // Mutation captured: a workload chain built with its own guard instead
    // of `sharing` lets a second job type reach the provider while the
    // first is still in flight.
    #[tokio::test]
    async fn a_sharing_chain_waits_for_the_permit_the_first_holds() {
        let inner = Arc::new(BlockingProvider {
            active: AtomicUsize::new(0),
            max_active: AtomicUsize::new(0),
            started: Notify::new(),
            release: Semaphore::new(0),
        });
        let default = Arc::new(AdmittedLlmProvider::new(inner.clone(), None, None).unwrap());
        let workload = Arc::new(default.sharing(inner.clone()));
        let first = {
            let default = default.clone();
            tokio::spawn(async move { default.complete(ChatRequest::user_prompt("first")).await })
        };
        inner.started.notified().await;
        let second = {
            let workload = workload.clone();
            tokio::spawn(async move { workload.complete(ChatRequest::user_prompt("second")).await })
        };
        while workload.waiting.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }
        assert_eq!(inner.active.load(Ordering::Acquire), 1);
        inner.release.add_permits(2);
        first.await.unwrap().unwrap();
        second.await.unwrap().unwrap();
        assert_eq!(inner.max_active.load(Ordering::Acquire), 1);
    }

    fn blocking_inner() -> Arc<BlockingProvider> {
        Arc::new(BlockingProvider {
            active: AtomicUsize::new(0),
            max_active: AtomicUsize::new(0),
            started: Notify::new(),
            release: Semaphore::new(0),
        })
    }

    fn spawn_call(
        provider: Arc<dyn LlmProvider>,
        prompt: &'static str,
    ) -> tokio::task::JoinHandle<LlmResult<ChatResponse>> {
        tokio::spawn(async move { provider.complete(ChatRequest::user_prompt(prompt)).await })
    }

    /// Long enough for a call that is wrongly admitted to reach the provider.
    const NEVER_ADMITTED: Duration = Duration::from_millis(50);

    // Mutation captured: handing interactive work the background permit
    // leaves it queued behind the blocked call; handing background work the
    // interactive permits lets the second background call overlap the first.
    #[tokio::test]
    async fn an_interactive_call_starts_while_background_calls_still_take_turns() {
        let background_inner = blocking_inner();
        let interactive_inner = blocking_inner();
        let guard = Arc::new(
            AdmittedLlmProvider::new(background_inner.clone(), None, None)
                .unwrap()
                .with_interactive_lane(1),
        );
        // A workload chain with its own provider still joins both lanes.
        let answers = guard
            .sharing(interactive_inner.clone())
            .interactive()
            .expect("the lane is configured");

        let first = spawn_call(guard.clone(), "summary one");
        background_inner.started.notified().await;
        let second = spawn_call(guard.clone(), "summary two");
        while guard.waiting.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }

        let turn = spawn_call(answers.clone(), "turn");
        tokio::time::timeout(Duration::from_secs(5), interactive_inner.started.notified())
            .await
            .expect("the interactive call starts while a background call is blocked");
        // One interactive permit: the next interactive call waits its turn.
        let next_turn = spawn_call(answers, "next turn");
        tokio::time::sleep(NEVER_ADMITTED).await;
        assert_eq!(interactive_inner.active.load(Ordering::Acquire), 1);
        assert_eq!(background_inner.active.load(Ordering::Acquire), 1);

        interactive_inner.release.add_permits(2);
        turn.await.unwrap().unwrap();
        next_turn.await.unwrap().unwrap();
        // The freed interactive permits never admit the queued background call.
        tokio::time::sleep(NEVER_ADMITTED).await;
        assert_eq!(background_inner.active.load(Ordering::Acquire), 1);
        background_inner.release.add_permits(2);
        first.await.unwrap().unwrap();
        second.await.unwrap().unwrap();
        assert_eq!(background_inner.max_active.load(Ordering::Acquire), 1);
        assert_eq!(interactive_inner.max_active.load(Ordering::Acquire), 1);
    }

    #[test]
    fn without_the_setting_there_is_no_interactive_lane() {
        let inner = Arc::new(ScriptedProvider::new(vec![]));
        let guard = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        assert!(guard.interactive().is_none());
        assert!(guard.with_interactive_lane(0).interactive().is_none());
    }

    // Mutation captured: one waiting counter for both lanes lets a full
    // background queue refuse the person's call.
    #[tokio::test]
    async fn a_full_background_queue_does_not_refuse_an_interactive_call() {
        let inner = blocking_inner();
        let mut admitted = AdmittedLlmProvider::new(inner.clone(), None, None)
            .unwrap()
            .with_interactive_lane(1);
        admitted.max_waiters = 1;
        let guard = Arc::new(admitted);
        let answers = guard.interactive().unwrap();
        let mut calls = vec![spawn_call(guard.clone(), "running")];
        inner.started.notified().await;
        calls.push(spawn_call(guard.clone(), "queued"));
        while guard.waiting.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }
        assert!(matches!(
            guard.complete(ChatRequest::user_prompt("refused")).await,
            Err(LlmError::AdmissionFull)
        ));
        calls.push(spawn_call(answers.clone(), "turn"));
        inner.started.notified().await;
        // The interactive lane has a queue, too, with the same bound.
        calls.push(spawn_call(answers, "queued turn"));
        inner.release.add_permits(4);
        for call in calls {
            call.await.unwrap().unwrap();
        }
    }

    // Mutation captured: a quarantine that holds both lanes delays the other
    // one for the whole cooldown.
    #[tokio::test]
    async fn a_quarantine_in_one_lane_does_not_delay_the_other() {
        for interactive_is_quarantined in [false, true] {
            let failing = Arc::new(ScriptedProvider::new(vec![
                Err(LlmError::Provider {
                    status: 502,
                    body: "client gave up".into(),
                    retry_after: None,
                }),
                response(),
            ]));
            let healthy = Arc::new(ScriptedProvider::new(vec![response()]));
            let mut admitted = AdmittedLlmProvider::new(failing.clone(), None, None)
                .unwrap()
                .with_interactive_lane(1);
            // Far longer than the test: only the other lane can finish.
            admitted.ambiguous_cooldown = Duration::from_secs(3_600);
            admitted.jitter_max_secs = 1;
            let other = admitted.sharing(healthy.clone());
            let (quarantined, free): (Arc<dyn LlmProvider>, Arc<dyn LlmProvider>) =
                if interactive_is_quarantined {
                    (admitted.interactive().unwrap(), Arc::new(other))
                } else {
                    let free = other.interactive().unwrap();
                    (Arc::new(admitted), free)
                };
            let stuck = spawn_call(quarantined, "ambiguous");
            while failing.calls.load(Ordering::Acquire) == 0 {
                tokio::task::yield_now().await;
            }
            tokio::time::timeout(
                Duration::from_secs(5),
                free.complete(ChatRequest::user_prompt("free")),
            )
            .await
            .expect("the other lane is not quarantined")
            .unwrap();
            assert!(!stuck.is_finished());
            assert_eq!(failing.calls.load(Ordering::Acquire), 1);
            stuck.abort();
        }
    }

    struct PanickingProvider;

    #[async_trait]
    impl LlmProvider for PanickingProvider {
        fn name(&self) -> &'static str {
            "panicking"
        }

        fn model(&self) -> &str {
            "test"
        }

        async fn complete(&self, _request: ChatRequest) -> LlmResult<ChatResponse> {
            panic!("provider bug")
        }

        async fn complete_structured_raw(
            &self,
            _request: ChatRequest,
            _schema: serde_json::Value,
        ) -> LlmResult<serde_json::Value> {
            panic!("provider bug")
        }
    }

    // Mutation captured: a permit that is forgotten instead of dropped with
    // its call closes the lane for good after one cancel or panic.
    #[tokio::test]
    async fn a_cancelled_queued_or_panicked_call_leaves_no_interactive_permit_behind() {
        let inner = blocking_inner();
        let guard = AdmittedLlmProvider::new(inner.clone(), None, None)
            .unwrap()
            .with_interactive_lane(1);
        let lane = guard.interactive.clone().unwrap();
        let answers = guard.interactive().unwrap();

        let running = spawn_call(answers.clone(), "running");
        inner.started.notified().await;
        let queued = spawn_call(answers.clone(), "queued");
        while lane.waiting.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }
        queued.abort();
        assert!(queued.await.unwrap_err().is_cancelled());
        assert_eq!(lane.waiting.load(Ordering::Acquire), 0);
        running.abort();
        assert!(running.await.unwrap_err().is_cancelled());
        assert_eq!(lane.in_flight.available_permits(), 1);

        let timed_out = tokio::time::timeout(
            Duration::from_millis(10),
            answers.complete(ChatRequest::user_prompt("slow")),
        )
        .await;
        assert!(timed_out.is_err());
        assert_eq!(lane.in_flight.available_permits(), 1);

        let panicking = guard
            .sharing(Arc::new(PanickingProvider))
            .interactive()
            .unwrap();
        assert!(spawn_call(panicking, "panic").await.unwrap_err().is_panic());
        assert_eq!(lane.in_flight.available_permits(), 1);
    }

    // Mutation captured: dropping the clock from `acquire` reports no wait,
    // and a clock that only reports a granted permit loses the cancelled one.
    #[tokio::test]
    async fn the_wait_meter_counts_queued_time_even_when_the_call_is_cancelled() {
        let inner = blocking_inner();
        let guard = Arc::new(AdmittedLlmProvider::new(inner.clone(), None, None).unwrap());
        let holder = spawn_call(guard.clone(), "holder");
        inner.started.notified().await;

        let cancelled = AdmissionWaitMeter::default();
        let outcome = tokio::time::timeout(
            Duration::from_millis(30),
            cancelled.measure(guard.complete(ChatRequest::user_prompt("queued"))),
        )
        .await;
        assert!(outcome.is_err());
        assert!(cancelled.total() >= Duration::from_millis(25));

        inner.release.add_permits(2);
        holder.await.unwrap().unwrap();
        let free = AdmissionWaitMeter::default();
        free.measure(guard.complete(ChatRequest::user_prompt("free")))
            .await
            .unwrap();
        assert_eq!(free.total(), Duration::ZERO);
    }

    // Mutation captured: accepting an unbounded waiter permits an arbitrary
    // number of jobs to pile up behind one slow GPU request.
    #[tokio::test]
    async fn queue_rejects_the_request_after_its_limit() {
        let inner = Arc::new(BlockingProvider {
            active: AtomicUsize::new(0),
            max_active: AtomicUsize::new(0),
            started: Notify::new(),
            release: Semaphore::new(0),
        });
        let mut admitted = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        admitted.max_waiters = 1;
        let guard = Arc::new(admitted);
        let first = {
            let guard = guard.clone();
            tokio::spawn(async move { guard.complete(ChatRequest::user_prompt("first")).await })
        };
        inner.started.notified().await;
        let second = {
            let guard = guard.clone();
            tokio::spawn(async move { guard.complete(ChatRequest::user_prompt("second")).await })
        };
        while guard.waiting.load(Ordering::Acquire) == 0 {
            tokio::task::yield_now().await;
        }
        let third = guard.complete(ChatRequest::user_prompt("third")).await;
        assert!(matches!(third, Err(LlmError::AdmissionFull)));
        inner.release.add_permits(2);
        first.await.unwrap().unwrap();
        second.await.unwrap().unwrap();
    }

    // Mutation captured: moving the cap after the provider call would spend
    // tokens on an oversized request before returning InputLimit.
    #[tokio::test]
    async fn tokenized_input_limit_rejects_before_provider_call() {
        let inner = Arc::new(ScriptedProvider::new(vec![response()]));
        let mut guard = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        let model = WordLevel::builder()
            .vocab(
                [("a".to_string(), 0), ("[UNK]".to_string(), 1)]
                    .into_iter()
                    .collect(),
            )
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace));
        guard.tokenizer = Some(Arc::new(tokenizer));
        guard.max_input_tokens = Some(1_090);
        let request = ChatRequest {
            system: None,
            messages: vec![ChatMessage::user(vec!["a"; 40].join(" "))],
            max_tokens: 1,
            temperature: None,
        };
        assert!(matches!(
            guard.complete(request).await,
            Err(LlmError::InputLimit { .. })
        ));
        assert_eq!(inner.calls.load(Ordering::Acquire), 0);
    }

    /// The input limit counts 3136 tokens an image, whatever its size.
    #[tokio::test]
    async fn the_input_limit_counts_a_fixed_cost_per_image() {
        use crate::images::{ChatImage, ImageMediaType};

        let model = WordLevel::builder()
            .vocab([("[UNK]".to_string(), 0)].into_iter().collect())
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace));
        let counter = ChatTokenCounter { tokenizer };
        let count = |sizes: &[usize]| {
            let images = sizes
                .iter()
                .map(|size| ChatImage::new(ImageMediaType::Png, vec![7u8; *size]))
                .collect();
            let mut request = ChatRequest::user_prompt("hi");
            request.messages[0].images = images;
            counter.count_request(&request, None).unwrap()
        };
        let text = count(&[]);
        assert_eq!(count(&[1]), text + 3_136);
        assert_eq!(count(&[1_000_000]), text + 3_136);
        assert_eq!(count(&[1, 9]), text + 2 * 3_136);
    }

    // Mutation captured: silently accepting a missing tokenizer would leave
    // the configured token ceiling unenforced after server startup.
    #[test]
    fn capped_provider_fails_startup_without_a_readable_tokenizer() {
        let inner = Arc::new(ScriptedProvider::new(vec![]));
        let tmp = tempfile::tempdir().unwrap();
        assert!(matches!(
            AdmittedLlmProvider::new(inner.clone(), Some(16_000), None),
            Err(LlmError::NotConfigured(_))
        ));
        assert!(matches!(
            AdmittedLlmProvider::new(inner, Some(16_000), Some(&tmp.path().join("missing.json"))),
            Err(LlmError::NotConfigured(_))
        ));
    }

    // Mutation captured: retrying a 502 immediately fails the elapsed-time
    // assertion; retrying it twice fails the call count.
    #[tokio::test]
    async fn ambiguous_response_gets_one_delayed_replay() {
        let inner = Arc::new(ScriptedProvider::new(vec![
            Err(LlmError::Provider {
                status: 502,
                body: "client gave up".into(),
                retry_after: None,
            }),
            response(),
        ]));
        let mut guard = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        guard.ambiguous_cooldown = Duration::from_millis(20);
        guard.jitter_max_secs = 1;
        let started = Instant::now();
        guard.complete(ChatRequest::user_prompt("x")).await.unwrap();
        assert!(started.elapsed() >= Duration::from_millis(20));
        assert_eq!(inner.calls.load(Ordering::Acquire), 2);
    }

    // Mutation captured: dropping the permit before the cooldown lets a
    // queued request enter while the ambiguous delivery is quarantined.
    #[tokio::test]
    async fn ambiguous_cooldown_keeps_queued_calls_out() {
        let inner = Arc::new(ScriptedProvider::new(vec![
            Err(LlmError::Provider {
                status: 502,
                body: "client gave up".into(),
                retry_after: None,
            }),
            response(),
            response(),
        ]));
        let mut admitted = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        admitted.ambiguous_cooldown = Duration::from_millis(40);
        admitted.jitter_max_secs = 1;
        let guard = Arc::new(admitted);

        let first = {
            let guard = guard.clone();
            tokio::spawn(async move { guard.complete(ChatRequest::user_prompt("first")).await })
        };
        while inner.calls.load(Ordering::Acquire) < 1 {
            tokio::task::yield_now().await;
        }

        let second = {
            let guard = guard.clone();
            tokio::spawn(async move { guard.complete(ChatRequest::user_prompt("second")).await })
        };
        let queued = tokio::time::timeout(Duration::from_millis(10), async {
            while guard.waiting.load(Ordering::Acquire) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await;
        assert!(queued.is_ok(), "the second call should remain queued");
        assert_eq!(inner.calls.load(Ordering::Acquire), 1);

        first.await.unwrap().unwrap();
        second.await.unwrap().unwrap();
        assert_eq!(inner.calls.load(Ordering::Acquire), 3);
    }

    // Mutation captured: classifying reqwest timeouts as fast failures would
    // replay a request that the HTTP server had already accepted.
    #[tokio::test]
    async fn real_http_timeout_uses_the_ambiguous_delivery_path() {
        let server = MockServer::start().await;
        Mock::given(path("/slow"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(200)))
            .mount(&server)
            .await;
        let timeout = reqwest::Client::new()
            .get(format!("{}/slow", server.uri()))
            .timeout(Duration::from_millis(10))
            .send()
            .await
            .unwrap_err();
        assert!(timeout.is_timeout());
        let inner = Arc::new(ScriptedProvider::new(vec![
            Err(LlmError::Http(timeout)),
            response(),
        ]));
        let mut guard = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        guard.ambiguous_cooldown = Duration::from_millis(20);
        guard.jitter_max_secs = 1;
        let started = Instant::now();
        guard.complete(ChatRequest::user_prompt("x")).await.unwrap();
        assert!(started.elapsed() >= Duration::from_millis(20));
        assert_eq!(inner.calls.load(Ordering::Acquire), 2);
    }

    /// The guard replaces an ambiguous failure of the reserve by its own error
    /// after one replay. The note of the primary's 503 stays with it, and a
    /// call the guard refuses before the chain does not inherit it.
    #[tokio::test]
    async fn the_note_of_an_earlier_outage_survives_the_replay_and_no_more() {
        let out = MockServer::start().await;
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(
                ResponseTemplate::new(503)
                    .insert_header("Retry-After", "5")
                    .set_body_json(serde_json::json!({"error": {"type": "llm_unavailable"}})),
            )
            .mount(&out)
            .await;
        let slow = MockServer::start().await;
        Mock::given(wiremock::matchers::method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(30)))
            .mount(&slow)
            .await;
        let candidate = |url: String| {
            let provider = crate::OpenAiCompatProvider::new(url, None, "m").unwrap();
            crate::Candidate::new("c", "m", Arc::new(provider.with_timeout_secs(1)))
        };
        let chain = |urls: Vec<String>| {
            let chain = crate::FallbackLlmProvider::new(urls.into_iter().map(candidate).collect());
            let mut guard = AdmittedLlmProvider::new(Arc::new(chain), None, None).unwrap();
            guard.ambiguous_cooldown = Duration::from_millis(1);
            guard.jitter_max_secs = 1;
            guard
        };
        let mut reserved = chain(vec![out.uri(), slow.uri()]);
        let alone = chain(vec![slow.uri()]);
        let ask = || ChatRequest::user_prompt("x");
        let ((result, noted), (_, noted_alone)) = tokio::join!(
            crate::noting_earlier_outage(reserved.complete(ask())),
            crate::noting_earlier_outage(alone.complete(ask())),
        );
        let error = result.unwrap_err();
        assert!(
            matches!(
                error,
                LlmError::AmbiguousRetryExhausted { status: None, .. }
            ),
            "{error:?}"
        );
        assert!(noted && !noted_alone);
        assert_eq!(
            slow.received_requests().await.unwrap().len(),
            4,
            "the guard replays each call once and no more"
        );

        let full = {
            reserved.max_waiters = 0;
            reserved
        };
        let ((), noted) = crate::noting_earlier_outage(async {
            crate::outage::note(true);
            let _busy = full.in_flight.clone().try_acquire_owned().unwrap();
            let refused = full.complete(ask()).await;
            assert!(matches!(refused, Err(LlmError::AdmissionFull)));
        })
        .await;
        assert!(!noted, "a refused call reached no candidate");
    }

    /// Answers its first call with a 502 after a 503 of an earlier candidate,
    /// and the replay with `last`, before which nothing was out.
    struct OutThenLast(std::sync::Mutex<Vec<(bool, LlmError)>>);

    #[async_trait]
    impl LlmProvider for OutThenLast {
        fn name(&self) -> &'static str {
            "out-then-last"
        }
        fn model(&self) -> &str {
            "m"
        }
        async fn complete(&self, _request: ChatRequest) -> LlmResult<ChatResponse> {
            let (earlier_outage, error) = self.0.lock().unwrap().pop().unwrap();
            crate::outage::note(earlier_outage);
            Err(error)
        }
        async fn complete_structured_raw(
            &self,
            _request: ChatRequest,
            _schema: serde_json::Value,
        ) -> LlmResult<serde_json::Value> {
            unreachable!("the test asks for text")
        }
    }

    /// The guard's error does not say that the replay left no candidate, so a
    /// 503 of either try is noted. A replay that got an answer keeps its own.
    #[tokio::test]
    async fn a_503_of_either_try_is_noted_when_the_replay_exhausts_the_chain() {
        let provider = |status| LlmError::Provider {
            status,
            body: String::new(),
            retry_after: None,
        };
        let exhausted = || LlmError::FallbackTransportUnreachable {
            attempted: 2,
            summary: String::new(),
        };
        for (earlier_outage, last, expected) in [
            (true, exhausted(), true),
            (false, exhausted(), false),
            (true, provider(400), false),
        ] {
            let case = format!("{earlier_outage} {last:?}");
            let script = vec![(false, last), (earlier_outage, provider(502))];
            let inner = OutThenLast(std::sync::Mutex::new(script));
            let mut guard = AdmittedLlmProvider::new(Arc::new(inner), None, None).unwrap();
            guard.ambiguous_cooldown = Duration::from_millis(1);
            guard.jitter_max_secs = 1;
            let asked = guard.complete(ChatRequest::user_prompt("x"));
            let (result, noted) = crate::noting_earlier_outage(asked).await;
            let error = result.unwrap_err();
            assert!(
                matches!(error, LlmError::AmbiguousRetryExhausted { .. }),
                "{case}: {error:?}"
            );
            assert_eq!(noted, expected, "{case}");
        }
    }

    // Mutation captured: a second ambiguous failure must not escape as a
    // transient 5xx that the caller then retries a third time.
    #[tokio::test]
    async fn failed_delayed_replay_is_terminal_to_outer_retry_loops() {
        let inner = Arc::new(ScriptedProvider::new(vec![
            Err(LlmError::Provider {
                status: 499,
                body: "cancelled".into(),
                retry_after: None,
            }),
            Err(LlmError::Provider {
                status: 503,
                body: "busy".into(),
                retry_after: None,
            }),
        ]));
        let mut guard = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        guard.ambiguous_cooldown = Duration::from_millis(1);
        guard.jitter_max_secs = 1;
        let error = guard
            .complete(ChatRequest::user_prompt("x"))
            .await
            .unwrap_err();
        assert!(matches!(error, LlmError::AmbiguousRetryExhausted { .. }));
        assert!(!error.is_fast_retryable());
        assert_eq!(inner.calls.load(Ordering::Acquire), 2);
    }

    // Mutation captured: dropping Retry-After prevents the one provider
    // requested replay even when the delay is explicitly zero.
    #[tokio::test]
    async fn rate_limit_replays_only_with_retry_after() {
        let inner = Arc::new(ScriptedProvider::new(vec![
            Err(LlmError::RateLimited {
                body: "rate limited".into(),
                retry_after_secs: Some(0),
            }),
            response(),
        ]));
        let guard = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        guard.complete(ChatRequest::user_prompt("x")).await.unwrap();
        assert_eq!(inner.calls.load(Ordering::Acquire), 2);
    }

    #[tokio::test]
    async fn exhausted_quota_does_not_replay_a_429_with_retry_after() {
        let inner = Arc::new(ScriptedProvider::new(vec![
            Err(LlmError::RateLimited {
                body: r#"{"error":{"code":"insufficient_quota"}}"#.into(),
                retry_after_secs: Some(0),
            }),
            response(),
        ]));
        let guard = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        let error = guard
            .complete(ChatRequest::user_prompt("x"))
            .await
            .unwrap_err();
        assert_eq!(error.class(), "quota-exhausted");
        assert_eq!(inner.calls.load(Ordering::Acquire), 1);
    }

    // Mutation captured: returning the second 502 directly lets an outer
    // fast-retry loop issue a third request after the delayed replay.
    #[tokio::test]
    async fn rate_limit_replay_of_ambiguous_failure_is_terminal() {
        let inner = Arc::new(ScriptedProvider::new(vec![
            Err(LlmError::RateLimited {
                body: "rate limited".into(),
                retry_after_secs: Some(0),
            }),
            Err(LlmError::Provider {
                status: 502,
                body: "gateway failure".into(),
                retry_after: None,
            }),
        ]));
        let guard = AdmittedLlmProvider::new(inner.clone(), None, None).unwrap();
        let error = guard
            .complete(ChatRequest::user_prompt("x"))
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            LlmError::AmbiguousRetryExhausted {
                class: "provider",
                status: Some(502),
            }
        ));
        assert!(!error.is_fast_retryable());
        assert_eq!(inner.calls.load(Ordering::Acquire), 2);
    }

    // Wire proof for the gateway contract: the single delayed replay after an
    // ambiguous delivery is the SAME operation, so the real HTTP server sees
    // the same `x-request-id` on the first attempt and on the replay.
    #[tokio::test]
    async fn the_delayed_replay_reuses_the_request_id_on_the_wire() {
        let server = MockServer::start().await;
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_for_mock = Arc::clone(&attempts);
        Mock::given(wiremock::matchers::method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(move |_request: &wiremock::Request| {
                if attempts_for_mock.fetch_add(1, Ordering::SeqCst) == 0 {
                    ResponseTemplate::new(502).set_body_string("bad gateway")
                } else {
                    // The replay takes the strict path again, so the reply
                    // must be a chat completion whose content is the JSON.
                    ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "model": "model-x",
                        "choices": [{ "message": { "content": "{\"ok\":true}" } }],
                    }))
                }
            })
            .mount(&server)
            .await;

        let inner: Arc<dyn LlmProvider> = Arc::new(
            crate::openai_compat::OpenAiCompatProvider::new(server.uri(), None, "model-x")
                .expect("provider builds")
                .with_strict(true)
                .with_request_id_header(),
        );
        let mut admitted = AdmittedLlmProvider::new(inner, None, None).expect("admission builds");
        admitted.ambiguous_cooldown = Duration::from_millis(1);
        // `% 1` keeps the jitter at zero, so the test stays fast.
        admitted.jitter_max_secs = 1;

        let operation_id = LlmOperationId::new();
        let value = admitted
            .complete_structured_raw_with_operation_id(
                ChatRequest::user_prompt("emit JSON"),
                serde_json::json!({
                    "type": "object",
                    "properties": { "ok": { "type": "boolean" } },
                    "required": ["ok"],
                }),
                operation_id.clone(),
            )
            .await
            .expect("the delayed replay succeeds");

        assert_eq!(value, serde_json::json!({ "ok": true }));
        assert_eq!(
            attempts.load(Ordering::Acquire),
            2,
            "one ambiguous attempt plus the sole delayed replay"
        );
        let requests = server.received_requests().await.expect("requests");
        let expected = operation_id.to_string();
        for request in &requests {
            assert_eq!(
                request
                    .headers
                    .get(crate::openai::REQUEST_ID_HEADER)
                    .and_then(|value| value.to_str().ok()),
                Some(expected.as_str()),
                "every attempt of one operation carries the same id on the wire"
            );
        }
    }

    /// The shared counter and the admission guard must count the same
    /// request identically: the map-reduce planner sizes blocks with
    /// `ChatTokenCounter`, and the guard enforces the ceiling with the
    /// extracted formula. If the two diverge, a planner-sized request could
    /// sail past the planner's ceiling and be rejected (or worse, accepted
    /// under-counted) at the guard. Pinned by the exact reserve math and by
    /// a guard acceptance boundary at the counter's own count.
    #[tokio::test]
    async fn chat_token_counter_matches_the_guard_formula() {
        use tokenizers::models::wordlevel::WordLevel;
        use tokenizers::pre_tokenizers::whitespace::Whitespace;

        let model = WordLevel::builder()
            .vocab(
                [
                    ("a".to_string(), 0),
                    ("b".to_string(), 1),
                    ("[UNK]".to_string(), 2),
                ]
                .into_iter()
                .collect(),
            )
            .unk_token("[UNK]".to_string())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace));
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("tokenizer.json");
        std::fs::write(&path, tokenizer.to_string(true).unwrap()).unwrap();
        let counter = ChatTokenCounter::load(&path).unwrap();

        let request = ChatRequest {
            system: Some("sys a b".into()),
            messages: vec![ChatMessage::user(["a"; 10].join(" "))],
            max_tokens: 1,
            temperature: None,
        };
        let schema = serde_json::json!({"type":"object"});
        // Expected value straight from the admission formula: framing +
        // per-message reserves, then one encode per content field and the
        // schema string. Pinned against the tokenizer directly so the test
        // does not depend on word-level vocab quirks — only on the formula.
        let expected = CHAT_OVERHEAD_TOKENS
            + MESSAGE_OVERHEAD_TOKENS * (request.messages.len() + 1)
            + tokenizer.encode("sys a b", false).unwrap().len()
            + tokenizer
                .encode(request.messages[0].content.as_str(), false)
                .unwrap()
                .len()
            + tokenizer.encode(schema.to_string(), false).unwrap().len();
        let counted = counter.count_request(&request, Some(&schema)).unwrap();
        assert_eq!(
            counted, expected,
            "shared counter applies the admission reserve + per-field counts"
        );

        // The guard built around the same tokenizer accepts exactly at the
        // counter's count and rejects one below it: identical formula.
        let inner = Arc::new(ScriptedProvider::new(vec![response(), response()]));
        let at_ceiling =
            AdmittedLlmProvider::new(inner.clone(), Some(counted), Some(&path)).unwrap();
        at_ceiling
            .complete_structured_raw(request.clone(), schema.clone())
            .await
            .expect("at the counter's count the guard accepts");
        let under = AdmittedLlmProvider::new(inner, Some(counted - 1), Some(&path)).unwrap();
        assert!(
            matches!(
                under.complete_structured_raw(request, schema).await,
                Err(LlmError::InputLimit { .. })
            ),
            "one token below the counter's count the guard rejects"
        );
    }

    /// Inner provider whose `complete_stream` yields scripted deltas; its
    /// `complete` fails, so a wrapper that does not forward the stream gets
    /// an error instead of deltas.
    struct StreamProvider {
        calls: AtomicUsize,
        deltas: Mutex<Vec<Result<String, LlmError>>>,
    }

    #[async_trait]
    impl LlmProvider for StreamProvider {
        fn name(&self) -> &'static str {
            "stream-provider"
        }

        fn model(&self) -> &str {
            "sp-1"
        }

        async fn complete(&self, _request: ChatRequest) -> LlmResult<ChatResponse> {
            Err(LlmError::Serde("this fake only streams".into()))
        }

        async fn complete_structured_raw(
            &self,
            _request: ChatRequest,
            _schema: serde_json::Value,
        ) -> LlmResult<serde_json::Value> {
            Err(LlmError::Serde("this fake only streams".into()))
        }

        async fn complete_stream(&self, _request: ChatRequest) -> LlmResult<DeltaStream> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let deltas = std::mem::take(&mut *self.deltas.lock().unwrap());
            Ok(Box::pin(futures_util::stream::iter(deltas)))
        }
    }

    fn streaming_inner(deltas: Vec<Result<String, LlmError>>) -> Arc<StreamProvider> {
        Arc::new(StreamProvider {
            calls: AtomicUsize::new(0),
            deltas: Mutex::new(deltas),
        })
    }

    #[tokio::test]
    async fn complete_stream_is_admitted_and_forwarded_to_the_inner_provider() {
        use futures_util::StreamExt;
        let inner = streaming_inner(vec![Ok("a".into()), Ok("b".into())]);
        let admitted =
            AdmittedLlmProvider::new(inner.clone(), None, None).expect("admission builds");
        let mut stream = admitted
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes through admission");
        let mut texts = Vec::new();
        while let Some(item) = stream.next().await {
            texts.push(item.expect("ok"));
        }
        assert_eq!(texts, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(inner.calls.load(Ordering::SeqCst), 1);
    }

    // ---- review round: the permit lives with the stream (F3) ----

    /// The review's F3 probe, as a test: a second stream is NOT admitted
    /// while the first stream is alive (the permit rides with the stream).
    #[tokio::test]
    async fn probe_second_stream_waits_for_first_stream_to_drop() {
        let inner = streaming_inner(vec![Ok("a".into())]);
        let admitted = AdmittedLlmProvider::new(inner, None, None).expect("admission builds");
        let _first = admitted
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("first stream establishes");
        let second = tokio::time::timeout(
            Duration::from_millis(250),
            admitted.complete_stream(ChatRequest::user_prompt("hi")),
        )
        .await;
        assert!(
            second.is_err(),
            "second stream was admitted while the first stream was alive"
        );
    }

    /// The symmetric control: dropping the first stream releases admission,
    /// and the second stream is admitted.
    #[tokio::test]
    async fn probe_second_stream_after_drop_is_admitted() {
        let inner = streaming_inner(vec![Ok("a".into())]);
        let admitted = AdmittedLlmProvider::new(inner, None, None).expect("admission builds");
        let first = admitted
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("first stream establishes");
        drop(first);
        let second = tokio::time::timeout(
            Duration::from_millis(250),
            admitted.complete_stream(ChatRequest::user_prompt("hi")),
        )
        .await;
        assert!(
            second.is_ok(),
            "dropping the first stream did not release admission"
        );
    }

    /// The interactive lane keeps the same stream rule: the permit rides with
    /// the stream and a drop gives it back.
    #[tokio::test]
    async fn a_dropped_interactive_stream_releases_its_permit() {
        let inner = streaming_inner(vec![Ok("a".into())]);
        let guard = AdmittedLlmProvider::new(inner, None, None)
            .expect("admission builds")
            .with_interactive_lane(1);
        let lane = guard.interactive.clone().unwrap();
        let answers = guard.interactive().unwrap();
        let first = answers
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("stream establishes");
        assert_eq!(lane.in_flight.available_permits(), 0);
        assert_eq!(guard.in_flight.available_permits(), 1);
        drop(first);
        assert_eq!(lane.in_flight.available_permits(), 1);
    }

    /// The review's round-2 probe, as a test: a stream drained to its
    /// terminal item releases admission even while the caller keeps the
    /// handle; the next stream is admitted.
    #[tokio::test]
    async fn probe_exhausted_stream_releases_permit_while_retained() {
        use futures_util::StreamExt;
        let inner = streaming_inner(vec![Ok("a".into())]);
        let admitted = AdmittedLlmProvider::new(inner, None, None).expect("admission builds");
        let mut first = admitted
            .complete_stream(ChatRequest::user_prompt("hi"))
            .await
            .expect("first stream establishes");
        assert_eq!(first.next().await.unwrap().unwrap(), "a");
        assert!(first.next().await.is_none());
        let second = tokio::time::timeout(
            Duration::from_millis(100),
            admitted.complete_stream(ChatRequest::user_prompt("hi")),
        )
        .await;
        assert!(
            second.is_ok(),
            "an exhausted stream still holds the admission permit"
        );
    }

    /// The fusion guard as a committed regression test: the inner stream is
    /// NOT fused (after its `None` it would produce again); once the wrapper
    /// delivers its terminal `None` it must keep answering `None` WITHOUT
    /// polling the inner stream again — and the permit is released at that
    /// terminal item.
    #[tokio::test]
    async fn a_finished_stream_answers_none_without_polling_the_inner_again() {
        use futures_util::StreamExt;
        let polls = Arc::new(AtomicUsize::new(0));
        let state = Arc::new(Mutex::new(0u8));
        // Non-fused inner: "first", then None, then "late" if polled again.
        let inner = {
            let polls = Arc::clone(&polls);
            let state = Arc::clone(&state);
            Box::pin(futures_util::stream::poll_fn(move |_cx| {
                polls.fetch_add(1, Ordering::SeqCst);
                let mut state = state.lock().unwrap();
                match *state {
                    0 => {
                        *state = 1;
                        std::task::Poll::Ready(Some(Ok("first".to_string())))
                    }
                    1 => {
                        *state = 2;
                        std::task::Poll::Ready(None)
                    }
                    _ => std::task::Poll::Ready(Some(Ok("late".to_string()))),
                }
            })) as DeltaStream
        };
        let semaphore = Arc::new(tokio::sync::Semaphore::new(1));
        let permit = semaphore.clone().try_acquire_owned().expect("permit");
        let mut stream = PermitHeldStream {
            inner,
            permit: Some(permit),
            finished: false,
        };
        assert_eq!(stream.next().await.unwrap().unwrap(), "first");
        assert!(stream.next().await.is_none(), "the terminal item");
        assert_eq!(
            semaphore.available_permits(),
            1,
            "the permit is released at the terminal item"
        );
        // Fused: further polls answer None without touching the inner
        // stream, which would have produced "late" again.
        assert!(stream.next().await.is_none());
        assert!(stream.next().await.is_none());
        assert_eq!(
            polls.load(Ordering::SeqCst),
            2,
            "the inner stream was polled after the stream ended"
        );
    }

    /// What the provider does next with one call.
    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Fate {
        /// The answer, or the start of a stream.
        Good,
        Broken,
        /// A 429 that asks for a wait, then one replay.
        Limited,
        /// A 502: the quarantine, then one replay.
        Uncertain,
        Panic,
    }

    /// A provider whose calls stay inside until the test says how each ends.
    /// The prompt of a call is its number.
    #[derive(Default)]
    struct GatedProvider {
        /// Every arrival, a replay included.
        arrived: Mutex<Vec<usize>>,
        inside: Mutex<Vec<usize>>,
        fates: Mutex<HashMap<usize, mpsc::UnboundedReceiver<Fate>>>,
    }

    /// One call inside the provider, until it is dropped.
    struct Inside(Arc<GatedProvider>, usize);

    impl Inside {
        fn enter(provider: &Arc<GatedProvider>, request: &ChatRequest) -> Self {
            let call = request.messages[0].content.parse().unwrap();
            provider.arrived.lock().unwrap().push(call);
            provider.inside.lock().unwrap().push(call);
            Self(provider.clone(), call)
        }

        async fn fate(&self) -> LlmResult<()> {
            let mut fates = self.0.fates.lock().unwrap().remove(&self.1).unwrap();
            let fate = fates.recv().await.unwrap();
            self.0.fates.lock().unwrap().insert(self.1, fates);
            match fate {
                Fate::Good => Ok(()),
                Fate::Broken => Err(LlmError::Serde("broken".into())),
                Fate::Limited => Err(LlmError::RateLimited {
                    retry_after_secs: Some(5),
                    body: String::new(),
                }),
                Fate::Uncertain => Err(LlmError::Provider {
                    status: 502,
                    body: String::new(),
                    retry_after: None,
                }),
                Fate::Panic => panic!("provider bug"),
            }
        }
    }

    impl Drop for Inside {
        fn drop(&mut self) {
            self.0.inside.lock().unwrap().retain(|call| *call != self.1);
        }
    }

    #[async_trait]
    impl LlmProvider for Arc<GatedProvider> {
        fn name(&self) -> &'static str {
            "gated"
        }

        fn model(&self) -> &str {
            "test"
        }

        async fn complete(&self, request: ChatRequest) -> LlmResult<ChatResponse> {
            Inside::enter(self, &request).fate().await?;
            response()
        }

        async fn complete_structured_raw(
            &self,
            request: ChatRequest,
            _schema: serde_json::Value,
        ) -> LlmResult<serde_json::Value> {
            self.complete(request).await?;
            Ok(serde_json::json!({"ok": true}))
        }

        async fn complete_stream(&self, request: ChatRequest) -> LlmResult<DeltaStream> {
            let inside = Inside::enter(self, &request);
            inside.fate().await?;
            Ok(Box::pin(futures_util::stream::unfold(
                Some(inside),
                |inside| async move {
                    let inside = inside?;
                    match inside.fate().await {
                        Ok(()) => None,
                        Err(error) => Some((Err(error), None)),
                    }
                },
            )))
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq)]
    enum Kind {
        Plain,
        Structured,
        Stream,
    }

    /// A call the test started and has not seen end.
    struct Open {
        call: usize,
        lane: usize,
        /// A stream not opened yet; its first good fate only opens it.
        opens: bool,
        /// Its stream is open: an error inside it is never replayed.
        streaming: bool,
        /// Waiting for its one replay, its permit still held.
        cooling: bool,
        replayed: bool,
        fate: mpsc::UnboundedSender<Fate>,
        task: tokio::task::JoinHandle<LlmResult<()>>,
    }

    const SUMMARY: usize = 0;
    const ASSISTANT: usize = 1;
    const QUEUE: usize = 3;

    /// One history of summary and assistant calls that start, end, fail and
    /// are cancelled, several of them between two looks at the provider.
    async fn one_history(
        g: &mut Gen,
        tried: &RefCell<BTreeSet<&'static str>>,
    ) -> Result<(), String> {
        let setting = g.below(3);
        let inner = Arc::new(GatedProvider::default());
        let mut guard = AdmittedLlmProvider::new(Arc::new(inner.clone()), None, None).unwrap();
        guard.max_waiters = QUEUE;
        let guard = guard.with_interactive_lane(setting);
        // A workload chain joins the same permits.
        let chains: [Arc<dyn LlmProvider>; 2] = [
            Arc::new(guard.sharing(Arc::new(inner.clone()))),
            Arc::new(guard),
        ];
        // Without the setting the assistant's calls join the summaries'.
        let limits = if setting == 0 {
            vec![1]
        } else {
            vec![1, setting]
        };
        let mut open: Vec<Open> = Vec::new();
        let mut story: Vec<String> = vec![format!("setting {setting}")];
        let mut calls = 0;

        let rounds = 1 + g.below(14);
        for round in 0..rounds + 40 {
            let draining = round >= rounds;
            if draining && open.is_empty() {
                break;
            }
            let crowd =
                |open: &[Open], lane: usize| open.iter().filter(|it| it.lane == lane).count();
            let mut arrivals: Vec<usize> = limits
                .iter()
                .enumerate()
                .map(|(lane, _)| crowd(&open, lane))
                .collect();
            let mut may_be_refused = BTreeSet::new();
            let mut touched = BTreeSet::new();
            let mut ended = BTreeSet::new();
            if open.iter().any(|it| it.cooling) && (draining || g.once_in(4)) {
                story.push("wait 80 s".into());
                tokio::time::advance(Duration::from_secs(80)).await;
                for it in &mut open {
                    it.replayed |= std::mem::take(&mut it.cooling);
                }
            } else {
                for _ in 0..1 + g.below(3) {
                    let action = if draining { 3 } else { g.below(6) };
                    if action < 3 {
                        let who = if g.once_in(2) { ASSISTANT } else { SUMMARY };
                        let kind = [Kind::Plain, Kind::Structured, Kind::Stream][g.below(3)];
                        let chain = &chains[g.below(2)];
                        let chain = match who {
                            ASSISTANT => crate::interactive_lane(chain),
                            _ => chain.clone(),
                        };
                        let lane = who.min(limits.len() - 1);
                        let (fate, fates) = mpsc::unbounded_channel();
                        inner.fates.lock().unwrap().insert(calls, fates);
                        if arrivals[lane] >= limits[lane] + QUEUE {
                            may_be_refused.insert(calls);
                        }
                        arrivals[lane] += 1;
                        story.push(format!(
                            "{} {calls} starts, {kind:?}",
                            ["summary", "assistant"][who]
                        ));
                        let request = ChatRequest::user_prompt(calls.to_string());
                        let task = tokio::spawn(async move {
                            match kind {
                                Kind::Plain => chain.complete(request).await.map(|_| ()),
                                Kind::Structured => chain
                                    .complete_structured_raw(request, serde_json::json!({}))
                                    .await
                                    .map(|_| ()),
                                Kind::Stream => {
                                    let mut stream = chain.complete_stream(request).await?;
                                    while let Some(piece) = stream.next().await {
                                        piece?;
                                    }
                                    Ok(())
                                }
                            }
                        });
                        open.push(Open {
                            call: calls,
                            lane,
                            opens: kind == Kind::Stream,
                            streaming: false,
                            cooling: false,
                            replayed: false,
                            fate,
                            task,
                        });
                        calls += 1;
                        continue;
                    }
                    if open.is_empty() {
                        continue;
                    }
                    let inside = inner.inside.lock().unwrap().clone();
                    let at = g.below(open.len());
                    let it = &mut open[at];
                    if !touched.insert(it.call) {
                        continue;
                    }
                    if action == 5 {
                        story.push(format!("{} is cancelled", it.call));
                        tried.borrow_mut().insert(if inside.contains(&it.call) {
                            "cancelled inside"
                        } else if it.cooling {
                            "cancelled in quarantine"
                        } else {
                            "cancelled in the queue"
                        });
                        it.task.abort();
                        ended.insert(it.call);
                    } else if inside.contains(&it.call) {
                        let fates = [
                            Fate::Good,
                            Fate::Broken,
                            Fate::Limited,
                            Fate::Uncertain,
                            Fate::Panic,
                        ];
                        let fate = if draining {
                            Fate::Good
                        } else {
                            fates[g.below(5)]
                        };
                        story.push(format!("{} gets {fate:?}", it.call));
                        it.fate.send(fate).unwrap();
                        match fate {
                            Fate::Good if it.opens => {
                                it.opens = false;
                                it.streaming = true;
                            }
                            Fate::Limited | Fate::Uncertain if !it.replayed && !it.streaming => {
                                it.cooling = true;
                                tried.borrow_mut().insert("quarantined");
                            }
                            _ => {
                                ended.insert(it.call);
                            }
                        }
                    }
                }
            }
            // Long enough for every task to act on what happened; the clock
            // stands still.
            for _ in 0..40 {
                tokio::task::yield_now().await;
            }

            let arrived = inner.arrived.lock().unwrap().clone();
            let inside = inner.inside.lock().unwrap().clone();
            let wrong = |why: String| Err(format!("{why}\n{}", story.join("\n")));
            let mut left = Vec::new();
            for it in open {
                if ended.contains(&it.call) {
                    if !it.task.is_finished() {
                        return wrong(format!("{} did not end", it.call));
                    }
                } else if it.task.is_finished() {
                    let refused = matches!(it.task.await, Ok(Err(LlmError::AdmissionFull)));
                    if !refused || !may_be_refused.contains(&it.call) {
                        return wrong(format!("{} ended on its own", it.call));
                    }
                    tried.borrow_mut().insert("refused by a full queue");
                } else {
                    left.push(it);
                }
            }
            open = left;
            for (lane, limit) in limits.iter().enumerate() {
                let waiting: Vec<&Open> = open.iter().filter(|it| it.lane == lane).collect();
                if waiting.len() > limit + QUEUE {
                    return wrong(format!("lane {lane} queues more than {QUEUE}"));
                }
                // The permits belong to the calls that came first.
                for (place, it) in waiting.iter().enumerate() {
                    let holds = place < *limit;
                    if arrived.contains(&it.call) != holds {
                        return wrong(format!("{} admitted: {}", it.call, !holds));
                    }
                    if inside.contains(&it.call) != (holds && !it.cooling) {
                        return wrong(format!("{} inside: {}", it.call, inside.contains(&it.call)));
                    }
                }
            }
            if inside
                .iter()
                .any(|call| open.iter().all(|it| it.call != *call))
            {
                return wrong(format!("a call that ended is still inside: {inside:?}"));
            }
        }
        if open.is_empty() {
            Ok(())
        } else {
            Err(format!("calls never ended\n{}", story.join("\n")))
        }
    }

    // Mutations captured: an assistant handed the summaries' permits, a permit
    // kept by a cancelled call, one released before the replay, one queue for
    // both lanes, a lane opened with the setting at 0.
    #[test]
    fn permits_hold_in_any_order_of_starts_ends_failures_and_cancellations() {
        let tried = RefCell::new(BTreeSet::new());
        check("permits", 1_000, |g| {
            tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .start_paused(true)
                .build()
                .unwrap()
                .block_on(one_history(g, &tried))
        });
        let tried: Vec<_> = tried.into_inner().into_iter().collect();
        assert_eq!(
            tried,
            [
                "cancelled in quarantine",
                "cancelled in the queue",
                "cancelled inside",
                "quarantined",
                "refused by a full queue",
            ]
        );
    }
}
