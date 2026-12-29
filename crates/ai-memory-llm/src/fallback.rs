//! Ordered LLM provider fallback chain.
//!
//! See `docs/llm-provider-fallback.md` (issue #648) for the full design.
//! `FallbackLlmProvider` wraps an ordered list of already-constructed
//! providers behind the same [`LlmProvider`] trait: on a safe fast failure
//! (`LlmError::is_fast_retryable()`) it advances to the next eligible candidate,
//! preserving the original request, schema, and operation id; a
//! failure of uncertain delivery or a deterministic failure returns
//! immediately without trying the rest of the chain. Exhausted credit or quota
//! also advances and opens a longer cooldown.
//!
//! The error that ends the chain is the answering candidate's own, untouched.
//! That an earlier candidate was out with a 503 is noted beside it, for a
//! caller that runs the call in [`crate::noting_earlier_outage`].
//!
//! A fast-retryable failure or retry hint opens a circuit for at least
//! [`CIRCUIT_COOLDOWN`]; exhausted credit or quota keeps the candidate out for the
//! longer quota cooldown ([`DEFAULT_QUOTA_COOLDOWN`] unless configured). When
//! the cooldown ends, the next real call probes that candidate first again,
//! so a topped-up primary takes over without a restart and without any
//! background traffic.
//!
//! `Config::llm_provider_chain` in `ai-memory-cli` is the sole place that
//! builds one; `build_provider` remains the sole construction path for each
//! candidate.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use jiff::Timestamp;
use tokio::time::Instant;
use tracing::{debug, info, warn};

use crate::error::{FailoverClass, LlmError, LlmResult};
use crate::health::CandidateHealth;
use crate::images::ensure_images_accepted;
use crate::provider::{DeltaStream, LlmProvider};
use crate::types::{ChatRequest, ChatResponse, LlmOperationId, StructuredResponse};

/// How long a candidate's circuit stays open after a fast-retryable failure,
/// or a failure carrying a provider retry hint, before it is eligible again.
/// A longer hint extends the cooldown up to one hour. Restarting the process
/// clears all circuit state; there is no durable or cross-process cooldown.
pub const CIRCUIT_COOLDOWN: Duration = Duration::from_secs(30);
const MAX_CIRCUIT_COOLDOWN: Duration = Duration::from_secs(60 * 60);
/// How long a candidate whose provider reported exhausted credit, quota or
/// billing stays out of the chain before the next call probes it again.
/// `llm_quota_cooldown_secs` in `ai-memory-cli` overrides it.
pub const DEFAULT_QUOTA_COOLDOWN: Duration = Duration::from_secs(15 * 60);

/// One provider in an ordered fallback chain.
///
/// Carries only the diagnostic labels used by health reporting and circuit
/// tracking — never the raw configuration or credentials that built
/// `inner`. `build_provider` remains the sole construction path; this type
/// only wraps its result.
pub struct Candidate {
    provider: &'static str,
    model: String,
    inner: Arc<dyn LlmProvider>,
}

impl Candidate {
    /// Wrap an already-constructed provider for use in a fallback chain.
    #[must_use]
    pub fn new(
        provider: &'static str,
        model: impl Into<String>,
        inner: Arc<dyn LlmProvider>,
    ) -> Self {
        Self {
            provider,
            model: model.into(),
            inner,
        }
    }
}

/// Per-candidate mutable state: circuit + last-call bookkeeping, shared
/// between the call path and health reporting.
#[derive(Default)]
struct CandidateState {
    last_success_at: Option<Timestamp>,
    last_error_at: Option<Timestamp>,
    last_error_status: Option<u16>,
    last_error_class: Option<&'static str>,
    circuit_open_until: Option<Instant>,
    /// Why the circuit was last opened, for health reporting.
    circuit_reason: Option<FailoverClass>,
    circuit_transport_unreachable: bool,
    /// The circuit was last opened by a non-quota HTTP 503.
    circuit_provider_unavailable: bool,
}

struct CandidateEntry {
    candidate: Candidate,
    state: Mutex<CandidateState>,
}

impl CandidateEntry {
    /// Whether the request has images this candidate cannot send. Skipping it
    /// is not a failure: its circuit and health stay as they were, and the
    /// error of an exhausted chain covers only the candidates that could
    /// have answered.
    fn cannot_take(&self, request: &ChatRequest) -> bool {
        let skip = request.has_images() && !self.candidate.inner.supports_images();
        if skip {
            debug!(
                provider = self.candidate.provider,
                model = %self.candidate.model,
                "llm fallback candidate skipped: it does not accept images"
            );
        }
        skip
    }
}

struct CandidateFailure {
    description: String,
    quota_until: Option<Instant>,
    provider_unavailable: bool,
}

/// Ordered LLM provider fallback chain.
///
/// Tries each eligible candidate in declaration order, advancing only on a
/// safe fast failure; any other failure returns immediately. See the
/// module docs and `docs/llm-provider-fallback.md`.
pub struct FallbackLlmProvider {
    entries: Vec<CandidateEntry>,
    /// Index of the candidate that answered the most recently completed
    /// call, for health reporting.
    last_selected: Mutex<Option<usize>>,
    /// Circuit cooldown after exhausted credit or quota.
    quota_cooldown: Duration,
}

impl FallbackLlmProvider {
    /// Build a chain from an ordered list of candidates (primary first,
    /// then fallbacks in declaration order).
    #[must_use]
    pub fn new(candidates: Vec<Candidate>) -> Self {
        Self {
            entries: candidates
                .into_iter()
                .map(|candidate| CandidateEntry {
                    candidate,
                    state: Mutex::new(CandidateState::default()),
                })
                .collect(),
            last_selected: Mutex::new(None),
            quota_cooldown: DEFAULT_QUOTA_COOLDOWN,
        }
    }

    /// Override how long a candidate that reported exhausted credit or quota
    /// is skipped before the next call probes it again
    /// ([`DEFAULT_QUOTA_COOLDOWN`] by default).
    #[must_use]
    pub const fn with_quota_cooldown(mut self, cooldown: Duration) -> Self {
        self.quota_cooldown = cooldown;
        self
    }

    /// The circuit cooldown a failure earns, if any. A fast-retryable
    /// failure or a provider retry hint opens the circuit for 30 seconds
    /// to one hour, depending on the hint. Exhausted quota
    /// gets the quota cooldown, stretched by a longer hint (a quota reset
    /// time) up to one hour or the quota cooldown, whichever is longer.
    fn cooldown_for(&self, err: &LlmError) -> Option<(FailoverClass, Duration)> {
        match err.failover_class() {
            FailoverClass::QuotaExhausted => Some((
                FailoverClass::QuotaExhausted,
                err.retry_after()
                    .unwrap_or(self.quota_cooldown)
                    .max(self.quota_cooldown)
                    .min(MAX_CIRCUIT_COOLDOWN.max(self.quota_cooldown)),
            )),
            class if err.is_fast_retryable() || err.retry_after().is_some() => Some((
                class,
                err.retry_after()
                    .unwrap_or(CIRCUIT_COOLDOWN)
                    .max(CIRCUIT_COOLDOWN)
                    .min(MAX_CIRCUIT_COOLDOWN),
            )),
            _ => None,
        }
    }

    fn record_success(&self, index: usize) {
        {
            let mut state = self.entries[index]
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.last_success_at = Some(Timestamp::now());
            state.circuit_open_until = None;
            state.circuit_reason = None;
            state.circuit_transport_unreachable = false;
            state.circuit_provider_unavailable = false;
        }
        let previous = self
            .last_selected
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replace(index);
        // Logged on a change of answering candidate only, so a primary that
        // stays down for an hour yields one line instead of one per call.
        let switched = match previous {
            Some(previous) => previous != index,
            None => index > 0,
        };
        if switched {
            let candidate = &self.entries[index].candidate;
            info!(
                provider = candidate.provider,
                model = %candidate.model,
                position = index,
                "llm fallback chain now answering from this candidate"
            );
        }
    }

    fn record_error(&self, index: usize, err: &LlmError) {
        let outcome = self.cooldown_for(err);
        let cooldown = outcome.map(|(_, cooldown)| cooldown);
        let should_log_transient = {
            let mut state = self.entries[index]
                .state
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let circuit_was_open =
                matches!(state.circuit_open_until, Some(until) if Instant::now() < until);
            state.last_error_at = Some(Timestamp::now());
            state.last_error_status = err.http_status();
            state.last_error_class = Some(err.class());
            if let Some((class, cooldown)) = outcome {
                // Overlapping failures keep the later deadline, and the
                // reason follows whichever failure set it: a short transient
                // blip must not shorten or relabel a quota cooldown.
                let deadline = Instant::now() + cooldown;
                if state
                    .circuit_open_until
                    .is_none_or(|until| deadline >= until)
                {
                    state.circuit_open_until = Some(deadline);
                    state.circuit_reason = Some(class);
                    state.circuit_transport_unreachable = err.is_transport_unreachable();
                    state.circuit_provider_unavailable = err.is_provider_unavailable();
                }
            }
            cooldown.is_some() && !circuit_was_open
        };
        // Redacted fields only, as the reranker does: the `Display` of a
        // provider failure carries the upstream response body. The model is
        // the failing candidate's, which the caller cannot see: every caller
        // labels the chain with its first candidate.
        let candidate = &self.entries[index].candidate;
        match outcome {
            Some((FailoverClass::QuotaExhausted, cooldown)) if should_log_transient => warn!(
                provider = candidate.provider,
                model = %candidate.model,
                position = index,
                error_class = err.class(),
                error_status = ?err.http_status(),
                cooldown_secs = cooldown.as_secs(),
                "llm fallback candidate is out of credit or quota; skipping it until \
                 its quota cooldown ends, then probing it again"
            ),
            Some((_, cooldown)) if should_log_transient => warn!(
                provider = candidate.provider,
                model = %candidate.model,
                position = index,
                error_class = err.class(),
                error_status = ?err.http_status(),
                cooldown_secs = cooldown.as_secs(),
                "llm fallback candidate failed; skipping it until its cooldown ends"
            ),
            Some(_) => {}
            None => debug!(
                provider = candidate.provider,
                model = %candidate.model,
                position = index,
                error_class = err.class(),
                error_status = ?err.http_status(),
                "llm fallback candidate failed deterministically; the chain stops here"
            ),
        }
    }

    fn describe_failure(&self, index: usize, err: &LlmError) -> CandidateFailure {
        let entry = &self.entries[index];
        let candidate = &entry.candidate;
        let description = match err.http_status() {
            Some(status) => format!(
                "{}/{}: {} {status}",
                candidate.provider,
                candidate.model,
                err.class()
            ),
            None => format!(
                "{}/{}: {}",
                candidate.provider,
                candidate.model,
                err.class()
            ),
        };
        let quota_until = match self.cooldown_for(err) {
            Some((FailoverClass::QuotaExhausted, delay)) => {
                let state = entry
                    .state
                    .lock()
                    .unwrap_or_else(|error| error.into_inner());
                let deadline = Instant::now() + delay;
                Some(
                    state
                        .circuit_open_until
                        .map_or(deadline, |open| open.max(deadline)),
                )
            }
            _ => None,
        };
        CandidateFailure {
            description,
            quota_until,
            provider_unavailable: err.is_provider_unavailable(),
        }
    }

    /// Summary entry for a candidate skipped because its circuit is open, so
    /// an aggregate error with every circuit open still names the reason.
    fn skipped_candidate(&self, index: usize) -> Option<(CandidateFailure, bool)> {
        let entry = &self.entries[index];
        let state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
        let until = state.circuit_open_until?;
        if Instant::now() >= until {
            return None;
        }

        let candidate = &entry.candidate;
        let reason = state
            .circuit_reason
            .map_or("transient", FailoverClass::as_str);
        Some((
            CandidateFailure {
                description: format!(
                    "{}/{}: skipped (circuit open: {reason})",
                    candidate.provider, candidate.model
                ),
                quota_until: (state.circuit_reason == Some(FailoverClass::QuotaExhausted))
                    .then_some(until),
                provider_unavailable: state.circuit_provider_unavailable,
            },
            state.circuit_transport_unreachable,
        ))
    }

    /// Tell a caller that asked for it whether one of the candidates that
    /// failed so far is out with a 503. The error of the next one does not say,
    /// nor does the one the admission guard puts in place of an exhausted chain.
    fn note_earlier_outage(failures: &[CandidateFailure]) {
        crate::outage::note(failures.iter().any(|failure| failure.provider_unavailable));
    }

    fn exhausted(
        attempted: usize,
        failures: Vec<CandidateFailure>,
        transport_unreachable: bool,
    ) -> LlmError {
        Self::note_earlier_outage(&failures);
        let quota_until = if failures.iter().all(|failure| failure.quota_until.is_some()) {
            let deadlines = failures.iter().filter_map(|failure| failure.quota_until);
            deadlines.clone().min().zip(deadlines.max())
        } else {
            None
        };
        let provider_unavailable = failures.iter().any(|failure| failure.provider_unavailable);
        let summary = failures
            .into_iter()
            .map(|failure| failure.description)
            .collect::<Vec<_>>()
            .join("; ");
        if transport_unreachable {
            LlmError::FallbackTransportUnreachable { attempted, summary }
        } else if let Some((first, last)) = quota_until {
            let now = Instant::now();
            LlmError::FallbackQuotaExhausted {
                attempted,
                summary,
                retry_after: first.saturating_duration_since(now),
                restart_retry_after: last.saturating_duration_since(now),
            }
        } else {
            LlmError::AllCandidatesFailed {
                attempted,
                summary,
                provider_unavailable,
            }
        }
    }
}

#[async_trait]
impl LlmProvider for FallbackLlmProvider {
    fn name(&self) -> &'static str {
        self.entries
            .first()
            .map_or("fallback-chain-empty", |entry| entry.candidate.provider)
    }

    fn model(&self) -> &str {
        self.entries
            .first()
            .map_or("", |entry| entry.candidate.model.as_str())
    }

    /// The primary's answer: a reserve without image support is skipped for a
    /// request with images, and one with it does not make up for the primary.
    fn supports_images(&self) -> bool {
        self.entries
            .first()
            .is_some_and(|entry| entry.candidate.inner.supports_images())
    }

    async fn complete(&self, request: ChatRequest) -> LlmResult<ChatResponse> {
        ensure_images_accepted(self, &request)?;
        let mut attempted = 0usize;
        let mut summary = Vec::new();
        let mut transport_unreachable = !self.entries.is_empty();
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.cannot_take(&request) {
                continue;
            }
            if let Some((description, skipped_for_transport)) = self.skipped_candidate(i) {
                summary.push(description);
                transport_unreachable &= skipped_for_transport;
                continue;
            }
            attempted += 1;
            Self::note_earlier_outage(&summary);
            match entry.candidate.inner.complete(request.clone()).await {
                Ok(response) => {
                    self.record_success(i);
                    return Ok(response);
                }
                Err(err) => {
                    let fail_over = err.should_fail_over();
                    transport_unreachable &= err.is_transport_unreachable();
                    summary.push(self.describe_failure(i, &err));
                    self.record_error(i, &err);
                    if !fail_over {
                        return Err(err);
                    }
                }
            }
        }
        Err(Self::exhausted(attempted, summary, transport_unreachable))
    }

    async fn complete_with_operation_id(
        &self,
        request: ChatRequest,
        operation_id: LlmOperationId,
    ) -> LlmResult<ChatResponse> {
        ensure_images_accepted(self, &request)?;
        let mut attempted = 0usize;
        let mut summary = Vec::new();
        let mut transport_unreachable = !self.entries.is_empty();
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.cannot_take(&request) {
                continue;
            }
            if let Some((description, skipped_for_transport)) = self.skipped_candidate(i) {
                summary.push(description);
                transport_unreachable &= skipped_for_transport;
                continue;
            }
            attempted += 1;
            Self::note_earlier_outage(&summary);
            match entry
                .candidate
                .inner
                .complete_with_operation_id(request.clone(), operation_id.clone())
                .await
            {
                Ok(response) => {
                    self.record_success(i);
                    return Ok(response);
                }
                Err(err) => {
                    let fail_over = err.should_fail_over();
                    transport_unreachable &= err.is_transport_unreachable();
                    summary.push(self.describe_failure(i, &err));
                    self.record_error(i, &err);
                    if !fail_over {
                        return Err(err);
                    }
                }
            }
        }
        Err(Self::exhausted(attempted, summary, transport_unreachable))
    }

    async fn complete_structured_raw(
        &self,
        request: ChatRequest,
        schema: serde_json::Value,
    ) -> LlmResult<serde_json::Value> {
        Ok(self
            .complete_structured_with_usage(request, schema, None)
            .await?
            .value)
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
        let mut attempted = 0usize;
        let mut summary = Vec::new();
        let mut transport_unreachable = !self.entries.is_empty();
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.cannot_take(&request) {
                continue;
            }
            if let Some((description, skipped_for_transport)) = self.skipped_candidate(i) {
                summary.push(description);
                transport_unreachable &= skipped_for_transport;
                continue;
            }
            attempted += 1;
            Self::note_earlier_outage(&summary);
            match entry
                .candidate
                .inner
                .complete_structured_with_usage(
                    request.clone(),
                    schema.clone(),
                    operation_id.clone(),
                )
                .await
            {
                Ok(value) => {
                    self.record_success(i);
                    return Ok(value);
                }
                Err(err) => {
                    let fail_over = err.should_fail_over();
                    transport_unreachable &= err.is_transport_unreachable();
                    summary.push(self.describe_failure(i, &err));
                    self.record_error(i, &err);
                    if !fail_over {
                        return Err(err);
                    }
                }
            }
        }
        Err(Self::exhausted(attempted, summary, transport_unreachable))
    }

    async fn complete_stream(&self, request: ChatRequest) -> LlmResult<DeltaStream> {
        // Failover only BEFORE the first delta: once a candidate produced
        // text, its stream is delivered as-is — a mid-stream error surfaces
        // to the caller instead of silently restarting generation (and is
        // not recorded as a candidate error; the call succeeded as far as
        // the chain is concerned).
        ensure_images_accepted(self, &request)?;
        let mut attempted = 0usize;
        let mut summary = Vec::new();
        let mut transport_unreachable = !self.entries.is_empty();
        for (i, entry) in self.entries.iter().enumerate() {
            if entry.cannot_take(&request) {
                continue;
            }
            if let Some((description, skipped_for_transport)) = self.skipped_candidate(i) {
                summary.push(description);
                transport_unreachable &= skipped_for_transport;
                continue;
            }
            attempted += 1;
            Self::note_earlier_outage(&summary);
            match entry.candidate.inner.complete_stream(request.clone()).await {
                Ok(mut stream) => {
                    use futures_util::StreamExt;
                    match stream.next().await {
                        Some(Ok(first)) => {
                            self.record_success(i);
                            return Ok(Box::pin(
                                futures_util::stream::once(
                                    async move { Ok::<String, LlmError>(first) },
                                )
                                .chain(stream),
                            ));
                        }
                        Some(Err(err)) => {
                            let fail_over = err.should_fail_over();
                            transport_unreachable &= err.is_transport_unreachable();
                            summary.push(self.describe_failure(i, &err));
                            self.record_error(i, &err);
                            if !fail_over {
                                return Err(err);
                            }
                        }
                        None => {
                            // An empty stream is a successful (if empty)
                            // answer, like an empty completion.
                            self.record_success(i);
                            return Ok(Box::pin(futures_util::stream::empty()));
                        }
                    }
                }
                Err(err) => {
                    let fail_over = err.should_fail_over();
                    transport_unreachable &= err.is_transport_unreachable();
                    summary.push(self.describe_failure(i, &err));
                    self.record_error(i, &err);
                    if !fail_over {
                        return Err(err);
                    }
                }
            }
        }
        Err(Self::exhausted(attempted, summary, transport_unreachable))
    }

    fn candidate_health(&self) -> Vec<CandidateHealth> {
        let selected = *self.last_selected.lock().unwrap_or_else(|e| e.into_inner());
        self.entries
            .iter()
            .enumerate()
            .map(|(i, entry)| {
                let state = entry.state.lock().unwrap_or_else(|e| e.into_inner());
                let now = Instant::now();
                CandidateHealth {
                    provider: entry.candidate.provider.to_string(),
                    model: entry.candidate.model.clone(),
                    last_selected: selected == Some(i),
                    last_success_at: state.last_success_at,
                    last_error_at: state.last_error_at,
                    last_error_status: state.last_error_status,
                    last_error_class: state.last_error_class.map(str::to_string),
                    // Only report while the cooldown genuinely has not
                    // elapsed yet — a stale past instant (no later call
                    // resets it) would otherwise read as "still open".
                    circuit_open_until: state.circuit_open_until.and_then(|until| {
                        (until > now)
                            .then(|| Timestamp::now() + until.saturating_duration_since(now))
                    }),
                    circuit_reason: state
                        .circuit_open_until
                        .filter(|until| *until > now)
                        .and(state.circuit_reason)
                        .map(|reason| reason.as_str().to_string()),
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::types::{ChatMessage, Usage};

    /// A scripted provider double: returns each configured outcome in
    /// order (repeating the last one once exhausted), and records every
    /// request/schema/operation id it was called with.
    struct ScriptedLlm {
        name: &'static str,
        model: String,
        outcomes: Mutex<Vec<LlmResult<ChatResponse>>>,
        calls: AtomicUsize,
        seen_requests: Mutex<Vec<ChatRequest>>,
        seen_schemas: Mutex<Vec<serde_json::Value>>,
        seen_operation_ids: Mutex<Vec<Option<LlmOperationId>>>,
    }

    impl ScriptedLlm {
        fn new(name: &'static str, model: &str, outcomes: Vec<LlmResult<ChatResponse>>) -> Self {
            Self {
                name,
                model: model.to_string(),
                outcomes: Mutex::new(outcomes),
                calls: AtomicUsize::new(0),
                seen_requests: Mutex::new(Vec::new()),
                seen_schemas: Mutex::new(Vec::new()),
                seen_operation_ids: Mutex::new(Vec::new()),
            }
        }

        fn ok(name: &'static str, model: &str, text: &str) -> Self {
            Self::new(
                name,
                model,
                vec![Ok(ChatResponse {
                    text: text.to_string(),
                    usage: Some(Usage::default()),
                    model: model.to_string(),
                })],
            )
        }

        fn err(name: &'static str, model: &str, err: LlmError) -> Self {
            Self::new(name, model, vec![Err(err)])
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        fn next_outcome(&self) -> LlmResult<ChatResponse> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut outcomes = self.outcomes.lock().unwrap();
            if outcomes.len() > 1 {
                outcomes.remove(0)
            } else {
                clone_outcome(&outcomes[0])
            }
        }

        fn record(&self, request: &ChatRequest, operation_id: Option<LlmOperationId>) {
            self.seen_requests.lock().unwrap().push(request.clone());
            self.seen_operation_ids.lock().unwrap().push(operation_id);
        }
    }

    fn clone_outcome(outcome: &LlmResult<ChatResponse>) -> LlmResult<ChatResponse> {
        match outcome {
            Ok(response) => Ok(response.clone()),
            Err(err) => Err(clone_err(err)),
        }
    }

    fn clone_err(err: &LlmError) -> LlmError {
        match err {
            LlmError::Provider {
                status,
                body,
                retry_after,
            } => LlmError::Provider {
                status: *status,
                body: body.clone(),
                retry_after: *retry_after,
            },
            LlmError::Capacity {
                body,
                retry_after_secs,
            } => LlmError::Capacity {
                body: body.clone(),
                retry_after_secs: *retry_after_secs,
            },
            LlmError::Serde(msg) => LlmError::Serde(msg.clone()),
            LlmError::UnexpectedShape(msg) => LlmError::UnexpectedShape(msg.clone()),
            LlmError::NotConfigured(msg) => LlmError::NotConfigured(msg.clone()),
            LlmError::Auth(msg) => LlmError::Auth(msg.clone()),
            LlmError::Schema(msg) => LlmError::Schema(msg.clone()),
            other => panic!("clone_err: unsupported variant in test double: {other}"),
        }
    }

    #[async_trait]
    impl LlmProvider for ScriptedLlm {
        fn name(&self) -> &'static str {
            self.name
        }

        fn model(&self) -> &str {
            &self.model
        }

        async fn complete(&self, request: ChatRequest) -> LlmResult<ChatResponse> {
            self.record(&request, None);
            self.next_outcome()
        }

        async fn complete_with_operation_id(
            &self,
            request: ChatRequest,
            operation_id: LlmOperationId,
        ) -> LlmResult<ChatResponse> {
            self.record(&request, Some(operation_id));
            self.next_outcome()
        }

        async fn complete_structured_raw(
            &self,
            request: ChatRequest,
            schema: serde_json::Value,
        ) -> LlmResult<serde_json::Value> {
            self.record(&request, None);
            self.seen_schemas.lock().unwrap().push(schema);
            self.next_outcome()
                .map(|response| serde_json::json!({ "text": response.text }))
        }

        async fn complete_structured_raw_with_operation_id(
            &self,
            request: ChatRequest,
            schema: serde_json::Value,
            operation_id: LlmOperationId,
        ) -> LlmResult<serde_json::Value> {
            self.record(&request, Some(operation_id));
            self.seen_schemas.lock().unwrap().push(schema);
            self.next_outcome()
                .map(|response| serde_json::json!({ "text": response.text }))
        }
    }

    fn transient(status: u16) -> LlmError {
        if status == 503 {
            return LlmError::Capacity {
                body: "upstream body that must never leak".to_string(),
                retry_after_secs: 1,
            };
        }
        LlmError::Provider {
            status,
            body: "upstream body that must never leak".to_string(),
            retry_after: None,
        }
    }

    #[tokio::test]
    async fn chain_tries_candidates_in_order_and_stops_at_first_success() {
        let first = Arc::new(ScriptedLlm::err("anthropic", "claude", transient(503)));
        let second = Arc::new(ScriptedLlm::ok("gemini", "gemini-flash", "second answer"));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("anthropic", "claude", first.clone()),
            Candidate::new("gemini", "gemini-flash", second.clone()),
        ]);

        let response = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap();

        assert_eq!(response.text, "second answer");
        assert_eq!(first.calls(), 1);
        assert_eq!(second.calls(), 1);
    }

    #[tokio::test]
    async fn all_four_methods_preserve_request_schema_and_operation_id() {
        let first = Arc::new(ScriptedLlm::err("primary", "m1", transient(503)));
        let second = Arc::new(ScriptedLlm::ok("secondary", "m2", "ok"));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("primary", "m1", first.clone()),
            Candidate::new("secondary", "m2", second.clone()),
        ]);
        let request = ChatRequest::user_prompt("preserve me").with_max_tokens(42);
        let schema = serde_json::json!({ "type": "object" });
        let op_id = LlmOperationId::new();

        chain.complete(request.clone()).await.unwrap();
        chain
            .complete_with_operation_id(request.clone(), op_id.clone())
            .await
            .unwrap();
        chain
            .complete_structured_raw(request.clone(), schema.clone())
            .await
            .unwrap();
        chain
            .complete_structured_raw_with_operation_id(
                request.clone(),
                schema.clone(),
                op_id.clone(),
            )
            .await
            .unwrap();

        // Every call advanced past `first` (transient) onto `second`, which
        // must have seen the exact same request/schema/operation id on
        // each of the four entry points.
        assert_eq!(second.calls(), 4);
        let seen_requests = second.seen_requests.lock().unwrap();
        assert!(seen_requests.iter().all(
            |r| matches!(&r.messages[..], [ChatMessage { content, .. }] if content == "preserve me")
                && r.max_tokens == 42
        ));
        let seen_schemas = second.seen_schemas.lock().unwrap();
        assert_eq!(seen_schemas.len(), 2);
        assert!(seen_schemas.iter().all(|s| *s == schema));
        let seen_ops = second.seen_operation_ids.lock().unwrap();
        // complete/complete_structured_raw pass None; the *_with_operation_id
        // calls pass the same op_id every time.
        assert_eq!(
            *seen_ops,
            vec![None, Some(op_id.clone()), None, Some(op_id)]
        );
    }

    #[tokio::test]
    async fn only_capacity_status_advances_to_the_next_candidate() {
        for status in [503] {
            let first = Arc::new(ScriptedLlm::err("primary", "m1", transient(status)));
            let second = Arc::new(ScriptedLlm::ok("secondary", "m2", "ok"));
            let chain = FallbackLlmProvider::new(vec![
                Candidate::new("primary", "m1", first.clone()),
                Candidate::new("secondary", "m2", second.clone()),
            ]);

            let result = chain.complete(ChatRequest::user_prompt("hi")).await;
            assert!(result.is_ok(), "status {status} should have advanced");
            assert_eq!(second.calls(), 1, "status {status} should have advanced");
        }
    }

    // Mutation captured: treating a completed 502/499 response as fast
    // failover would duplicate an expensive request on the second model.
    #[tokio::test]
    async fn ambiguous_statuses_do_not_fail_over_immediately() {
        for status in [499, 500, 502, 504] {
            let first = Arc::new(ScriptedLlm::err("primary", "m1", transient(status)));
            let second = Arc::new(ScriptedLlm::ok("secondary", "m2", "duplicate"));
            let chain = FallbackLlmProvider::new(vec![
                Candidate::new("primary", "m1", first),
                Candidate::new("secondary", "m2", second.clone()),
            ]);
            assert!(
                chain
                    .complete(ChatRequest::user_prompt("hi"))
                    .await
                    .is_err()
            );
            assert_eq!(
                second.calls(),
                0,
                "status {status} caused an immediate replay"
            );
        }
    }

    #[tokio::test]
    async fn deterministic_errors_stop_on_the_first_candidate() {
        let deterministic = [
            LlmError::Provider {
                status: 400,
                body: String::new(),
                retry_after: None,
            },
            LlmError::Provider {
                status: 401,
                body: String::new(),
                retry_after: None,
            },
            LlmError::Provider {
                status: 403,
                body: String::new(),
                retry_after: None,
            },
            LlmError::Provider {
                status: 404,
                body: String::new(),
                retry_after: None,
            },
            LlmError::Provider {
                status: 422,
                body: String::new(),
                retry_after: None,
            },
            LlmError::Schema("bad schema".into()),
            LlmError::Serde("deserialize failed".into()),
            LlmError::UnexpectedShape("no tool block".into()),
        ];
        for err in deterministic {
            let expected_class = err.class();
            let first = Arc::new(ScriptedLlm::err("primary", "m1", err));
            let second = Arc::new(ScriptedLlm::ok("secondary", "m2", "unreachable"));
            let chain = FallbackLlmProvider::new(vec![
                Candidate::new("primary", "m1", first.clone()),
                Candidate::new("secondary", "m2", second.clone()),
            ]);

            let result = chain.complete(ChatRequest::user_prompt("hi")).await;
            let returned = result.expect_err("deterministic error must propagate, not succeed");
            assert_eq!(returned.class(), expected_class);
            assert_eq!(first.calls(), 1);
            assert_eq!(
                second.calls(),
                0,
                "class {expected_class} must not try the next candidate"
            );
        }
    }

    #[tokio::test]
    async fn all_candidates_failing_returns_a_bounded_aggregate_error() {
        let first = Arc::new(ScriptedLlm::err(
            "primary",
            "m1",
            transient_with_body(503, "primary secret body"),
        ));
        let second = Arc::new(ScriptedLlm::err(
            "secondary",
            "m2",
            transient_with_body(503, "secondary secret body"),
        ));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("primary", "m1", first.clone()),
            Candidate::new("secondary", "m2", second.clone()),
        ]);

        let err = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .expect_err("every candidate failed");
        match &err {
            LlmError::AllCandidatesFailed {
                attempted, summary, ..
            } => {
                assert_eq!(*attempted, 2);
                assert!(summary.contains("primary/m1"));
                assert!(summary.contains("secondary/m2"));
                assert!(summary.contains("503"));
                assert!(summary.contains("503"));
                assert!(!summary.contains("secret body"));
            }
            other => panic!("expected AllCandidatesFailed, got {other}"),
        }
    }

    fn transient_with_body(status: u16, body: &str) -> LlmError {
        if status == 503 {
            return LlmError::Capacity {
                body: body.to_string(),
                retry_after_secs: 1,
            };
        }
        LlmError::Provider {
            status,
            body: body.to_string(),
            retry_after: None,
        }
    }

    #[test]
    fn provider_retry_hints_are_clamped_to_the_circuit_bounds() {
        let chain = FallbackLlmProvider::new(vec![Candidate::new(
            "primary",
            "m1",
            Arc::new(ScriptedLlm::ok("primary", "m1", "unused")),
        )]);

        for (hint, expected) in [(5, 30), (90, 90), (7_200, 3_600)] {
            let before = Instant::now();
            chain.record_error(
                0,
                &LlmError::Provider {
                    status: 429,
                    body: String::new(),
                    retry_after: Some(Duration::from_secs(hint)),
                },
            );
            let until = chain.entries[0]
                .state
                .lock()
                .unwrap()
                .circuit_open_until
                .unwrap();
            let actual = until.duration_since(before);
            assert!(
                actual >= Duration::from_secs(expected)
                    && actual < Duration::from_secs(expected + 1),
                "hint {hint}s produced {actual:?}"
            );
        }
    }

    // The fork's typed rejections carry the same hint through `retry_after()`,
    // so a long capacity hint holds the circuit open for the hint, while an
    // unhinted 5xx (possibly delivered) still leaves the circuit closed.
    #[test]
    fn typed_retry_hints_drive_the_circuit_and_unhinted_5xx_does_not() {
        let open_for = |err: LlmError| {
            let chain = FallbackLlmProvider::new(vec![Candidate::new(
                "primary",
                "m1",
                Arc::new(ScriptedLlm::ok("primary", "m1", "unused")),
            )]);
            let before = Instant::now();
            chain.record_error(0, &err);
            chain.entries[0]
                .state
                .lock()
                .unwrap()
                .circuit_open_until
                .map(|until| until.duration_since(before))
        };

        let capacity = open_for(LlmError::Capacity {
            body: String::new(),
            retry_after_secs: 90,
        })
        .expect("a capacity hint opens the circuit");
        assert!(
            capacity >= Duration::from_secs(90) && capacity < Duration::from_secs(91),
            "capacity hint produced {capacity:?}"
        );

        assert_eq!(
            open_for(LlmError::Provider {
                status: 500,
                body: String::new(),
                retry_after: None,
            }),
            None
        );

        // A 429 without a hint is neither fast-retryable nor hinted; the
        // admission guard's delayed replay handles it, not the circuit.
        let rate_limited = open_for(LlmError::RateLimited {
            body: String::new(),
            retry_after_secs: None,
        });
        assert_eq!(rate_limited, None);
    }

    #[test]
    fn overlapping_transient_failures_preserve_the_longer_cooldown() {
        let chain = FallbackLlmProvider::new(vec![Candidate::new(
            "primary",
            "m1",
            Arc::new(ScriptedLlm::ok("primary", "m1", "unused")),
        )]);
        chain.record_error(
            0,
            &LlmError::Provider {
                status: 429,
                body: String::new(),
                retry_after: Some(Duration::from_secs(1_800)),
            },
        );
        let deadline = chain.entries[0].state.lock().unwrap().circuit_open_until;

        // Another request was already in flight when the first failure
        // opened the circuit. Its default cooldown is shorter.
        chain.record_error(0, &transient(503));

        assert_eq!(
            chain.entries[0].state.lock().unwrap().circuit_open_until,
            deadline
        );
    }

    #[test]
    fn a_transient_failure_does_not_shorten_or_relabel_a_quota_cooldown() {
        let chain = FallbackLlmProvider::new(vec![Candidate::new(
            "primary",
            "m1",
            Arc::new(ScriptedLlm::ok("primary", "m1", "unused")),
        )]);
        chain.record_error(0, &quota(400, ANTHROPIC_CREDIT_BODY));
        let (deadline, reason) = {
            let state = chain.entries[0].state.lock().unwrap();
            (state.circuit_open_until, state.circuit_reason)
        };
        assert_eq!(reason, Some(FailoverClass::QuotaExhausted));

        // A request already in flight fails transiently afterwards.
        chain.record_error(0, &transient(503));

        let state = chain.entries[0].state.lock().unwrap();
        assert_eq!(state.circuit_open_until, deadline);
        assert_eq!(state.circuit_reason, Some(FailoverClass::QuotaExhausted));
    }

    #[tokio::test]
    async fn an_open_circuit_skips_only_its_candidate() {
        let first = Arc::new(ScriptedLlm::err("primary", "m1", transient(503)));
        let second = Arc::new(ScriptedLlm::ok("secondary", "m2", "ok"));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("primary", "m1", first.clone()),
            Candidate::new("secondary", "m2", second.clone()),
        ]);

        // First call: primary fails transiently and opens its circuit;
        // secondary answers.
        chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap();
        assert_eq!(first.calls(), 1);
        assert_eq!(second.calls(), 1);

        // Second call, still inside the cooldown: primary must be skipped
        // outright (not attempted again), secondary answers again.
        chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap();
        assert_eq!(first.calls(), 1, "an open circuit must not be attempted");
        assert_eq!(second.calls(), 2);
    }

    #[test]
    fn a_success_closes_an_open_circuit_immediately() {
        let chain = FallbackLlmProvider::new(vec![Candidate::new(
            "primary",
            "m1",
            Arc::new(ScriptedLlm::ok("primary", "m1", "ok")),
        )]);
        // Simulate an open circuit far in the future — a real cooldown, not
        // yet elapsed.
        {
            let mut state = chain.entries[0].state.lock().unwrap();
            state.circuit_open_until = Some(Instant::now() + Duration::from_secs(600));
        }
        assert!(chain.skipped_candidate(0).is_some());

        chain.record_success(0);

        assert!(
            chain.skipped_candidate(0).is_none(),
            "a success must close the circuit immediately, not wait out the cooldown"
        );
    }

    #[test]
    fn an_elapsed_cooldown_closes_the_circuit_without_an_explicit_success() {
        let chain = FallbackLlmProvider::new(vec![Candidate::new(
            "primary",
            "m1",
            Arc::new(ScriptedLlm::ok("primary", "m1", "ok")),
        )]);
        {
            let mut state = chain.entries[0].state.lock().unwrap();
            state.circuit_open_until = Some(Instant::now() - Duration::from_secs(1));
        }
        assert!(chain.skipped_candidate(0).is_none());
    }

    #[tokio::test]
    async fn candidate_health_reports_labels_last_selected_and_redacted_errors() {
        let first = Arc::new(ScriptedLlm::err(
            "primary",
            "m1",
            transient_with_body(503, "must not leak"),
        ));
        let second = Arc::new(ScriptedLlm::ok("secondary", "m2", "ok"));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("primary", "m1", first),
            Candidate::new("secondary", "m2", second),
        ]);

        chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap();

        let health = chain.candidate_health();
        assert_eq!(health.len(), 2);
        assert_eq!(health[0].provider, "primary");
        assert_eq!(health[0].model, "m1");
        assert!(!health[0].last_selected);
        assert_eq!(health[0].last_error_status, Some(503));
        assert_eq!(health[0].last_error_class.as_deref(), Some("capacity"));
        assert!(health[0].circuit_open_until.is_some());
        assert!(health[1].last_selected);
        assert!(health[1].last_success_at.is_some());
        assert!(health[1].circuit_open_until.is_none());

        let rendered = format!("{health:?}");
        assert!(!rendered.contains("must not leak"));
    }

    const ANTHROPIC_CREDIT_BODY: &str = r#"{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits."}}"#;
    const OPENAI_QUOTA_BODY: &str = r#"{"error":{"message":"You exceeded your current quota, please check your plan and billing details.","type":"insufficient_quota","param":null,"code":"insufficient_quota"}}"#;

    fn quota(status: u16, body: &str) -> LlmError {
        LlmError::Provider {
            status,
            body: body.to_string(),
            retry_after: None,
        }
    }

    fn remaining_cooldown(chain: &FallbackLlmProvider, index: usize) -> Duration {
        chain.entries[index]
            .state
            .lock()
            .unwrap()
            .circuit_open_until
            .expect("circuit open")
            .saturating_duration_since(Instant::now())
    }

    #[tokio::test]
    async fn exhausted_credit_fails_over_and_keeps_the_primary_out_for_the_quota_cooldown() {
        let primary = Arc::new(ScriptedLlm::err(
            "anthropic",
            "claude",
            quota(400, ANTHROPIC_CREDIT_BODY),
        ));
        let fallback = Arc::new(ScriptedLlm::ok("openai", "gpt", "from openai"));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("anthropic", "claude", primary.clone()),
            Candidate::new("openai", "gpt", fallback.clone()),
        ]);

        for _ in 0..3 {
            let response = chain
                .complete(ChatRequest::user_prompt("hi"))
                .await
                .expect("the fallback answers while the primary is out of credit");
            assert_eq!(response.text, "from openai");
        }
        // One probe, then the primary is skipped for the whole quota window.
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 3);
        let remaining = remaining_cooldown(&chain, 0);
        assert!(
            remaining > DEFAULT_QUOTA_COOLDOWN - Duration::from_secs(5)
                && remaining <= DEFAULT_QUOTA_COOLDOWN,
            "{remaining:?}"
        );

        let health = chain.candidate_health();
        assert_eq!(health[0].last_error_status, Some(400));
        assert_eq!(
            health[0].last_error_class.as_deref(),
            Some("quota-exhausted")
        );
        assert_eq!(health[0].circuit_reason.as_deref(), Some("quota-exhausted"));
        assert!(health[1].last_selected);
        assert!(health[1].circuit_reason.is_none());
        assert!(!format!("{health:?}").contains("credit balance"));
    }

    #[tokio::test]
    async fn every_quota_signal_advances_regardless_of_status() {
        for err in [
            quota(400, ANTHROPIC_CREDIT_BODY),
            quota(429, OPENAI_QUOTA_BODY),
            quota(
                402,
                r#"{"error":{"message":"Insufficient credits","code":402}}"#,
            ),
            quota(
                403,
                r#"{"type":"error","error":{"type":"permission_error","message":"This organization has been disabled."}}"#,
            ),
        ] {
            let status = err.http_status();
            let first = Arc::new(ScriptedLlm::err("primary", "m1", err));
            let second = Arc::new(ScriptedLlm::ok("secondary", "m2", "ok"));
            let chain = FallbackLlmProvider::new(vec![
                Candidate::new("primary", "m1", first.clone()),
                Candidate::new("secondary", "m2", second.clone()),
            ]);
            chain
                .complete_structured_raw(
                    ChatRequest::user_prompt("hi"),
                    serde_json::json!({ "type": "object" }),
                )
                .await
                .unwrap_or_else(|e| panic!("{status:?} must fail over: {e}"));
            assert_eq!(second.calls(), 1, "{status:?}");
        }
    }

    #[tokio::test]
    async fn the_primary_is_probed_again_after_the_quota_cooldown_and_takes_back_over() {
        let primary = Arc::new(ScriptedLlm::new(
            "anthropic",
            "claude",
            vec![
                Err(quota(400, ANTHROPIC_CREDIT_BODY)),
                Err(quota(400, ANTHROPIC_CREDIT_BODY)),
                Ok(ChatResponse {
                    text: "from anthropic".into(),
                    usage: None,
                    model: "claude".into(),
                }),
            ],
        ));
        let fallback = Arc::new(ScriptedLlm::ok("openai", "gpt", "from openai"));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("anthropic", "claude", primary.clone()),
            Candidate::new("openai", "gpt", fallback.clone()),
        ])
        .with_quota_cooldown(Duration::from_secs(600));
        let expire = |chain: &FallbackLlmProvider| {
            chain.entries[0].state.lock().unwrap().circuit_open_until =
                Some(Instant::now() - Duration::from_millis(1));
        };

        let first = chain.complete(ChatRequest::user_prompt("1")).await.unwrap();
        assert_eq!(first.text, "from openai");
        // Inside the window: no traffic to the primary.
        chain.complete(ChatRequest::user_prompt("2")).await.unwrap();
        assert_eq!(primary.calls(), 1);

        // Window over, still out of credit: one probe, then back out for
        // another full window.
        expire(&chain);
        let probe = chain.complete(ChatRequest::user_prompt("3")).await.unwrap();
        assert_eq!(probe.text, "from openai");
        assert_eq!(primary.calls(), 2);
        assert!(remaining_cooldown(&chain, 0) > Duration::from_secs(590));

        // Window over and topped up: the primary answers and its circuit closes.
        expire(&chain);
        let back = chain.complete(ChatRequest::user_prompt("4")).await.unwrap();
        assert_eq!(back.text, "from anthropic");
        assert_eq!(primary.calls(), 3);
        assert_eq!(fallback.calls(), 3);
        let health = chain.candidate_health();
        assert!(health[0].last_selected);
        assert!(health[0].circuit_open_until.is_none());
        assert!(health[0].circuit_reason.is_none());
    }

    #[test]
    fn a_quota_reset_hint_stretches_the_quota_cooldown_but_never_shortens_it() {
        let chain = FallbackLlmProvider::new(vec![Candidate::new(
            "primary",
            "m1",
            Arc::new(ScriptedLlm::ok("primary", "m1", "unused")),
        )])
        .with_quota_cooldown(Duration::from_secs(900));
        for (hint, expected) in [
            (None, 900),
            (Some(5), 900),
            (Some(2_400), 2_400),
            (Some(90_000), 3_600),
        ] {
            chain.record_error(
                0,
                &LlmError::Provider {
                    status: 429,
                    body: OPENAI_QUOTA_BODY.into(),
                    retry_after: hint.map(Duration::from_secs),
                },
            );
            let actual = remaining_cooldown(&chain, 0);
            assert!(
                actual > Duration::from_secs(expected - 2)
                    && actual <= Duration::from_secs(expected),
                "hint {hint:?} produced {actual:?}"
            );
        }
        // A configured window longer than an hour is honoured as-is.
        let long = FallbackLlmProvider::new(vec![Candidate::new(
            "primary",
            "m1",
            Arc::new(ScriptedLlm::ok("primary", "m1", "unused")),
        )])
        .with_quota_cooldown(Duration::from_secs(7_200));
        long.record_error(0, &quota(400, ANTHROPIC_CREDIT_BODY));
        assert!(remaining_cooldown(&long, 0) > Duration::from_secs(7_190));
    }

    #[tokio::test]
    async fn a_real_permanent_error_after_a_quota_failover_still_stops_the_chain() {
        let primary = Arc::new(ScriptedLlm::err(
            "anthropic",
            "claude",
            quota(400, ANTHROPIC_CREDIT_BODY),
        ));
        let fallback = Arc::new(ScriptedLlm::err(
            "openai",
            "gpt",
            quota(
                400,
                r#"{"error":{"message":"Invalid schema for response_format","type":"invalid_request_error","code":null}}"#,
            ),
        ));
        let spare = Arc::new(ScriptedLlm::ok("gemini", "flash", "unreachable"));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("anthropic", "claude", primary),
            Candidate::new("openai", "gpt", fallback.clone()),
            Candidate::new("gemini", "flash", spare.clone()),
        ]);
        let err = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .expect_err("a malformed request must not be retried elsewhere");
        assert_eq!(err.class(), "provider");
        assert_eq!(err.http_status(), Some(400));
        assert_eq!(fallback.calls(), 1);
        assert_eq!(spare.calls(), 0);
    }

    #[tokio::test]
    async fn a_generic_invalid_key_does_not_fail_over() {
        let primary = Arc::new(ScriptedLlm::err(
            "anthropic",
            "claude",
            quota(
                401,
                r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#,
            ),
        ));
        let fallback = Arc::new(ScriptedLlm::ok("openai", "gpt", "unreachable"));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("anthropic", "claude", primary),
            Candidate::new("openai", "gpt", fallback.clone()),
        ]);
        let err = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .expect_err("an invalid key is the operator's to fix");
        assert_eq!(err.http_status(), Some(401));
        assert_eq!(fallback.calls(), 0);
    }

    #[tokio::test]
    async fn every_candidate_out_of_quota_returns_a_clear_redacted_aggregate() {
        let primary = Arc::new(ScriptedLlm::err(
            "anthropic",
            "claude",
            LlmError::Provider {
                status: 400,
                body: ANTHROPIC_CREDIT_BODY.into(),
                retry_after: Some(Duration::from_secs(1200)),
            },
        ));
        let fallback = Arc::new(ScriptedLlm::err(
            "openai",
            "gpt",
            quota(429, OPENAI_QUOTA_BODY),
        ));
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("anthropic", "claude", primary.clone()),
            Candidate::new("openai", "gpt", fallback.clone()),
        ]);

        let err = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .expect_err("nothing is left to answer");
        let LlmError::FallbackQuotaExhausted {
            attempted,
            summary,
            retry_after,
            restart_retry_after,
        } = &err
        else {
            panic!("expected FallbackQuotaExhausted, got {err}");
        };
        assert_eq!(*attempted, 2);
        assert!(
            (DEFAULT_QUOTA_COOLDOWN - Duration::from_secs(1)..=DEFAULT_QUOTA_COOLDOWN)
                .contains(retry_after),
            "the first eligible candidate accounts for each provider's retry hint"
        );
        assert!(
            (Duration::from_secs(1199)..=Duration::from_secs(1200)).contains(restart_retry_after),
            "a restart deadline must cover the candidate with the longer retry hint"
        );
        assert!(
            summary.contains("anthropic/claude: quota-exhausted 400"),
            "{summary}"
        );
        assert!(
            summary.contains("openai/gpt: quota-exhausted 429"),
            "{summary}"
        );
        let rendered = err.to_string();
        assert!(!rendered.contains("credit balance"), "{rendered}");
        assert!(!rendered.contains("insufficient_quota"), "{rendered}");
        assert!(!err.is_transient());
        assert!(err.is_quota_exhausted());

        // While both windows are open nothing is sent, and the error still
        // says why instead of an empty summary.
        let err = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .expect_err("both circuits are open");
        assert_eq!(primary.calls(), 1);
        assert_eq!(fallback.calls(), 1);
        let LlmError::FallbackQuotaExhausted {
            attempted, summary, ..
        } = &err
        else {
            panic!("expected FallbackQuotaExhausted, got {err}");
        };
        assert_eq!(*attempted, 0);
        assert!(
            summary.contains("anthropic/claude: skipped (circuit open: quota-exhausted)"),
            "{summary}"
        );
        assert!(
            summary.contains("openai/gpt: skipped (circuit open: quota-exhausted)"),
            "{summary}"
        );
    }

    /// Collects what a subscriber writes so a test can assert on log lines.
    #[derive(Clone, Default)]
    struct CapturedLog(Arc<Mutex<Vec<u8>>>);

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

    fn info_subscriber(writer: CapturedLog) -> impl tracing::Subscriber + Send + Sync {
        tracing_subscriber::fmt()
            .with_writer(writer)
            .with_max_level(tracing::Level::INFO)
            .with_ansi(false)
            .finish()
    }

    /// Captures this thread's log lines. tracing-core caches each callsite's
    /// interest process-wide, so a parallel test reaching the same `warn!`
    /// with no subscriber can pin it to `never` and drop the line here. As in
    /// `ai-memory-mcp`'s `install_capture`, a second live `Dispatch` stops that
    /// and `rebuild_interest_cache()` heals a callsite already pinned. The
    /// companion must outlive the capture, so the caller holds it.
    fn capture_info_logs() -> (
        CapturedLog,
        tracing::subscriber::DefaultGuard,
        tracing::Dispatch,
    ) {
        let captured = CapturedLog::default();
        let companion = tracing::Dispatch::new(info_subscriber(CapturedLog::default()));
        let guard = tracing::subscriber::set_default(info_subscriber(captured.clone()));
        tracing::callsite::rebuild_interest_cache();
        (captured, guard, companion)
    }

    #[tokio::test]
    async fn a_transient_failure_logs_the_failing_candidate_without_its_body() {
        let (log, _guard, _companion) = capture_info_logs();
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new(
                "openai-compat",
                "gemini-3.8-flash",
                Arc::new(ScriptedLlm::err(
                    "openai-compat",
                    "gemini-3.8-flash",
                    LlmError::Capacity {
                        body: "quota body sk-secret-echo".into(),
                        retry_after_secs: 600,
                    },
                )),
            ),
            Candidate::new(
                "openai-compat",
                "gemini-3.6-flash",
                Arc::new(ScriptedLlm::ok("openai-compat", "gemini-3.6-flash", "ok")),
            ),
        ]);

        chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap();

        let text = log.text();
        let failure = text
            .lines()
            .find(|line| line.contains("skipping it until its cooldown ends"))
            .expect("the transient failure is logged");
        assert!(failure.contains("gemini-3.8-flash"), "{failure}");
        assert!(failure.contains("503"), "{failure}");
        assert!(failure.contains("cooldown_secs=600"), "{failure}");
        assert!(!text.contains("sk-secret-echo"), "the body leaked: {text}");
        assert!(
            text.lines()
                .any(|line| line.contains("now answering") && line.contains("gemini-3.6-flash")),
            "the switch to the fallback is logged: {text}"
        );
    }

    #[tokio::test]
    async fn a_quota_failover_logs_the_reason_and_cooldown_without_the_body() {
        let (log, _guard, _companion) = capture_info_logs();
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new(
                "anthropic",
                "claude-sonnet",
                Arc::new(ScriptedLlm::err(
                    "anthropic",
                    "claude-sonnet",
                    quota(400, ANTHROPIC_CREDIT_BODY),
                )),
            ),
            Candidate::new(
                "openai",
                "gpt-mini",
                Arc::new(ScriptedLlm::ok("openai", "gpt-mini", "ok")),
            ),
        ]);

        chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap();

        let text = log.text();
        let line = text
            .lines()
            .find(|line| line.contains("out of credit or quota"))
            .expect("the quota failover is logged");
        assert!(line.contains("claude-sonnet"), "{line}");
        assert!(line.contains("quota-exhausted"), "{line}");
        assert!(line.contains("cooldown_secs=900"), "{line}");
        assert!(!text.contains("credit balance"), "the body leaked: {text}");
    }

    #[tokio::test]
    async fn the_answering_candidate_is_logged_only_when_it_changes() {
        let (log, _guard, _companion) = capture_info_logs();
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new(
                "gemini",
                "primary",
                Arc::new(ScriptedLlm::err(
                    "gemini",
                    "primary",
                    LlmError::Capacity {
                        body: "overloaded".into(),
                        retry_after_secs: 1,
                    },
                )),
            ),
            Candidate::new(
                "gemini",
                "spare",
                Arc::new(ScriptedLlm::ok("gemini", "spare", "ok")),
            ),
        ]);

        // The primary's circuit stays open across these calls, so each one is
        // answered by the spare: one switch, then silence.
        for _ in 0..3 {
            chain
                .complete(ChatRequest::user_prompt("hi"))
                .await
                .unwrap();
        }
        assert_eq!(log.text().matches("now answering").count(), 1);

        // Control: a chain whose primary answers never logs a switch.
        let (quiet_log, _quiet_guard, _quiet_companion) = capture_info_logs();
        let healthy = FallbackLlmProvider::new(vec![Candidate::new(
            "gemini",
            "primary",
            Arc::new(ScriptedLlm::ok("gemini", "primary", "ok")),
        )]);
        healthy
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap();
        assert!(!quiet_log.text().contains("now answering"));
    }

    #[test]
    fn concurrent_transient_failures_log_only_the_circuit_transition() {
        let (log, _guard, _companion) = capture_info_logs();
        let chain = FallbackLlmProvider::new(vec![Candidate::new(
            "gemini",
            "primary",
            Arc::new(ScriptedLlm::ok("gemini", "primary", "unused")),
        )]);
        let failure = LlmError::Provider {
            status: 503,
            body: "must not leak".into(),
            retry_after: Some(Duration::from_secs(600)),
        };

        // Two requests can both reach the provider before the first failure
        // opens its circuit. The later result still refreshes health state,
        // but it must not repeat the outage warning.
        chain.record_error(0, &failure);
        chain.record_error(0, &failure);

        let text = log.text();
        assert_eq!(
            text.matches("skipping it until its cooldown ends").count(),
            1,
            "an already-open circuit repeated its warning: {text}"
        );
        assert!(!text.contains("must not leak"), "the body leaked: {text}");
    }

    /// Stream-capable fake: `establish` makes `complete_stream` fail before
    /// yielding; `deltas` are the stream items (either kind).
    struct StreamLlm {
        calls: AtomicUsize,
        establish: Mutex<Option<LlmError>>,
        deltas: Mutex<Vec<Result<String, LlmError>>>,
    }

    impl StreamLlm {
        fn new(establish: Option<LlmError>, deltas: Vec<Result<String, LlmError>>) -> Arc<Self> {
            Arc::new(Self {
                calls: AtomicUsize::new(0),
                establish: Mutex::new(establish),
                deltas: Mutex::new(deltas),
            })
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl LlmProvider for StreamLlm {
        fn name(&self) -> &'static str {
            "stream-llm"
        }

        fn model(&self) -> &str {
            "sl-1"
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
            if let Some(error) = self.establish.lock().unwrap().take() {
                return Err(error);
            }
            let deltas = std::mem::take(&mut *self.deltas.lock().unwrap());
            Ok(Box::pin(futures_util::stream::iter(deltas)))
        }
    }

    /// A failover-eligible failure: capacity means the request did not
    /// reach the model, so trying the next candidate cannot duplicate a
    /// generation (a plain 5xx would NOT fail over — see `should_fail_over`).
    fn transient_error() -> LlmError {
        LlmError::Capacity {
            body: "boom".into(),
            retry_after_secs: 0,
        }
    }

    async fn collect(mut stream: DeltaStream) -> (Vec<String>, Vec<LlmError>) {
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
    async fn complete_stream_fails_over_only_before_the_first_delta() {
        // Candidate 1 fails at establishment (transient): the chain moves on.
        let first = StreamLlm::new(Some(transient_error()), vec![]);
        let second = StreamLlm::new(None, vec![Ok("a".into()), Ok("b".into())]);
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("first", "m1", first.clone()),
            Candidate::new("second", "m2", second.clone()),
        ]);
        let (texts, errors) = collect(
            chain
                .complete_stream(ChatRequest::user_prompt("hi"))
                .await
                .expect("chain falls over to the second candidate"),
        )
        .await;
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(texts, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(first.call_count(), 1);
        assert_eq!(second.call_count(), 1);
    }

    #[tokio::test]
    async fn complete_stream_does_not_fail_over_after_the_first_delta() {
        // Candidate 1 produced text, then errored mid-stream: the caller
        // keeps the text and sees the error; candidate 2 is never tried.
        let first = StreamLlm::new(None, vec![Ok("first".into()), Err(transient_error())]);
        let second = StreamLlm::new(None, vec![Ok("never".into())]);
        let chain = FallbackLlmProvider::new(vec![
            Candidate::new("first", "m1", first.clone()),
            Candidate::new("second", "m2", second.clone()),
        ]);
        let (texts, errors) = collect(
            chain
                .complete_stream(ChatRequest::user_prompt("hi"))
                .await
                .expect("stream establishes"),
        )
        .await;
        assert_eq!(texts, vec!["first".to_string()]);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(first.call_count(), 1);
        assert_eq!(second.call_count(), 0, "no failover after a delta");
    }

    /// A chain over HTTP: each entry is a server and the model asked of it.
    fn http_chain(candidates: &[(String, &'static str)]) -> FallbackLlmProvider {
        FallbackLlmProvider::new(
            candidates
                .iter()
                .map(|(url, model)| {
                    let provider = crate::OpenAiCompatProvider::new(url.clone(), None, *model)
                        .unwrap()
                        .with_timeout_secs(5);
                    Candidate::new("openai-compat", *model, Arc::new(provider))
                })
                .collect(),
        )
    }

    async fn answering(response: wiremock::ResponseTemplate) -> wiremock::MockServer {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("POST"))
            .respond_with(response)
            .mount(&server)
            .await;
        server
    }

    fn no_backend(status: u16) -> wiremock::ResponseTemplate {
        wiremock::ResponseTemplate::new(status)
            .insert_header("Retry-After", "5")
            .set_body_json(serde_json::json!({
                "error": {"type": "llm_unavailable", "message": "no backend is ready"}
            }))
    }

    fn json_answer() -> wiremock::ResponseTemplate {
        wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "model": "reserve",
            "choices": [{
                "message": {"role": "assistant", "content": "{\"ok\":true}"},
                "finish_reason": "stop"
            }]
        }))
    }

    async fn bodies(server: &wiremock::MockServer) -> Vec<serde_json::Value> {
        let requests = server.received_requests().await.unwrap();
        requests
            .iter()
            .map(|request| request.body_json().unwrap())
            .collect()
    }

    /// The call that finds the primary without a backend is the one the
    /// reserve answers, behind the admission guard and without its wait.
    #[tokio::test]
    async fn the_request_that_finds_no_backend_goes_to_the_reserve_at_once() {
        let primary = answering(no_backend(503)).await;
        let reserve = answering(json_answer()).await;
        let chain = Arc::new(http_chain(&[
            (primary.uri(), "primary"),
            (reserve.uri(), "reserve"),
        ]));
        let admitted = crate::AdmittedLlmProvider::new(chain.clone(), None, None).unwrap();
        let schema = serde_json::json!({"type": "object", "properties": {}});
        let ask = || {
            admitted
                .complete_structured_raw(ChatRequest::user_prompt("the question"), schema.clone())
        };
        let started = Instant::now();
        assert_eq!(ask().await.unwrap(), serde_json::json!({"ok": true}));
        assert!(started.elapsed() < Duration::from_secs(10));

        let (mut refused, mut served) = (bodies(&primary).await, bodies(&reserve).await);
        assert_eq!((refused.len(), served.len()), (1, 1));
        assert_eq!(refused[0]["model"], "primary");
        assert_eq!(served[0]["model"], "reserve");
        for body in refused.iter_mut().chain(&mut served) {
            body.as_object_mut().unwrap().remove("model");
        }
        assert!(refused[0].to_string().contains("the question"));
        assert_eq!(refused, served, "the same request, for another model");

        // The circuit opened: the next call does not ask the primary.
        let health = chain.candidate_health();
        assert!(health[0].circuit_open_until.is_some());
        assert_eq!(health[0].circuit_reason.as_deref(), Some("transient"));
        ask().await.unwrap();
        assert_eq!(bodies(&primary).await.len(), 1);
        assert_eq!(bodies(&reserve).await.len(), 2);
    }

    /// A 502 may have reached the model, whatever its body says.
    #[tokio::test]
    async fn a_502_with_the_same_body_never_reaches_the_reserve() {
        let primary = answering(no_backend(502)).await;
        let reserve = answering(json_answer()).await;
        let chain = http_chain(&[(primary.uri(), "primary"), (reserve.uri(), "reserve")]);
        let error = chain
            .complete(ChatRequest::user_prompt("hi"))
            .await
            .unwrap_err();
        assert_eq!(error.http_status(), Some(502));
        assert!(bodies(&reserve).await.is_empty());
    }

    /// An exhausted chain is an outage of the provider while a 503 takes part
    /// in it, asked now or skipped by the circuit that 503 opened.
    #[tokio::test]
    async fn an_exhausted_chain_says_whether_a_503_took_part() {
        let first = answering(no_backend(503)).await;
        let second = answering(no_backend(503)).await;
        let no_credit = answering(wiremock::ResponseTemplate::new(402)).await;
        let refusing = || "http://127.0.0.1:0/v1".to_owned();
        for (chain, unavailable) in [
            (vec![(first.uri(), "a"), (second.uri(), "b")], true),
            (vec![(first.uri(), "a"), (refusing(), "b")], true),
            (vec![(refusing(), "a"), (first.uri(), "b")], true),
            (vec![(first.uri(), "a"), (no_credit.uri(), "b")], true),
            (vec![(refusing(), "a"), (no_credit.uri(), "b")], false),
        ] {
            let provider = http_chain(&chain);
            for asked in [2, 0] {
                let error = provider
                    .complete(ChatRequest::user_prompt("hi"))
                    .await
                    .unwrap_err();
                assert!(
                    matches!(error, LlmError::AllCandidatesFailed { attempted, .. } if attempted == asked),
                    "{chain:?}: {error:?}"
                );
                assert_eq!(
                    error.is_provider_unavailable(),
                    unavailable,
                    "{chain:?} {asked}"
                );
                assert!(!error.is_fast_retryable(), "{chain:?}");
            }
        }
    }

    /// One call through each of the four chain methods: the error it ended
    /// with, if any, and whether an earlier candidate was noted as out.
    async fn four_calls(chain: &FallbackLlmProvider) -> Vec<(Option<LlmError>, bool)> {
        use futures_util::StreamExt;
        let ask = || ChatRequest::user_prompt("hi");
        let schema = serde_json::json!({"type": "object", "properties": {}});
        let id = LlmOperationId::new;
        let plain = crate::noting_earlier_outage(chain.complete(ask())).await;
        let with_id =
            crate::noting_earlier_outage(chain.complete_with_operation_id(ask(), id())).await;
        let structured =
            crate::noting_earlier_outage(chain.complete_structured_raw(ask(), schema)).await;
        let streamed = crate::noting_earlier_outage(async {
            let mut stream = chain.complete_stream(ask()).await?;
            stream.next().await.transpose()
        })
        .await;
        vec![
            (plain.0.err(), plain.1),
            (with_id.0.err(), with_id.1),
            (structured.0.err(), structured.1),
            (streamed.0.err(), streamed.1),
        ]
    }

    /// What a reserve may answer that stops the chain, over HTTP.
    fn own_failures() -> Vec<(&'static str, wiremock::ResponseTemplate)> {
        let completion = |content: &str, finish: &str| {
            wiremock::ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "model": "reserve",
                "choices": [{
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish
                }]
            }))
        };
        let refusal = |status| {
            wiremock::ResponseTemplate::new(status)
                .set_body_json(serde_json::json!({"error": {"message": "the reserve's text"}}))
        };
        vec![
            ("400", refusal(400)),
            ("401", refusal(401)),
            ("502", refusal(502)),
            (
                "timeout",
                completion("{}", "stop").set_delay(Duration::from_secs(30)),
            ),
            ("truncated", completion("{\"ok\":", "length")),
            ("invalid json", completion("not json at all", "stop")),
        ]
    }

    /// A reserve that fails on its own ends the call with its own error, told
    /// apart only by the note that the primary was out, whether the primary
    /// refused this call or was skipped by the circuit its 503 opened.
    #[tokio::test]
    async fn a_reserve_failure_keeps_its_error_and_notes_the_primary_out() {
        for (name, answer) in own_failures() {
            let primary = answering(no_backend(503)).await;
            let reserve = answering(answer).await;
            let build = |url: String, model| {
                let provider = crate::OpenAiCompatProvider::new(url, None, model)
                    .unwrap()
                    .with_timeout_secs(1);
                Candidate::new("openai-compat", model, Arc::new(provider))
            };
            let chain = FallbackLlmProvider::new(vec![
                build(primary.uri(), "primary"),
                build(reserve.uri(), "reserve"),
            ]);
            let alone = FallbackLlmProvider::new(vec![build(reserve.uri(), "reserve")]);
            let (chained, direct) = tokio::join!(four_calls(&chain), four_calls(&alone));
            // Only a structured call reads the text as JSON or needs it whole.
            let structured_only = matches!(name, "truncated" | "invalid json");
            assert!(chained[2].0.is_some(), "{name}");
            for (path, (chained, direct)) in chained.iter().zip(&direct).enumerate() {
                let Some(error) = &chained.0 else {
                    assert!(structured_only && path != 2, "{name}/{path} must fail");
                    continue;
                };
                let expected = direct.0.as_ref().expect("the reserve alone fails too");
                assert_eq!(error.class(), expected.class(), "{name}/{path}");
                assert_eq!(error.http_status(), expected.http_status(), "{name}/{path}");
                assert_eq!(error.to_string(), expected.to_string(), "{name}/{path}");
                assert_eq!(
                    std::mem::discriminant(error),
                    std::mem::discriminant(expected),
                    "{name}/{path}"
                );
                assert!(!error.is_provider_unavailable(), "{name}/{path}");
                assert!(!error.should_fail_over(), "{name}/{path}");
                assert!(chained.1, "{name}/{path}: the primary was out");
                assert!(!direct.1, "{name}/{path}: nothing came before it");
            }
            assert_eq!(bodies(&primary).await.len(), 1, "then its circuit is open");
        }
    }

    /// Every method notes the primary's own 503, not only the circuit it opens.
    #[tokio::test]
    async fn each_method_notes_the_503_it_was_answered() {
        for method in 0..4 {
            let refusing = LlmError::Provider {
                status: 400,
                body: "too long".into(),
                retry_after: None,
            };
            let out = LlmError::Capacity {
                body: String::new(),
                retry_after_secs: 1,
            };
            let chain = FallbackLlmProvider::new(vec![
                Candidate::new("a", "m", Arc::new(ScriptedLlm::err("a", "m", out))),
                Candidate::new("b", "m", Arc::new(ScriptedLlm::err("b", "m", refusing))),
            ]);
            let ask = ChatRequest::user_prompt("hi");
            let (error, noted) = crate::noting_earlier_outage(async {
                match method {
                    0 => chain.complete(ask).await.err(),
                    1 => chain
                        .complete_with_operation_id(ask, LlmOperationId::new())
                        .await
                        .err(),
                    2 => chain
                        .complete_structured_raw(ask, serde_json::json!({}))
                        .await
                        .err(),
                    _ => chain.complete_stream(ask).await.err(),
                }
            })
            .await;
            assert_eq!(error.unwrap().http_status(), Some(400));
            assert!(noted, "method {method}");
        }
    }

    /// Only a 503 is an outage of the route, and the note is of the last call.
    #[tokio::test]
    async fn the_note_is_only_for_a_503_before_the_last_call() {
        let failing = |status| {
            let error = LlmError::Provider {
                status,
                body: String::new(),
                retry_after: None,
            };
            Candidate::new("b", "m", Arc::new(ScriptedLlm::err("b", "m", error)))
        };
        let no_credit = FallbackLlmProvider::new(vec![failing(402), failing(400)]);
        let out = LlmError::Capacity {
            body: String::new(),
            retry_after_secs: 1,
        };
        let primary_out = FallbackLlmProvider::new(vec![
            Candidate::new("a", "m", Arc::new(ScriptedLlm::err("a", "m", out))),
            failing(400),
        ]);
        let ask = || ChatRequest::user_prompt("hi");
        let noted = |first, second| {
            crate::noting_earlier_outage(async move {
                let _: (&FallbackLlmProvider, &FallbackLlmProvider) = (first, second);
                first.complete(ask()).await.unwrap_err();
                second.complete(ask()).await.unwrap_err();
            })
        };
        assert!(!noted(&primary_out, &no_credit).await.1);
        assert!(noted(&no_credit, &primary_out).await.1);

        // Two callers at once: each keeps its own note, and one that asked for
        // none disturbs nobody.
        let (out, credit, _) = tokio::join!(
            noted(&no_credit, &primary_out),
            noted(&primary_out, &no_credit),
            primary_out.complete(ask()),
        );
        assert!(out.1 && !credit.1);
    }
}
