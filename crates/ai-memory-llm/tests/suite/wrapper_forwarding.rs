//! Every provider wrapper hands every method of [`LlmProvider`] to the
//! provider it wraps. The trait's defaults are silent (no images, no lane, one
//! delta, no usage), so a forgotten method compiles and only loses a feature.

use std::sync::{Arc, Mutex};

use ai_memory_llm::temperature::TemperatureOverride;
use ai_memory_llm::{
    AdmittedLlmProvider, Candidate, CandidateHealth, ChatRequest, ChatResponse, DeltaStream,
    FallbackLlmProvider, LlmOperationId, LlmProvider, LlmResult, LlmSchedulerConfig,
    LlmSlotScheduler, ProviderHealth, ScheduledLlmProvider, StructuredResponse, Usage,
};
use async_trait::async_trait;
use futures_util::StreamExt as _;
use serde_json::{Value, json};

const USAGE: Usage = Usage {
    input_tokens: 7,
    output_tokens: 3,
};

/// One received call: the method, the operation id and the temperature.
type Call = (&'static str, Option<LlmOperationId>, Option<f32>);

/// Answers each method in a way its default would not.
struct Inner {
    calls: Arc<Mutex<Vec<Call>>>,
    lane: bool,
}

impl Inner {
    fn note(&self, method: &'static str, id: Option<LlmOperationId>, request: &ChatRequest) {
        self.calls
            .lock()
            .unwrap()
            .push((method, id, request.temperature));
    }

    fn reply(&self) -> LlmResult<ChatResponse> {
        Ok(ChatResponse {
            text: if self.lane { "lane" } else { "main" }.into(),
            usage: Some(USAGE),
            model: "inner-model".into(),
        })
    }
}

#[async_trait]
impl LlmProvider for Inner {
    fn name(&self) -> &'static str {
        "inner"
    }

    fn model(&self) -> &str {
        "inner-model"
    }

    fn supports_images(&self) -> bool {
        true
    }

    async fn complete(&self, request: ChatRequest) -> LlmResult<ChatResponse> {
        self.note("complete", None, &request);
        self.reply()
    }

    async fn complete_with_operation_id(
        &self,
        request: ChatRequest,
        id: LlmOperationId,
    ) -> LlmResult<ChatResponse> {
        self.note("complete", Some(id), &request);
        self.reply()
    }

    async fn complete_structured_raw(
        &self,
        request: ChatRequest,
        _schema: Value,
    ) -> LlmResult<Value> {
        self.note("structured", None, &request);
        Ok(json!({"ok": true}))
    }

    async fn complete_structured_raw_with_operation_id(
        &self,
        request: ChatRequest,
        _schema: Value,
        id: LlmOperationId,
    ) -> LlmResult<Value> {
        self.note("structured", Some(id), &request);
        Ok(json!({"ok": true}))
    }

    async fn complete_structured_with_usage(
        &self,
        request: ChatRequest,
        _schema: Value,
        id: Option<LlmOperationId>,
    ) -> LlmResult<StructuredResponse> {
        self.note("structured", id, &request);
        Ok(StructuredResponse {
            value: json!({"ok": true}),
            usage: Some(USAGE),
        })
    }

    fn candidate_health(&self) -> Vec<CandidateHealth> {
        vec![CandidateHealth {
            provider: "inner".into(),
            model: "inner-model".into(),
            last_selected: true,
            last_success_at: None,
            last_error_at: None,
            last_error_status: None,
            last_error_class: None,
            circuit_open_until: None,
            circuit_reason: None,
        }]
    }

    fn interactive(&self) -> Option<Arc<dyn LlmProvider>> {
        (!self.lane).then(|| {
            Arc::new(Self {
                calls: self.calls.clone(),
                lane: true,
            }) as Arc<dyn LlmProvider>
        })
    }

    fn shared_in_flight_limit(&self) -> Option<usize> {
        Some(5)
    }

    async fn complete_stream(&self, request: ChatRequest) -> LlmResult<DeltaStream> {
        self.note("stream", None, &request);
        let first = if self.lane { "lane" } else { "main" };
        Ok(Box::pin(futures_util::stream::iter([
            Ok(first.to_owned()),
            Ok("second".to_owned()),
        ])))
    }
}

type Wrap = fn(Arc<dyn LlmProvider>) -> Arc<dyn LlmProvider>;

/// The wrapper, its struct, its source, and the methods it answers by itself.
fn wrappers() -> [(&'static str, &'static str, Wrap, &'static [&'static str]); 5] {
    [
        (
            "ScheduledLlmProvider",
            include_str!("../../src/scheduler.rs"),
            |inner| {
                let scheduler = LlmSlotScheduler::new(LlmSchedulerConfig::default());
                Arc::new(ScheduledLlmProvider::new(inner, scheduler))
            },
            &[],
        ),
        (
            "HealthRecordingLlmProvider",
            include_str!("../../src/health.rs"),
            |inner| ProviderHealth::default().wrap_llm_provider(inner, "inner", "m", None),
            &[],
        ),
        (
            "TemperatureOverride",
            include_str!("../../src/temperature.rs"),
            |inner| Arc::new(TemperatureOverride::new(inner, 1.0)),
            &[],
        ),
        // Admission is where the lanes and their limit come from.
        (
            "AdmittedLlmProvider",
            include_str!("../../src/admission.rs"),
            |inner| {
                let admitted = AdmittedLlmProvider::new(inner, None, None).unwrap();
                Arc::new(admitted.with_interactive_lane(1))
            },
            &["interactive", "shared_in_flight_limit"],
        ),
        // A chain reports its own candidates, and its candidates sit below
        // admission, so there is no lane to forward.
        (
            "FallbackLlmProvider",
            include_str!("../../src/fallback.rs"),
            |inner| {
                let candidate = Candidate::new("inner", "inner-model", inner);
                Arc::new(FallbackLlmProvider::new(vec![candidate]))
            },
            &["candidate_health", "interactive", "shared_in_flight_limit"],
        ),
    ]
}

async fn deltas(provider: &dyn LlmProvider) -> Vec<String> {
    let stream = provider
        .complete_stream(ChatRequest::user_prompt("q"))
        .await
        .unwrap();
    stream.map(Result::unwrap).collect().await
}

#[tokio::test]
async fn every_wrapper_forwards_every_method() {
    for (label, _, wrap, own) in wrappers() {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let provider = wrap(Arc::new(Inner {
            calls: calls.clone(),
            lane: false,
        }));
        let last = || calls.lock().unwrap().last().cloned().unwrap();
        let ask = || ChatRequest::user_prompt("q");
        let schema = || json!({"type": "object"});

        assert_eq!(provider.name(), "inner", "{label}");
        assert_eq!(provider.model(), "inner-model", "{label}");
        assert!(provider.supports_images(), "{label}: supports_images");

        assert_eq!(provider.complete(ask()).await.unwrap().text, "main");
        assert_eq!(last().0, "complete", "{label}");
        let id = LlmOperationId::new();
        provider
            .complete_with_operation_id(ask(), id.clone())
            .await
            .unwrap();
        assert_eq!(last().1.as_ref(), Some(&id), "{label}: complete id");

        provider
            .complete_structured_raw(ask(), schema())
            .await
            .unwrap();
        assert_eq!(last().0, "structured", "{label}");
        let id = LlmOperationId::new();
        provider
            .complete_structured_raw_with_operation_id(ask(), schema(), id.clone())
            .await
            .unwrap();
        assert_eq!(last().1.as_ref(), Some(&id), "{label}: structured id");
        let id = LlmOperationId::new();
        let structured = provider
            .complete_structured_with_usage(ask(), schema(), Some(id.clone()))
            .await
            .unwrap();
        assert_eq!(last().1.as_ref(), Some(&id), "{label}: usage id");
        let usage = structured.usage.map(|usage| usage.input_tokens);
        assert_eq!(usage, Some(USAGE.input_tokens), "{label}: usage");

        assert_eq!(
            deltas(provider.as_ref()).await,
            ["main", "second"],
            "{label}: complete_stream"
        );
        assert_eq!(last().0, "stream", "{label}");

        let health = provider.candidate_health();
        assert_eq!(health.len(), 1, "{label}: candidate_health");
        if !own.contains(&"candidate_health") {
            assert!(health[0].last_selected, "{label}: candidate_health");
        }
        if !own.contains(&"interactive") {
            let lane = provider.interactive().expect(label);
            assert_eq!(deltas(lane.as_ref()).await[0], "lane", "{label}: lane");
            assert!(lane.supports_images(), "{label}: lane images");
        }
        if !own.contains(&"shared_in_flight_limit") {
            assert_eq!(provider.shared_in_flight_limit(), Some(5), "{label}");
        }
        if label == "TemperatureOverride" {
            assert!(
                calls.lock().unwrap().iter().all(|call| call.2 == Some(1.0)),
                "a method kept the workload's temperature"
            );
        }
    }
}

/// A method added to the trait later must be added to every wrapper, or
/// listed there as one the wrapper answers itself.
#[test]
fn every_wrapper_declares_every_method_of_the_trait() {
    fn methods(block: &str) -> Vec<&str> {
        block
            .lines()
            .filter_map(|line| {
                let line = line.strip_prefix("    ")?;
                let line = line.strip_prefix("async ").unwrap_or(line);
                line.strip_prefix("fn ")?.split('(').next()
            })
            .collect()
    }
    fn block<'a>(source: &'a str, head: &str) -> &'a str {
        let start = source.find(head).expect(head);
        let body = &source[start..];
        &body[..body.find("\n}").expect("the block ends")]
    }

    let provider = include_str!("../../src/provider.rs").replace("\r\n", "\n");
    let declared = methods(block(&provider, "pub trait LlmProvider"));
    assert!(declared.contains(&"complete_stream") && declared.contains(&"name"));
    for (label, source, _, own) in wrappers() {
        let source = source.replace("\r\n", "\n");
        let present = methods(block(&source, &format!("impl LlmProvider for {label}")));
        for method in &declared {
            assert!(
                present.contains(method) || own.contains(method),
                "{label} does not forward {method}"
            );
        }
    }
}

/// A provider whose every structured answer is cut.
struct Cut;

#[async_trait]
impl LlmProvider for Cut {
    fn name(&self) -> &'static str {
        "cut"
    }

    fn model(&self) -> &str {
        "cut-model"
    }

    async fn complete(&self, _request: ChatRequest) -> LlmResult<ChatResponse> {
        self.complete_structured_raw(ChatRequest::user_prompt(""), json!({}))
            .await
            .map(|_| unreachable!("always cut"))
    }

    async fn complete_structured_raw(
        &self,
        _request: ChatRequest,
        _schema: Value,
    ) -> LlmResult<Value> {
        ai_memory_llm::keep_cut_text("half an ans");
        Err(ai_memory_llm::LlmError::TruncatedResponse {
            model: "cut-model".into(),
            completion_tokens: None,
        })
    }
}

/// No wrapper runs the call in another task, where the text of a cut answer
/// would be lost.
#[tokio::test]
async fn every_wrapper_lets_the_text_of_a_cut_answer_through() {
    for (name, _, wrap, _) in wrappers() {
        let provider = wrap(Arc::new(Cut));
        let request = ChatRequest::user_prompt("json");
        let call = provider.complete_structured_raw(request, json!({"type": "object"}));
        let (result, written) = ai_memory_llm::keeping_cut_text(call).await;
        assert_eq!(result.unwrap_err().class(), "truncated-response", "{name}");
        let written = written.unwrap_or_else(|| panic!("{name} lost the text"));
        assert_eq!(written.as_str(), "half an ans", "{name}");
    }
}
