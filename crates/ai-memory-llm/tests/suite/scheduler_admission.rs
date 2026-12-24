//! The slot scheduler over the admission guard and a fallback chain, stacked
//! as `serve` stacks them: no more calls in flight than configured, and an
//! assistant's call never waits for the queue of summaries.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use ai_memory_llm::{
    AdmissionWaitMeter, AdmittedLlmProvider, Candidate, ChatImage, ChatMessage, ChatRequest,
    ChatResponse, DeltaStream, FallbackLlmProvider, ImageMediaType, LlmError, LlmOperationId,
    LlmProvider, LlmProviders, LlmResult, LlmSchedulerConfig, LlmSlotScheduler, LlmSubject,
    LlmWorkload, ProviderHealth, interactive_lane,
};
use async_trait::async_trait;
use futures_util::StreamExt as _;
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;

const SOON: Duration = Duration::from_secs(5);
/// Long enough for a call that is wrongly let through to reach the provider.
const NEVER: Duration = Duration::from_millis(50);

/// Calls in flight across every provider of one test.
#[derive(Default)]
struct Traffic {
    active: AtomicUsize,
    peak: AtomicUsize,
    order: Mutex<Vec<String>>,
}

struct InFlight(Arc<Traffic>);

impl InFlight {
    fn enter(traffic: &Arc<Traffic>, prompt: &str) -> Self {
        traffic.order.lock().unwrap().push(prompt.to_owned());
        let active = traffic.active.fetch_add(1, Ordering::SeqCst) + 1;
        traffic.peak.fetch_max(active, Ordering::SeqCst);
        Self(traffic.clone())
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Holds each call until the test hands it a turn.
struct Held {
    traffic: Arc<Traffic>,
    turns: Semaphore,
    refuses: bool,
}

impl Held {
    async fn run(&self, request: &ChatRequest) -> LlmResult<String> {
        let prompt = request.messages[0].content.clone();
        let _call = InFlight::enter(&self.traffic, &prompt);
        self.turns.acquire().await.unwrap().forget();
        if self.refuses {
            return Err(LlmError::Capacity {
                body: "full".into(),
                retry_after_secs: 1,
            });
        }
        Ok(prompt)
    }
}

#[async_trait]
impl LlmProvider for Held {
    fn name(&self) -> &'static str {
        "held"
    }

    fn model(&self) -> &str {
        "m"
    }

    async fn complete(&self, request: ChatRequest) -> LlmResult<ChatResponse> {
        Ok(ChatResponse {
            text: self.run(&request).await?,
            usage: None,
            model: "m".into(),
        })
    }

    async fn complete_structured_raw(&self, request: ChatRequest, _: Value) -> LlmResult<Value> {
        Ok(json!({"text": self.run(&request).await?}))
    }

    /// One delta, then silence: the call stays in flight until it is dropped.
    async fn complete_stream(&self, request: ChatRequest) -> LlmResult<DeltaStream> {
        let text = self.run(&request).await?;
        let call = InFlight::enter(&self.traffic, "streaming");
        let first = futures_util::stream::iter([Ok(text)]);
        let silent = futures_util::stream::once(async move {
            let _call = call;
            std::future::pending::<LlmResult<String>>().await
        });
        Ok(Box::pin(first.chain(silent)))
    }
}

struct Stack {
    traffic: Arc<Traffic>,
    provider: Arc<Held>,
    scheduler: LlmSlotScheduler,
    llm: Arc<dyn LlmProvider>,
}

/// What `serve` builds: slots over health over admission over the chain.
fn stack_over(
    traffic: Arc<Traffic>,
    provider: Arc<Held>,
    chain: Arc<dyn LlmProvider>,
    slots: usize,
    lane: usize,
) -> Stack {
    let admitted = AdmittedLlmProvider::new(chain, None, None)
        .unwrap()
        .with_interactive_lane(lane);
    let scheduler = LlmSlotScheduler::new(LlmSchedulerConfig {
        max_concurrent: slots,
        max_background_per_project: 2,
    });
    let providers = ProviderHealth::default().wrap_llm_providers_scheduled(
        LlmProviders {
            default: Some(Arc::new(admitted)),
            ..LlmProviders::default()
        },
        None,
        scheduler.clone(),
    );
    Stack {
        traffic,
        provider,
        scheduler,
        llm: providers.default.unwrap(),
    }
}

fn held(traffic: &Arc<Traffic>, turns: usize, refuses: bool) -> Arc<Held> {
    Arc::new(Held {
        traffic: traffic.clone(),
        turns: Semaphore::new(turns),
        refuses,
    })
}

fn stack(slots: usize, lane: usize) -> Stack {
    let traffic = Arc::new(Traffic::default());
    let provider = held(&traffic, 0, false);
    stack_over(traffic, provider.clone(), provider, slots, lane)
}

impl Stack {
    fn call(&self, workload: LlmWorkload, prompt: &str) -> JoinHandle<LlmResult<ChatResponse>> {
        let llm = self.llm.clone();
        let id = LlmOperationId::for_workload(workload).with_subject(LlmSubject {
            workspace: Some("w".into()),
            // A project each: the per-project ceiling holds none of them back.
            project: Some(prompt.into()),
            user: None,
        });
        let request = ChatRequest::user_prompt(prompt);
        tokio::spawn(async move { llm.complete_with_operation_id(request, id).await })
    }

    fn turn(&self, prompt: &str) -> JoinHandle<LlmResult<DeltaStream>> {
        let llm = interactive_lane(&self.llm);
        let request = ChatRequest::user_prompt(prompt);
        tokio::spawn(async move { llm.complete_stream(request).await })
    }

    async fn started(&self, prompt: &str) {
        let wait = async {
            while !self
                .traffic
                .order
                .lock()
                .unwrap()
                .iter()
                .any(|p| p == prompt)
            {
                tokio::task::yield_now().await;
            }
        };
        tokio::time::timeout(SOON, wait)
            .await
            .unwrap_or_else(|_| panic!("{prompt} never reached the provider"));
    }

    async fn queued(&self, foreground: usize, background: usize) {
        let wait = async {
            loop {
                let now = self.scheduler.snapshot();
                if (now.waiting_foreground, now.waiting_background) == (foreground, background) {
                    break;
                }
                tokio::task::yield_now().await;
            }
        };
        tokio::time::timeout(SOON, wait)
            .await
            .unwrap_or_else(|_| panic!("queues: {:?}", self.scheduler.snapshot()));
    }
}

/// One summary runs; the other summaries and the reranks queue for the single
/// background admission. None of them may hold a slot meanwhile, nor take the
/// one an assistant's call gives back.
#[rstest::rstest]
#[case::summaries(0)]
#[case::summaries_and_reranks(3)]
#[tokio::test]
async fn assistant_calls_start_at_once_whatever_waits_for_the_background_admission(
    #[case] reranks: usize,
) {
    let stack = stack(4, 3);
    let mut calls = vec![stack.call(LlmWorkload::Consolidation, "summary")];
    stack.started("summary").await;
    for n in 0..5 {
        calls.push(stack.call(LlmWorkload::Consolidation, &format!("queued {n}")));
    }
    for n in 0..reranks {
        calls.push(stack.call(LlmWorkload::Rerank, &format!("rerank {n}")));
    }
    stack.queued(reranks, 5).await;

    for prompt in ["left a", "left b", "left c"] {
        let turn = stack.turn(prompt);
        stack.started(prompt).await;
        turn.abort();
        assert!(turn.await.is_err_and(|error| error.is_cancelled()));
    }
    let turns = ["turn a", "turn b", "turn c"].map(|prompt| stack.turn(prompt));
    for prompt in ["turn a", "turn b", "turn c"] {
        stack.started(prompt).await;
    }
    assert_eq!(stack.traffic.active.load(Ordering::SeqCst), 4);

    stack.provider.turns.add_permits(100);
    for turn in turns {
        drop(turn.await.unwrap().unwrap());
    }
    for call in calls {
        tokio::time::timeout(SOON, call)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
    assert!(stack.traffic.peak.load(Ordering::SeqCst) <= 4);
}

/// `llm_interactive_max_in_flight = 0`: one call at a time, but the person's
/// call is the next one, ahead of every queued summary.
#[tokio::test]
async fn without_a_lane_the_assistant_is_next_after_the_running_call() {
    let stack = stack(4, 0);
    let mut calls = vec![stack.call(LlmWorkload::Consolidation, "summary")];
    stack.started("summary").await;
    for n in 0..3 {
        calls.push(stack.call(LlmWorkload::Consolidation, &format!("queued {n}")));
    }
    stack.queued(0, 3).await;
    let turn = stack.turn("turn");
    stack.queued(1, 3).await;

    stack.provider.turns.add_permits(1);
    stack.started("turn").await;
    assert_eq!(*stack.traffic.order.lock().unwrap(), ["summary", "turn"]);
    assert_eq!(stack.traffic.peak.load(Ordering::SeqCst), 1);

    stack.provider.turns.add_permits(100);
    drop(turn.await.unwrap().unwrap());
    for call in calls {
        call.await.unwrap().unwrap();
    }
}

/// Two slots: summaries, assistant streams and the reserve that answers for a
/// full primary never add up to a third call.
#[tokio::test]
async fn two_slots_never_carry_a_third_call_the_reserve_included() {
    let traffic = Arc::new(Traffic::default());
    let primary = held(&traffic, 100, true);
    let reserve = held(&traffic, 0, false);
    let chain = FallbackLlmProvider::new(vec![
        Candidate::new("held", "primary", primary),
        Candidate::new("held", "reserve", reserve.clone()),
    ]);
    let stack = stack_over(traffic, reserve, Arc::new(chain), 2, 4);

    let calls: Vec<_> = (0..4)
        .map(|n| stack.call(LlmWorkload::Consolidation, &format!("summary {n}")))
        .collect();
    let turns: Vec<_> = (0..4).map(|n| stack.turn(&format!("turn {n}"))).collect();
    stack.queued(3, 3).await;
    tokio::time::sleep(NEVER).await;
    assert_eq!(stack.traffic.active.load(Ordering::SeqCst), 2);

    stack.provider.turns.add_permits(100);
    for turn in turns {
        let mut stream = tokio::time::timeout(SOON, turn)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(stream.next().await.unwrap().is_ok());
        assert!(stack.traffic.active.load(Ordering::SeqCst) <= 2);
    }
    for call in calls {
        tokio::time::timeout(SOON, call)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
    assert_eq!(stack.traffic.peak.load(Ordering::SeqCst), 2);
    assert_eq!(stack.traffic.active.load(Ordering::SeqCst), 0);
}

/// An open stream keeps its slot; an abandoned one gives it back.
#[tokio::test]
async fn an_abandoned_stream_returns_its_slot() {
    let stack = stack(1, 1);
    stack.provider.turns.add_permits(100);
    let mut stream = stack.turn("turn").await.unwrap().unwrap();
    assert_eq!(stream.next().await.unwrap().unwrap(), "turn");
    assert_eq!(stack.scheduler.snapshot().in_flight_foreground, 1);

    let summary = stack.call(LlmWorkload::Consolidation, "summary");
    stack.queued(0, 1).await;
    tokio::time::sleep(NEVER).await;
    assert!(!summary.is_finished());

    drop(stream);
    assert_eq!(stack.scheduler.snapshot().in_flight_foreground, 0);
    tokio::time::timeout(SOON, summary)
        .await
        .expect("the slot came back")
        .unwrap()
        .unwrap();
}

/// The assistant reports its wait for a slot apart from the model's time.
#[tokio::test]
async fn the_wait_for_a_slot_counts_on_the_admission_meter() {
    let stack = stack(1, 1);
    let summary = stack.call(LlmWorkload::Consolidation, "summary");
    stack.started("summary").await;
    let meter = AdmissionWaitMeter::default();
    let llm = interactive_lane(&stack.llm);
    let measured = meter.clone();
    let turn = tokio::spawn(async move {
        let request = ChatRequest::user_prompt("turn");
        measured.measure(llm.complete(request)).await
    });
    stack.queued(1, 0).await;
    tokio::time::sleep(NEVER).await;
    stack.provider.turns.add_permits(2);
    turn.await.unwrap().unwrap();
    summary.await.unwrap().unwrap();
    assert!(meter.total() >= NEVER, "{:?}", meter.total());
}

/// `Held` takes no images, so the refusal comes back although every slot is
/// taken.
#[tokio::test]
async fn a_refused_image_does_not_wait_for_a_slot() {
    let stack = stack(1, 1);
    let summary = stack.call(LlmWorkload::Consolidation, "summary");
    stack.started("summary").await;
    let mut request = ChatRequest::user_prompt("look");
    request.messages =
        vec![ChatMessage::user("look").with_images(vec![ChatImage::new(ImageMediaType::Png, [1])])];
    let id = LlmOperationId::new;
    let refusals = async {
        vec![
            stack.llm.complete(request.clone()).await.err(),
            stack
                .llm
                .complete_structured_raw(request.clone(), json!({}))
                .await
                .err(),
            stack
                .llm
                .complete_structured_with_usage(request.clone(), json!({}), Some(id()))
                .await
                .err(),
            stack.llm.complete_stream(request.clone()).await.err(),
        ]
    };
    for refusal in tokio::time::timeout(SOON, refusals).await.unwrap() {
        assert!(matches!(refusal, Some(LlmError::ImagesUnsupported(_))));
    }
    stack.provider.turns.add_permits(1);
    summary.await.unwrap().unwrap();
}
