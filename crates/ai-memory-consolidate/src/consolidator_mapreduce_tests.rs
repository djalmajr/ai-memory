//! Regressions for the opt-in map-reduce consolidation path. This module is
//! included from `consolidator.rs` so it can exercise the private planners and
//! validators through the same public entries the server uses.

use super::*;
use crate::types::{ExtractionKind, ExtractionResult};
use ai_memory_core::{ObservationId, ObservationKind};
use jiff::Timestamp;
use regex::Regex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

fn chunk_observation(body: impl Into<String>) -> Observation {
    Observation {
        trust_class: ai_memory_core::TrustClass::ModelGenerated,
        id: ObservationId::new(),
        workspace_id: WorkspaceId::new(),
        project_id: ProjectId::new(),
        session_id: SessionId::new(),
        kind: ObservationKind::UserPrompt,
        title: "t".into(),
        body: body.into(),
        created_at: Timestamp::UNIX_EPOCH,
        importance: 5,
        extension: None,
        source_event: None,
    }
}

fn part_body(part: &ChunkPart) -> &str {
    part.text
        .split_once("body:\n")
        .expect("every part has a body header")
        .1
        .strip_suffix('\n')
        .expect("every part ends with a newline")
}

#[test]
fn map_parts_do_not_drop_characters_or_ids_including_empty_bodies() {
    let empty = chunk_observation("");
    let big = chunk_observation("word ".repeat(4_000));
    let parts = plan_map_parts(&[empty.clone(), big.clone()]);
    let empty_parts: Vec<_> = parts
        .iter()
        .filter(|p| p.observation_id == empty.id.to_string())
        .collect();
    assert_eq!(empty_parts.len(), 1, "an empty body still names its id");
    assert_eq!(part_body(empty_parts[0]), "");
    let big_parts: Vec<_> = parts
        .iter()
        .filter(|p| p.observation_id == big.id.to_string())
        .collect();
    assert!(big_parts.len() > 1, "an oversized body must split");
    assert!(
        big_parts
            .iter()
            .all(|p| p.part_total as usize == big_parts.len())
    );
    assert!(
        big_parts
            .iter()
            .enumerate()
            .all(|(i, p)| p.part_index as usize == i + 1)
    );
    let rebuilt: String = big_parts.iter().map(|p| part_body(p)).collect();
    assert_eq!(rebuilt, big.body, "no character may be lost at a cut");
}

#[test]
fn map_block_fingerprint_is_content_derived() {
    let obs = chunk_observation("stable body");
    let cfg = |model: &str| ChunkingConfig {
        target_chars: 5_000,
        model: model.into(),
    };
    let a = plan_map_blocks(
        SessionId::new(),
        std::slice::from_ref(&obs),
        &cfg("m1"),
        20_000,
    )
    .unwrap();
    let b = plan_map_blocks(
        SessionId::new(),
        std::slice::from_ref(&obs),
        &cfg("m1"),
        20_000,
    )
    .unwrap();
    assert_eq!(
        map_block_fingerprint(&cfg("m1"), &a[0].parts),
        map_block_fingerprint(&cfg("m1"), &b[0].parts)
    );
    let mut changed = obs.clone();
    changed.body.push('x');
    let c = plan_map_blocks(SessionId::new(), &[changed], &cfg("m1"), 20_000).unwrap();
    assert_ne!(
        map_block_fingerprint(&cfg("m1"), &a[0].parts),
        map_block_fingerprint(&cfg("m1"), &c[0].parts)
    );
    let d = plan_map_blocks(SessionId::new(), &[obs], &cfg("m2"), 20_000).unwrap();
    assert_ne!(
        map_block_fingerprint(&cfg("m1"), &a[0].parts),
        map_block_fingerprint(&cfg("m2"), &d[0].parts)
    );
}

#[test]
fn map_subblock_fingerprint_never_aliases_a_plain_block() {
    let cfg = ChunkingConfig {
        target_chars: 5_000,
        model: "m1".into(),
    };
    let obs: Vec<Observation> = (0..4)
        .map(|i| chunk_observation(format!("body {i}")))
        .collect();
    let parts = plan_map_parts(&obs);
    // The same parts as a plain block and as a split sub-block must not
    // collide, and neither must two different halves of the same split.
    let plain = map_block_fingerprint(&cfg, &parts);
    let whole_split = map_subblock_fingerprint(&cfg, &parts);
    assert_ne!(plain, whole_split);
    let left = map_subblock_fingerprint(&cfg, &parts[..2]);
    let right = map_subblock_fingerprint(&cfg, &parts[2..]);
    assert_ne!(left, right, "halves at different positions must differ");
    assert_ne!(left, whole_split);
    assert_ne!(left, map_block_fingerprint(&cfg, &parts[..2]));
    assert_eq!(left, map_subblock_fingerprint(&cfg, &parts[..2]));
    // A sub-block with parts in the other order is its own identity.
    let mut swapped = parts.clone();
    swapped[..2].reverse();
    assert_ne!(left, map_subblock_fingerprint(&cfg, &swapped[..2]));
}

#[test]
fn publication_marker_length_prefixes_prevent_hostile_alias() {
    let one = chunk_observation("abc");
    let two = chunk_observation("def");
    let forged = chunk_observation("3:def|3:abc|");
    let a = publication_marker("single", "m1", "", &[one.clone(), two.clone()]);
    let b = publication_marker("single", "m1", "", &[one.clone(), forged]);
    assert_ne!(a, b);
    assert_ne!(a, publication_marker("single", "m2", "", &[one, two]));
}

#[test]
fn extraction_validation_rejects_ungrounded_and_incomplete_stages() {
    let allowed: HashSet<String> = ["id-1".to_owned(), "id-2".to_owned()].into();
    let extraction = |ids: &[&str], confidence| EvidenceExtraction {
        observation_ids: ids.iter().map(|id| (*id).to_owned()).collect(),
        kind: ExtractionKind::Fact,
        title: "t".into(),
        summary: "s".into(),
        body_markdown: "b".into(),
        tags: Vec::new(),
        entities: Vec::new(),
        confidence,
    };
    let result = |extractions: Vec<EvidenceExtraction>, no_durable: &[&str]| ExtractionResult {
        extractions,
        rationale: String::new(),
        no_durable_fact_ids: no_durable.iter().map(|id| (*id).to_owned()).collect(),
    };

    assert!(matches!(
        validate_extraction_result(&result(vec![extraction(&["id-3"], 0.9)], &[]), &allowed),
        Err(ConsolidatorError::UngroundedExtractions(_))
    ));
    assert!(matches!(
        validate_extraction_result(
            &result(vec![extraction(&["id-1"], 1.8)], &["id-2"]),
            &allowed
        ),
        Err(ConsolidatorError::UngroundedExtractions(_))
    ));
    assert!(matches!(
        validate_extraction_result(&result(Vec::new(), &["id-1"]), &allowed),
        Err(ConsolidatorError::IncompleteCoverage(_))
    ));
    validate_extraction_result(
        &result(vec![extraction(&["id-1"], 0.7)], &["id-2"]),
        &allowed,
    )
    .expect("a fully accounted stage is the legitimate control");
    assert!(
        redacted_error_summary(&ConsolidatorError::IncompleteCoverage(
            "id-1 private detail".into()
        ))
        .contains("class=incomplete-coverage status=none")
    );
}

async fn chunked_fixture(
    tmp: &std::path::Path,
    body_sizes: &[usize],
) -> (
    ai_memory_store::Store,
    Wiki,
    SessionId,
    WorkspaceId,
    ProjectId,
) {
    let store = ai_memory_store::Store::open(tmp).unwrap();
    let ws = store
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let proj = store
        .writer
        .get_or_create_project(ws, "scratch", None)
        .await
        .unwrap();
    let session = SessionId::new();
    store
        .writer
        .begin_session(ai_memory_core::NewSession {
            occurred_at: None,
            id: session,
            workspace_id: ws,
            project_id: proj,
            agent_kind: ai_memory_core::AgentKind::Codex,
            cwd: None,
            actor_user: None,
            origin: None,
            lineage: None,
        })
        .await
        .unwrap();
    for (i, size) in body_sizes.iter().enumerate() {
        store
            .writer
            .insert_observation(ai_memory_core::Sanitized::new(
                ai_memory_core::NewObservation {
                    occurred_at: None,
                    session_id: session,
                    workspace_id: ws,
                    project_id: proj,
                    kind: ObservationKind::UserPrompt,
                    extension: None,
                    source_event: None,
                    title: format!("obs {i}"),
                    body: if i == 0 {
                        "SENTINEL_PRIVATE_BODY ".repeat(*size)
                    } else {
                        format!("word-{i} ").repeat(*size)
                    },
                    importance: 5,
                    file_path: None,
                    trust_class: None,
                },
                &ai_memory_core::Sanitizer::default(),
            ))
            .await
            .unwrap();
    }
    let wiki = Wiki::new(tmp, store.writer.clone()).unwrap();
    (store, wiki, session, ws, proj)
}

fn observation_ids_in_map_request(user: &str) -> Vec<String> {
    let re = Regex::new(r"--- observation ([0-9a-fA-F-]{36})").unwrap();
    let mut ids: Vec<String> = re.captures_iter(user).map(|c| c[1].to_owned()).collect();
    ids.dedup();
    ids
}

fn observation_ids_in_reduce_request(user: &str) -> Vec<String> {
    let re = Regex::new(r"observation_ids: ([0-9a-fA-F, -]+)").unwrap();
    let mut ids = Vec::new();
    for cap in re.captures_iter(user) {
        for piece in cap[1].split(',') {
            let id = piece.trim();
            if !id.is_empty() {
                ids.push(id.to_owned());
            }
        }
    }
    ids.dedup();
    ids
}

fn extraction_reply(ids: Vec<String>) -> serde_json::Value {
    extraction_reply_sized(ids, "A short grounded note.")
}

fn extraction_reply_sized(ids: Vec<String>, body: &str) -> serde_json::Value {
    serde_json::json!({
        "extractions": [{
            "observation_ids": ids,
            "kind": "fact",
            "title": "Grounded evidence",
            "summary": "A grounded claim.",
            "body_markdown": body,
            "confidence": 0.9,
        }],
        "rationale": "",
        "no_durable_fact_ids": [],
    })
}

fn big_body_json(ids: Vec<String>) -> serde_json::Value {
    extraction_reply_sized(ids, &"z".repeat(2_500))
}

/// A well-formed observation id that is never inserted by a fixture, so a
/// stage reply naming it cites an id outside its input.
const FOREIGN_OBSERVATION_ID: &str = "11111111-1111-4111-8111-111111111111";

/// The incomplete-coverage shape the production model returned: every id
/// but the last one accounted for. With a single id there is nothing left
/// to cite, so the shape is zero extractions and an empty
/// `no_durable_fact_ids` — the pure coverage hole, not a grounding break.
fn incomplete_coverage_reply(ids: Vec<String>) -> serde_json::Value {
    if ids.len() < 2 {
        return serde_json::json!({
            "extractions": [],
            "rationale": "",
            "no_durable_fact_ids": [],
        });
    }
    extraction_reply(ids[..ids.len() - 1].to_vec())
}

type DuringMap = std::pin::Pin<Box<dyn Future<Output = ()> + Send>>;

/// Deterministic provider for the three stages. Map/reduce replies cite
/// exactly the ids the request showed it; final replies a fixed page. The
/// switches inject a crash before publication or an ungrounded map output.
/// The coverage switches reply with one id LESS than the request showed,
/// which is the incomplete-coverage shape production saw from real models.
struct StagedLlm {
    model: &'static str,
    map_calls: AtomicUsize,
    reduce_calls: AtomicUsize,
    final_calls: AtomicUsize,
    fail_final: AtomicBool,
    /// When non-zero and a map request shows at least this many distinct
    /// observation ids, the reply accounts for all but one id. Sticky.
    incomplete_when_ids_at_least: AtomicUsize,
    /// When non-zero, the Nth map call fails with an Auth error instead of
    /// replying (simulating a process crash mid split-block).
    fail_map_call: AtomicUsize,
    /// When non-zero, the Nth map call fails with a truncated-response error
    /// instead of replying (the provider ran out of output budget mid-JSON).
    truncate_map_call: AtomicUsize,
    /// A second truncation point for the map stage (the Nth map call fails
    /// with a truncated-response error).
    truncate_map_call_b: AtomicUsize,
    /// When non-zero, the Nth reduce call fails with a truncated-response
    /// error instead of replying.
    truncate_reduce_call: AtomicUsize,
    /// When non-zero, the Nth reduce call fails with an Auth error instead of
    /// replying (a non-truncation LLM failure, which must stay terminal).
    fail_reduce_call: AtomicUsize,
    /// When non-zero, the Nth reduce call cites an id outside its stage input
    /// (a grounding break, which must recover the same way truncation does).
    bad_reduce_call: AtomicUsize,
    /// When set, every reduce call cites an id outside its stage input (a
    /// provider that fails grounding systematically).
    bad_reduce_always: AtomicBool,
    /// When set, map and reduce replies carry a 2,500-char body.
    big_body: AtomicBool,
    /// When non-zero, the Nth map call cites an id outside its stage input
    /// (a grounding break, which must be discarded and the block re-run as
    /// its two halves).
    bad_map_call: AtomicUsize,
    /// When set, every map call cites an id outside its stage input (a
    /// provider that fails grounding systematically).
    bad_map_always: AtomicBool,
    /// The same for the first map calls, up to this many.
    bad_map_first: AtomicUsize,
    /// The next map call replies with zero extractions and a
    /// `no_durable_fact_ids` that repeats an input id and names one id
    /// outside the stage input. Consumed once.
    weird_no_durable_map: AtomicBool,
    /// The next reduce call accounts for all but one of the ids its request
    /// cited. Consumed once.
    incomplete_reduce: AtomicBool,
    /// Every map reply lists all its ids as without a durable fact: the whole
    /// answer, except that a one-observation reply names its id twice.
    no_durable_always: AtomicBool,
    /// Map replies never account for this observation id.
    omit_id: std::sync::Mutex<Option<String>>,
    /// Runs inside the next map call, before it replies. Consumed once.
    during_map: std::sync::Mutex<Option<DuringMap>>,
    /// Observation ids per map call, in request order.
    map_request_ids: std::sync::Mutex<Vec<Vec<String>>>,
    final_user: std::sync::Mutex<String>,
    agent_page_on_final: std::sync::Mutex<Option<(Wiki, WorkspaceId, ProjectId, PagePath)>>,
}

impl StagedLlm {
    fn new() -> Self {
        Self {
            model: "staged",
            map_calls: AtomicUsize::new(0),
            reduce_calls: AtomicUsize::new(0),
            final_calls: AtomicUsize::new(0),
            fail_final: AtomicBool::new(false),
            incomplete_when_ids_at_least: AtomicUsize::new(0),
            fail_map_call: AtomicUsize::new(0),
            truncate_map_call: AtomicUsize::new(0),
            truncate_map_call_b: AtomicUsize::new(0),
            truncate_reduce_call: AtomicUsize::new(0),
            fail_reduce_call: AtomicUsize::new(0),
            bad_reduce_call: AtomicUsize::new(0),
            bad_reduce_always: AtomicBool::new(false),
            big_body: AtomicBool::new(false),
            bad_map_call: AtomicUsize::new(0),
            bad_map_always: AtomicBool::new(false),
            bad_map_first: AtomicUsize::new(0),
            weird_no_durable_map: AtomicBool::new(false),
            incomplete_reduce: AtomicBool::new(false),
            no_durable_always: AtomicBool::new(false),
            omit_id: std::sync::Mutex::new(None),
            during_map: std::sync::Mutex::new(None),
            map_request_ids: std::sync::Mutex::new(Vec::new()),
            final_user: std::sync::Mutex::new(String::new()),
            agent_page_on_final: std::sync::Mutex::new(None),
        }
    }

    fn calls(&self) -> (usize, usize, usize) {
        (
            self.map_calls.load(Ordering::SeqCst),
            self.reduce_calls.load(Ordering::SeqCst),
            self.final_calls.load(Ordering::SeqCst),
        )
    }

    fn map_requests(&self) -> Vec<Vec<String>> {
        self.map_request_ids.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl LlmProvider for StagedLlm {
    fn name(&self) -> &'static str {
        "staged"
    }
    fn model(&self) -> &str {
        self.model
    }
    async fn complete(
        &self,
        _request: ChatRequest,
    ) -> ai_memory_llm::LlmResult<ai_memory_llm::ChatResponse> {
        unreachable!("consolidation uses structured output")
    }
    async fn complete_structured_raw(
        &self,
        request: ChatRequest,
        _schema: serde_json::Value,
    ) -> ai_memory_llm::LlmResult<serde_json::Value> {
        let user = request.messages[0].content.clone();
        if request
            .system
            .as_deref()
            .is_some_and(|s| s.contains("map stage"))
        {
            let call_no = self.map_calls.fetch_add(1, Ordering::SeqCst) + 1;
            let ids = observation_ids_in_map_request(&user);
            self.map_request_ids.lock().unwrap().push(ids.clone());
            let during_map = self.during_map.lock().unwrap().take();
            if let Some(during_map) = during_map {
                during_map.await;
            }
            let trunc_at = self.truncate_map_call.load(Ordering::SeqCst);
            let trunc_at_b = self.truncate_map_call_b.load(Ordering::SeqCst);
            if (trunc_at > 0 && call_no == trunc_at) || (trunc_at_b > 0 && call_no == trunc_at_b) {
                return Err(LlmError::TruncatedResponse {
                    model: "staged".into(),
                    completion_tokens: Some(8192),
                });
            }
            let fail_at = self.fail_map_call.load(Ordering::SeqCst);
            if fail_at > 0 && call_no == fail_at {
                return Err(LlmError::Auth("crash mid split-block".into()));
            }
            let bad_at = self.bad_map_call.load(Ordering::SeqCst);
            if (bad_at > 0 && call_no == bad_at)
                || call_no <= self.bad_map_first.load(Ordering::SeqCst)
                || self.bad_map_always.load(Ordering::SeqCst)
            {
                return Ok(extraction_reply(vec![FOREIGN_OBSERVATION_ID.into()]));
            }
            if self.weird_no_durable_map.swap(false, Ordering::SeqCst) {
                let mut no_durable: Vec<String> =
                    ids.iter().chain(ids.iter().rev()).cloned().collect();
                no_durable.push(FOREIGN_OBSERVATION_ID.into());
                return Ok(serde_json::json!({
                    "extractions": [],
                    "rationale": "",
                    "no_durable_fact_ids": no_durable,
                }));
            }
            let floor = self.incomplete_when_ids_at_least.load(Ordering::SeqCst);
            if floor > 0 && ids.len() >= floor {
                return Ok(incomplete_coverage_reply(ids));
            }
            if self.no_durable_always.load(Ordering::SeqCst) {
                let mut no_durable = ids.clone();
                if ids.len() == 1 {
                    no_durable.extend(ids);
                }
                return Ok(serde_json::json!({
                    "extractions": [],
                    "rationale": "",
                    "no_durable_fact_ids": no_durable,
                }));
            }
            let omitted = self.omit_id.lock().unwrap().clone();
            if let Some(at) = omitted.and_then(|omit| ids.iter().position(|id| *id == omit)) {
                // The incomplete shape leaves out the last id.
                let mut omitted_last = ids;
                let last = omitted_last.len() - 1;
                omitted_last.swap(at, last);
                return Ok(incomplete_coverage_reply(omitted_last));
            }
            if self.big_body.load(Ordering::SeqCst) {
                return Ok(big_body_json(ids));
            }
            return Ok(extraction_reply(ids));
        }
        if request
            .system
            .as_deref()
            .is_some_and(|s| s.contains("reduce stage"))
        {
            let call_no = self.reduce_calls.fetch_add(1, Ordering::SeqCst) + 1;
            let ids = observation_ids_in_reduce_request(&user);
            let trunc_at = self.truncate_reduce_call.load(Ordering::SeqCst);
            if trunc_at > 0 && call_no == trunc_at {
                return Err(LlmError::TruncatedResponse {
                    model: "staged".into(),
                    completion_tokens: Some(8192),
                });
            }
            let fail_at = self.fail_reduce_call.load(Ordering::SeqCst);
            if fail_at > 0 && call_no == fail_at {
                return Err(LlmError::Auth("reduce auth failure".into()));
            }
            let bad_at = self.bad_reduce_call.load(Ordering::SeqCst);
            if (bad_at > 0 && call_no == bad_at) || self.bad_reduce_always.load(Ordering::SeqCst) {
                return Ok(extraction_reply(vec![FOREIGN_OBSERVATION_ID.into()]));
            }
            if self.incomplete_reduce.swap(false, Ordering::SeqCst) {
                return Ok(incomplete_coverage_reply(ids));
            }
            if self.big_body.load(Ordering::SeqCst) {
                return Ok(big_body_json(ids));
            }
            return Ok(extraction_reply(ids));
        }
        self.final_calls.fetch_add(1, Ordering::SeqCst);
        if self.fail_final.swap(false, Ordering::SeqCst) {
            return Err(LlmError::Auth("crash after map checkpoints".into()));
        }
        // Simulate an agent writing its own page after the worker's first
        // check but before its conditional write.
        let agent_write = self.agent_page_on_final.lock().unwrap().take();
        if let Some((wiki, ws, proj, path)) = agent_write {
            wiki.write_page(WritePageRequest {
                workspace_id: ws,
                project_id: proj,
                path,
                frontmatter: serde_json::json!({
                    "title": "Agent page",
                    "consolidated_by": "agent",
                }),
                body: "Written by the agent".into(),
                tier: Tier::Episodic,
                pinned: false,
                title: None,
                admission_ctx: None,
                author_id: None,
                actor: ai_memory_core::ActorContext::anonymous(),
                evidence: Vec::new(),
                trust_class: None,
            })
            .await
            .expect("the simulated agent write must land");
        }
        *self.final_user.lock().unwrap() = user;
        Ok(serde_json::json!({
            "title": "Map-reduce page",
            "body_markdown": "Grounded by the evidence section.",
            "tags": [],
        }))
    }
}

fn staged_consolidator(
    store: &ai_memory_store::Store,
    wiki: Wiki,
    llm: Arc<StagedLlm>,
    ws: WorkspaceId,
    proj: ProjectId,
    chunk_tokens: usize,
) -> Consolidator {
    Consolidator::new(
        store.reader.clone(),
        store.writer.clone(),
        wiki,
        llm,
        ws,
        proj,
    )
    .with_prompt_limits(9_000, 32_000, 0.8)
    .with_chunking(chunk_tokens, 0.8)
}

#[tokio::test]
async fn chunked_end_to_end_writes_page_with_all_sources_and_prunes_checkpoints() {
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("an oversized session must consolidate through map-reduce");
    let calls = llm.calls();
    assert!(calls.0 >= 1 && calls.2 == 1, "got {calls:?}");
    let page = wiki.read_page(ws, proj, &outcome.path).unwrap();
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert!(
        !llm.final_user
            .lock()
            .unwrap()
            .contains("SENTINEL_PRIVATE_BODY")
    );
    let conn = rusqlite::Connection::open(store.db_path()).unwrap();
    let sources: usize = conn
        .query_row(
            "SELECT COUNT(*) FROM page_sources WHERE page_id = ?1",
            [outcome.page_id.unwrap().as_bytes()],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(sources, 3, "every observation id must be grounded");
    assert!(
        store
            .writer
            .load_consolidation_chunks(ws, proj, session)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn chunked_crash_between_checkpoint_and_publish_reuses_map() {
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let first = Arc::new(StagedLlm::new());
    first.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    assert!(
        !store
            .writer
            .load_consolidation_chunks(ws, proj, session)
            .await
            .unwrap()
            .is_empty()
    );
    let second = Arc::new(StagedLlm::new());
    staged_consolidator(&store, wiki.clone(), second.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a fresh process must resume from checkpoints");
    assert_eq!(
        second.calls().0,
        0,
        "finished map blocks must not call the LLM again"
    );
    assert_eq!(second.calls().2, 1);
}

#[tokio::test]
async fn chunked_crash_after_publish_before_prune_reconciles_without_llm() {
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let first = Arc::new(StagedLlm::new());
    first.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let marker = publication_marker("single", "staged", "", &observations);
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    wiki.write_page(WritePageRequest {
        workspace_id: ws,
        project_id: proj,
        path: path.clone(),
        frontmatter: serde_json::json!({
            "title": "Already published",
            CONSOLIDATION_MARKER_KEY: marker,
        }),
        body: "Published body".into(),
        tier: Tier::Episodic,
        pinned: false,
        title: None,
        admission_ctx: None,
        author_id: None,
        actor: ai_memory_core::ActorContext::anonymous(),
        evidence: Vec::new(),
        trust_class: None,
    })
    .await
    .unwrap();
    let second = Arc::new(StagedLlm::new());
    let outcome = staged_consolidator(&store, wiki, second.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("the published page reconciles without another call");
    assert_eq!(second.calls(), (0, 0, 0));
    assert_eq!(outcome.new_title, "Already published");
    assert!(
        store
            .writer
            .load_consolidation_chunks(ws, proj, session)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn chunked_agent_page_is_not_reconciled_or_overwritten() {
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let first = Arc::new(StagedLlm::new());
    first.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let marker = publication_marker("single", "staged", "", &observations);
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    wiki.write_page(WritePageRequest {
        workspace_id: ws,
        project_id: proj,
        path: path.clone(),
        frontmatter: serde_json::json!({
            "title": "Agent page",
            "consolidated_by": "agent",
            CONSOLIDATION_MARKER_KEY: marker,
        }),
        body: "Written by the agent".into(),
        tier: Tier::Episodic,
        pinned: false,
        title: None,
        admission_ctx: None,
        author_id: None,
        actor: ai_memory_core::ActorContext::anonymous(),
        evidence: Vec::new(),
        trust_class: None,
    })
    .await
    .unwrap();
    let second = Arc::new(StagedLlm::new());
    let result = staged_consolidator(&store, wiki.clone(), second.clone(), ws, proj, 6_000)
        .consolidate_session_keeping_agent_page(session, ai_memory_core::ActorContext::anonymous())
        .await
        .expect("an agent page ends the job cleanly");
    assert!(matches!(result, SessionPageConsolidation::AgentPageKept));
    assert_eq!(second.calls(), (0, 0, 0));
    assert_eq!(
        wiki.read_page(ws, proj, &path).unwrap().body,
        "Written by the agent"
    );
    assert!(
        store
            .writer
            .load_consolidation_chunks(ws, proj, session)
            .await
            .unwrap()
            .is_empty(),
        "the agent page wins, but its checkpoints must still be pruned"
    );
    // The manual memory_consolidate entry has no worker-side early exit:
    // the same agent page must also survive that path without a call.
    // Seed a fresh checkpoint so this path proves its own prune instead of
    // inheriting the worker's.
    store
        .writer
        .record_consolidation_chunk(
            ws,
            proj,
            session,
            "agent-reconcile-probe".into(),
            "{}".into(),
        )
        .await
        .unwrap();
    assert!(
        !store
            .writer
            .load_consolidation_chunks(ws, proj, session)
            .await
            .unwrap()
            .is_empty(),
        "control: the seeded checkpoint is present before the manual run"
    );
    let third = Arc::new(StagedLlm::new());
    let outcome = staged_consolidator(&store, wiki.clone(), third.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("the manual entry must keep the agent page too");
    assert_eq!(outcome.new_title, "Agent page");
    assert_eq!(third.calls(), (0, 0, 0));
    assert_eq!(
        wiki.read_page(ws, proj, &path).unwrap().body,
        "Written by the agent"
    );
    assert!(
        store
            .writer
            .load_consolidation_chunks(ws, proj, session)
            .await
            .unwrap()
            .is_empty(),
        "the reconcile agent branch must prune too"
    );
}

#[tokio::test]
async fn chunked_agent_page_landing_during_the_run_prunes_checkpoints() {
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    let llm = Arc::new(StagedLlm::new());
    *llm.agent_page_on_final.lock().unwrap() = Some((wiki.clone(), ws, proj, path.clone()));
    let result = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session_keeping_agent_page(session, ai_memory_core::ActorContext::anonymous())
        .await
        .expect("an agent page landing mid-run ends the job cleanly");
    assert!(matches!(result, SessionPageConsolidation::AgentPageKept));
    assert_eq!(
        wiki.read_page(ws, proj, &path).unwrap().body,
        "Written by the agent"
    );
    assert!(
        llm.calls().0 > 0,
        "control: map stages ran and recorded checkpoints before the write mismatch"
    );
    assert!(
        store
            .writer
            .load_consolidation_chunks(ws, proj, session)
            .await
            .unwrap()
            .is_empty(),
        "the mismatch agent branch must prune too"
    );
}

#[tokio::test]
async fn chunked_invalid_reused_checkpoint_fails_closed() {
    // A checkpoint recorded before this run is still validated: before any
    // LLM call, an ungrounded entry must stay terminal. The map itself is
    // never touched.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let cfg = ChunkingConfig {
        target_chars: 6_000 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let parts = plan_map_parts(&observations);
    let fingerprint = map_block_fingerprint(&cfg, &[parts[0].clone()]);
    let reply =
        serde_json::to_string(&extraction_reply(vec![FOREIGN_OBSERVATION_ID.into()])).unwrap();
    store
        .writer
        .record_consolidation_chunk(ws, proj, session, fingerprint, reply)
        .await
        .unwrap();
    let llm = Arc::new(StagedLlm::new());
    let error = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("an invalid checkpoint must fail closed");
    assert!(matches!(error, ConsolidatorError::UngroundedExtractions(_)));
    assert_eq!(
        llm.calls(),
        (0, 0, 0),
        "validation happens before any LLM call"
    );
    assert_eq!(
        redacted_error_summary(&error),
        "consolidation failed: class=ungrounded-extractions status=none"
    );
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    assert!(
        wiki.read_page(ws, proj, &path).is_err(),
        "no page may be published when a checkpoint cannot be validated"
    );
}

/// Reads `page_sources` for one page.
fn page_source_count(store: &ai_memory_store::Store, page_id: ai_memory_core::PageId) -> usize {
    let conn = rusqlite::Connection::open(store.db_path()).unwrap();
    conn.query_row(
        "SELECT COUNT(*) FROM page_sources WHERE page_id = ?1",
        [page_id.as_bytes()],
        |row| row.get(0),
    )
    .unwrap()
}

/// Reads the observation ids recorded in `page_sources` for one page.
fn page_source_ids(store: &ai_memory_store::Store, page_id: ai_memory_core::PageId) -> Vec<String> {
    let conn = rusqlite::Connection::open(store.db_path()).unwrap();
    let mut stmt = conn
        .prepare(
            "SELECT observation_id FROM page_sources WHERE page_id = ?1 ORDER BY observation_id",
        )
        .unwrap();
    let rows = stmt
        .query_map([page_id.as_bytes()], |row| row.get::<_, Vec<u8>>(0))
        .unwrap();
    rows.into_iter()
        .map(|row| {
            ai_memory_core::ObservationId::from_slice(&row.unwrap())
                .unwrap()
                .to_string()
        })
        .collect()
}

#[tokio::test]
async fn chunked_incomplete_map_coverage_remaps_the_block_in_halves() {
    // Three oversized observations plan as blocks [p1], [p2, obs2], [obs3].
    // Every reply that saw two or more ids drops one, so the middle block
    // must be re-run as its two halves while the single-part blocks pass.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.incomplete_when_ids_at_least.store(2, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("incomplete map coverage must recover by re-mapping in halves, not fail");
    assert_eq!(
        llm.calls(),
        (5, 0, 1),
        "three block calls plus the two halves of the incomplete one"
    );
    let seq = llm.map_requests();
    let shapes: Vec<usize> = seq.iter().map(Vec::len).collect();
    assert_eq!(
        shapes,
        vec![1, 2, 1, 1, 1],
        "the incomplete 2-id block is followed by its halves, in order"
    );
    assert_eq!(seq[2], vec![seq[1][0].clone()], "the left half runs first");
    assert_eq!(
        seq[3],
        vec![seq[1][1].clone()],
        "the right half runs second"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the session page must still be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        3,
        "page_sources must cover every id the (half) blocks cited"
    );
}

#[tokio::test]
async fn chunked_split_block_resumes_from_finished_subblock_checkpoints() {
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let first = Arc::new(StagedLlm::new());
    first
        .incomplete_when_ids_at_least
        .store(2, Ordering::SeqCst);
    first.fail_map_call.store(4, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the run that crashes inside the split block must fail");
    assert!(matches!(error, ConsolidatorError::Llm(_)));
    assert_eq!(first.calls().0, 4);
    let first_seq = first.map_requests();
    assert_eq!(
        first_seq[2..4].to_vec(),
        vec![vec![first_seq[1][0].clone()], vec![first_seq[1][1].clone()],],
        "the left half checkpoints first, then the crash lands on the right half"
    );
    // A fresh process: the finished left half must come from its checkpoint.
    let second = Arc::new(StagedLlm::new());
    second
        .incomplete_when_ids_at_least
        .store(2, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), second.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("the resume must finish from checkpoints");
    assert_eq!(
        second.calls().0,
        3,
        "reused: the first block and the finished left half cost no call"
    );
    let seq = second.map_requests();
    assert_eq!(
        seq.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![2, 1, 1],
        "only the parent, the unfinished half and the last block are re-run"
    );
    assert_eq!(
        seq[0], first_seq[1],
        "control: the parent block re-runs (it never checkpointed)"
    );
    assert_eq!(seq[1], vec![seq[0][1].clone()], "the right half runs");
    assert_eq!(
        wiki.read_page(ws, proj, &outcome.path).unwrap().body,
        "Grounded by the evidence section."
    );
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        3,
        "every cited id reaches page_sources after the resume"
    );
}

#[tokio::test]
async fn chunked_failed_parent_block_records_no_checkpoint() {
    // The split halves checkpoint; the block that failed coverage never
    // may, or a resume would reuse the very result that failed validation.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.incomplete_when_ids_at_least.store(2, Ordering::SeqCst);
    staged_consolidator(&store, wiki, llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("recovered run publishes");
    // The publish prunes every checkpoint, so re-run against a store where
    // publication fails after the map: the surviving rows tell the story.
    let tmp2 = tempfile::tempdir().unwrap();
    let (store2, wiki2, session2, ws2, proj2) =
        chunked_fixture(tmp2.path(), &[900, 900, 900]).await;
    let llm2 = Arc::new(StagedLlm::new());
    llm2.incomplete_when_ids_at_least.store(2, Ordering::SeqCst);
    llm2.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store2, wiki2, llm2.clone(), ws2, proj2, 6_000)
        .consolidate_session(
            session2,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    assert_eq!(llm2.calls().0, 5);
    let cfg = ChunkingConfig {
        target_chars: 6_000 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let parts = plan_map_parts(
        &store2
            .reader
            .observations_for_session_in_scope(ws2, proj2, session2)
            .await
            .unwrap(),
    );
    let rows = store2
        .writer
        .load_consolidation_chunks(ws2, proj2, session2)
        .await
        .unwrap();
    let keys: Vec<String> = rows.into_iter().map(|r| r.chunk_fingerprint).collect();
    let parent_parts = vec![parts[1].clone(), parts[2].clone()];
    assert!(
        !keys.contains(&map_block_fingerprint(&cfg, &parent_parts)),
        "the failed parent block must not checkpoint"
    );
    assert!(
        keys.contains(&map_block_fingerprint(&cfg, &[parts[0].clone()])),
        "control: the complete single-part block checkpoints"
    );
    assert!(keys.contains(&map_subblock_fingerprint(&cfg, &[parts[1].clone()])));
    assert!(keys.contains(&map_subblock_fingerprint(&cfg, &[parts[2].clone()])));
}

#[tokio::test]
async fn chunked_truncated_map_block_refits_as_halves_and_publishes() {
    // The middle 2-part block is the second map call: a truncation there is
    // re-mapped as its two halves, in order, instead of failing the session.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.truncate_map_call.store(2, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a truncated map block must re-map as its two halves, not fail");
    assert_eq!(
        llm.calls(),
        (5, 0, 1),
        "block 1, the truncated block, its two halves, and block 3"
    );
    let seq = llm.map_requests();
    let shapes: Vec<usize> = seq.iter().map(Vec::len).collect();
    assert_eq!(
        shapes,
        vec![1, 2, 1, 1, 1],
        "the truncated block is followed by its halves, in order"
    );
    assert_eq!(seq[2], vec![seq[1][0].clone()], "the left half runs first");
    assert_eq!(
        seq[3],
        vec![seq[1][1].clone()],
        "the right half runs second"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the session page must still be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        3,
        "page_sources must cover every id the (half) blocks cited"
    );
}

#[tokio::test]
async fn chunked_truncated_parent_records_no_checkpoint() {
    // The truncated parent block itself must never checkpoint: a resume would
    // reuse the very result that was cut off mid-JSON. The halves checkpoint
    // under their own sub-block fingerprints.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.truncate_map_call.store(2, Ordering::SeqCst);
    llm.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki, llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    assert_eq!(llm.calls().0, 5);
    let cfg = ChunkingConfig {
        target_chars: 6_000 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let parts = plan_map_parts(
        &store
            .reader
            .observations_for_session_in_scope(ws, proj, session)
            .await
            .unwrap(),
    );
    let rows = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap();
    let keys: Vec<String> = rows.into_iter().map(|r| r.chunk_fingerprint).collect();
    let parent_parts = vec![parts[1].clone(), parts[2].clone()];
    assert!(
        !keys.contains(&map_block_fingerprint(&cfg, &parent_parts)),
        "the truncated parent block must not checkpoint"
    );
    assert!(
        !keys.contains(&map_subblock_fingerprint(&cfg, &parent_parts)),
        "the truncated parent block must not checkpoint under a sub-block fingerprint either"
    );
    assert!(
        keys.contains(&map_block_fingerprint(&cfg, &[parts[0].clone()])),
        "control: the complete single-part block checkpoints"
    );
    assert!(keys.contains(&map_subblock_fingerprint(&cfg, &[parts[1].clone()])));
    assert!(keys.contains(&map_subblock_fingerprint(&cfg, &[parts[2].clone()])));
}

#[tokio::test]
async fn chunked_truncated_single_part_block_fails_closed() {
    // A truncated one-part block has nothing smaller to re-map, so the error
    // propagates and no page is published.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    // Block 1 is a single part; the truncation lands on it.
    llm.truncate_map_call.store(1, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("a truncated one-part block must fail closed");
    assert!(matches!(
        error,
        ConsolidatorError::Llm(LlmError::TruncatedResponse { .. })
    ));
    assert_eq!(llm.calls().0, 1, "a one-part block has nothing to split");
    assert_eq!(llm.calls().2, 0);
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    assert!(
        wiki.read_page(ws, proj, &path).is_err(),
        "no page may be published when a one-part block truncates"
    );
    assert!(
        store
            .writer
            .load_consolidation_chunks(ws, proj, session)
            .await
            .unwrap()
            .is_empty(),
        "no checkpoint may be recorded for the truncated block"
    );
}

#[tokio::test]
async fn oversize_session_falls_back_to_the_single_call_path() {
    // One observation past the cap on planned blocks: the map plan refuses the
    // session, and the consolidation must fall back to the single-call path
    // (one call in the single-page schema, no markers) instead of failing.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..=MAX_MAP_BLOCKS).map(|_| 900).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 2_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a session that plans past the cap must fall back, not fail");
    assert_eq!(
        llm.calls(),
        (0, 0, 1),
        "no map or reduce calls; one single-call final"
    );
    let page = wiki.read_page(ws, proj, &outcome.path).unwrap();
    assert!(
        page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_none(),
        "the single-call path writes no consolidation marker"
    );
}

#[tokio::test]
async fn session_with_a_part_that_cannot_fit_falls_back_to_the_single_call_path() {
    // One observation whose part exceeds the ceiling on its own: the map plan
    // refuses the session, and the consolidation falls back to the single-call
    // path.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900]).await;
    let llm = Arc::new(StagedLlm::new());
    let consolidator = Consolidator::new(
        store.reader.clone(),
        store.writer.clone(),
        wiki.clone(),
        llm.clone(),
        ws,
        proj,
    )
    .with_prompt_limits(4_000, 32_000, 0.8)
    .with_chunking(2_000, 0.8);
    let outcome = consolidator
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a session with a part that cannot fit must fall back, not fail");
    assert_eq!(
        llm.calls(),
        (0, 0, 1),
        "no map or reduce calls; one single-call final"
    );
    let page = wiki.read_page(ws, proj, &outcome.path).unwrap();
    assert!(
        page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_none(),
        "the single-call path writes no consolidation marker"
    );
}

#[tokio::test]
async fn chunked_single_part_incomplete_coverage_normalizes_and_publishes() {
    // Every reply drops one id: a one-part block cannot split, so its hole
    // becomes `no_durable_fact_ids` and the session still gets its page.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.incomplete_when_ids_at_least.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a one-part coverage hole must normalize, not fail the session");
    assert_eq!(
        llm.calls(),
        (4, 0, 1),
        "block 1 normalizes; block 2 splits into two normalizing halves"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the page is written even when nothing survives");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        0,
        "ids omitted everywhere never enter page_sources"
    );
}

#[tokio::test]
async fn chunked_reduce_incomplete_coverage_normalizes_and_publishes() {
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let total = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap()
        .len();
    let llm = Arc::new(StagedLlm::new());
    llm.incomplete_reduce.store(true, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a reduce group that drops one id must normalize, not fail");
    let (maps, reduces, finals) = llm.calls();
    assert!(
        maps > 1 && reduces >= 1 && finals == 1,
        "got {maps} {reduces} {finals}"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the page is written after the normalized reduce");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        total - 1,
        "the id dropped by the reduce group leaves the grounded set"
    );
}

#[tokio::test]
async fn chunked_duplicated_and_foreign_no_durable_ids_normalize() {
    // The first map reply answers a one-part block with zero extractions
    // and a `no_durable_fact_ids` that repeats the input id and names a
    // foreign one. Both defects normalize; the run must not fail.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.weird_no_durable_map.store(true, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a duplicated or foreign no_durable id must normalize, not fail");
    assert_eq!(llm.calls(), (2, 0, 1));
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        2,
        "the ids the second block still cites stay grounded"
    );
}

#[tokio::test]
async fn chunked_grounding_break_on_a_splittable_block_splits_and_publishes() {
    // Call 2 is the two-part block: the reply citing an id outside the stage
    // input is discarded whole — no id or extraction is salvaged — and the
    // block is re-run as its two halves. The page still publishes, and no
    // id outside the session's own observations reaches page_sources.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.bad_map_call.store(2, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a grounding break on a splittable block must split, not fail");
    assert_eq!(
        llm.calls(),
        (5, 0, 1),
        "the first block, the broken parent, its two halves, and the last block"
    );
    let seq = llm.map_requests();
    let shapes: Vec<usize> = seq.iter().map(Vec::len).collect();
    assert_eq!(
        shapes,
        vec![1, 2, 1, 1, 1],
        "the broken parent is followed by its halves, in order"
    );
    assert_eq!(seq[2], vec![seq[1][0].clone()], "the left half runs first");
    assert_eq!(
        seq[3],
        vec![seq[1][1].clone()],
        "the right half runs second"
    );
    let sources = page_source_ids(&store, outcome.page_id.unwrap());
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let obs_ids: Vec<String> = observations.iter().map(|o| o.id.to_string()).collect();
    assert_eq!(
        sources.len(),
        3,
        "every observation the halves cited must reach page_sources"
    );
    assert!(
        sources.iter().all(|id| obs_ids.contains(id)),
        "no id outside the session's own observations may reach page_sources: {sources:?}"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the session page must be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
}

#[tokio::test]
async fn chunked_one_part_grounding_break_drops_the_part_and_publishes() {
    // Isolated poison-pill drop within `<= 5%` (`1` of `20` one-part blocks):
    // obs0 is a single small part in its own block; obs1..obs19 are 19
    // single-part blocks. The discarded block is dropped without a checkpoint,
    // the page is written with the remaining 19 observations, and the
    // discarded id never reaches page_sources.
    let tmp = tempfile::tempdir().unwrap();
    let mut sizes = vec![50];
    sizes.extend(std::iter::repeat_n(400, 19));
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let parts = plan_map_parts(&observations);
    assert_eq!(parts.len(), 20);
    assert_eq!(
        parts[0].part_total, 1,
        "control: the discarded block is one part"
    );
    let discarded = parts[0].observation_id.clone();
    let mut kept: Vec<String> = observations
        .iter()
        .map(|o| o.id.to_string())
        .filter(|id| id != &discarded)
        .collect();
    kept.sort();
    let llm = Arc::new(StagedLlm::new());
    // Call 1 is the one-part block: its ungrounded reply must be discarded
    // whole, never laundered into extractions or coverage.
    llm.bad_map_call.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_200)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("an isolated <=5% one-part grounding break must publish the page");
    assert_eq!(
        llm.calls(),
        (20, 0, 1),
        "the discarded block, then the 19 grounded blocks, then the final"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the session page must be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    let sources = page_source_ids(&store, outcome.page_id.unwrap());
    assert_eq!(
        sources, kept,
        "the discarded block's id must not reach page_sources; the other 19 ids stay"
    );
}

#[tokio::test]
async fn chunked_one_part_grounding_break_records_no_checkpoint() {
    // Same 20-part layout as the publish test, but the final call fails so the
    // run leaves its checkpoints behind (a published page clears them). The
    // dropped one-part block must have none, so a mid-run crash resume asks
    // for it again; the other blocks keep their own as a control.
    let tmp = tempfile::tempdir().unwrap();
    let mut sizes = vec![50];
    sizes.extend(std::iter::repeat_n(400, 19));
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let parts = plan_map_parts(&observations);
    let llm = Arc::new(StagedLlm::new());
    llm.bad_map_call.store(1, Ordering::SeqCst);
    llm.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_200)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    assert_eq!(llm.calls(), (20, 0, 1));
    let cfg = ChunkingConfig {
        target_chars: 1_200 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let keys: Vec<String> = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap()
        .into_iter()
        .map(|r| r.chunk_fingerprint)
        .collect();
    assert!(
        !keys.contains(&map_block_fingerprint(&cfg, &[parts[0].clone()])),
        "the dropped one-part block must not checkpoint, so an interrupted-run resume asks again"
    );
    assert!(
        keys.contains(&map_block_fingerprint(&cfg, &[parts[1].clone()])),
        "control: the grounded block checkpoints"
    );
}

#[tokio::test]
async fn chunked_systemic_grounding_breaks_fail_closed_without_a_page() {
    // Every map reply is ungrounded on a 4-part session (`max_drops = 0`):
    // as soon as block 1 (one part) comes back ungrounded, the systemic drop
    // ceiling trips immediately inside the map loop without wasting calls on
    // blocks 2 and 3 — no empty page, no checkpoint for any dropped part.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.bad_map_always.store(true, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("systematic grounding breaks must fail closed");
    assert!(matches!(error, ConsolidatorError::UngroundedExtractions(_)));
    assert_eq!(
        redacted_error_summary(&error),
        "consolidation failed: class=ungrounded-extractions status=none"
    );
    assert_eq!(
        llm.calls(),
        (1, 0, 0),
        "block 1 exceeds max_drops=0 immediately; blocks 2..3, reduce, and final never run"
    );
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    assert!(
        wiki.read_page(ws, proj, &path).is_err(),
        "no page may be published when ungrounded drops exceed the cap"
    );
    let rows = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap();
    assert!(rows.is_empty(), "no dropped part may checkpoint");
}

#[tokio::test]
async fn chunked_grounding_break_parent_records_no_checkpoint() {
    // The halves checkpoint; the block whose reply was discarded must never
    // record a row, neither under its plain block fingerprint nor under a
    // sub-block fingerprint, or a resume would reuse the very result that
    // failed validation.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    // Call 2 is the two-part block: a grounding break splits it; the
    // interrupted run leaves the parent row absent and each half present.
    llm.bad_map_call.store(2, Ordering::SeqCst);
    llm.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    assert_eq!(llm.calls().0, 5);
    let cfg = ChunkingConfig {
        target_chars: 6_000 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let parts = plan_map_parts(&observations);
    let rows = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap();
    let keys: Vec<String> = rows.into_iter().map(|r| r.chunk_fingerprint).collect();
    let parent_parts = vec![parts[1].clone(), parts[2].clone()];
    assert!(
        !keys.contains(&map_block_fingerprint(&cfg, &parent_parts)),
        "the discarded parent block must not checkpoint under its block fingerprint"
    );
    assert!(
        !keys.contains(&map_subblock_fingerprint(&cfg, &parent_parts)),
        "the discarded parent block must not checkpoint under a sub-block fingerprint either"
    );
    assert!(
        keys.contains(&map_block_fingerprint(&cfg, &[parts[0].clone()])),
        "control: the complete single-part block checkpoints"
    );
    assert!(keys.contains(&map_subblock_fingerprint(&cfg, &[parts[1].clone()])));
    assert!(keys.contains(&map_subblock_fingerprint(&cfg, &[parts[2].clone()])));
}

#[tokio::test]
async fn chunked_grounding_break_split_resumes_from_finished_half() {
    // The parent block breaks grounding, the left half finishes and
    // checkpoints, then the right half dies with an Auth error. A fresh run
    // must reuse the left half from its checkpoint — no LLM call for it —
    // and re-run only the parent (never checkpointed), the unfinished right
    // half and the last block.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let first = Arc::new(StagedLlm::new());
    first.bad_map_call.store(2, Ordering::SeqCst);
    first.fail_map_call.store(4, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the run that crashes inside the split must fail");
    assert!(matches!(error, ConsolidatorError::Llm(_)));
    assert_eq!(first.calls().0, 4);
    let first_seq = first.map_requests();
    assert_eq!(
        first_seq[2..4].to_vec(),
        vec![vec![first_seq[1][0].clone()], vec![first_seq[1][1].clone()],],
        "the left half checkpoints first, then the crash lands on the right half"
    );
    // A fresh process: the finished left half must come from its checkpoint.
    let second = Arc::new(StagedLlm::new());
    // The parent re-runs and breaks grounding again; the left half is
    // reused from its checkpoint, so it never appears in the request log.
    second.bad_map_call.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), second.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("the resume must finish from checkpoints");
    assert_eq!(
        second.calls().0,
        3,
        "reused: the first block and the finished left half cost no call"
    );
    let seq = second.map_requests();
    assert_eq!(
        seq.iter().map(Vec::len).collect::<Vec<_>>(),
        vec![2, 1, 1],
        "only the parent, the unfinished half and the last block are re-run"
    );
    assert_eq!(
        seq[0], first_seq[1],
        "control: the parent block re-runs (it never checkpointed)"
    );
    assert_eq!(seq[1], vec![seq[0][1].clone()], "the right half runs");
    assert_eq!(
        wiki.read_page(ws, proj, &outcome.path).unwrap().body,
        "Grounded by the evidence section."
    );
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        3,
        "every cited id reaches page_sources after the resume"
    );
}

#[test]
fn normalize_coverage_repairs_only_coverage_and_passes_validation() {
    let allowed: HashSet<String> = ["id-1".to_owned(), "id-2".to_owned(), "id-3".to_owned()].into();
    let extraction = |ids: &[&str]| EvidenceExtraction {
        observation_ids: ids.iter().map(|id| (*id).to_owned()).collect(),
        kind: ExtractionKind::Fact,
        title: "t".into(),
        summary: "s".into(),
        body_markdown: "b".into(),
        tags: Vec::new(),
        entities: Vec::new(),
        confidence: 0.9,
    };
    // id-3 is unaccounted (joins), id-1 is cited AND listed (leaves), the
    // listed duplicate and the foreign id drop out.
    let mut result = ExtractionResult {
        extractions: vec![extraction(&["id-1"])],
        rationale: String::new(),
        no_durable_fact_ids: vec![
            "id-1".to_owned(),
            "id-2".to_owned(),
            "id-2".to_owned(),
            FOREIGN_OBSERVATION_ID.to_owned(),
        ],
    };
    let adjusted = normalize_coverage(&mut result, &allowed);
    assert_eq!(adjusted, 4, "three drops plus one addition");
    assert_eq!(
        result.no_durable_fact_ids,
        vec!["id-2".to_owned(), "id-3".to_owned()],
        "legit entries keep their place, missing ids append sorted"
    );
    validate_extraction_result(&result, &allowed)
        .expect("a normalized result passes the validator verbatim");
    assert_eq!(
        result.extractions[0].observation_ids,
        vec!["id-1".to_owned()],
        "extractions are untouched: grounding cannot be laundered"
    );
    // Control: an already-normalized result is byte-identical and free.
    let mut clean = ExtractionResult {
        extractions: result.extractions.clone(),
        rationale: String::new(),
        no_durable_fact_ids: result.no_durable_fact_ids.clone(),
    };
    assert_eq!(normalize_coverage(&mut clean, &allowed), 0);
    assert_eq!(clean.no_durable_fact_ids, result.no_durable_fact_ids);
    // Control: an extraction citing a foreign id still fails after repair.
    let mut ungrounded = ExtractionResult {
        extractions: vec![extraction(&["id-9"])],
        rationale: String::new(),
        no_durable_fact_ids: Vec::new(),
    };
    normalize_coverage(&mut ungrounded, &allowed);
    assert!(matches!(
        validate_extraction_result(&ungrounded, &allowed),
        Err(ConsolidatorError::UngroundedExtractions(_))
    ));
}

#[tokio::test]
async fn chunked_reduce_merges_until_the_final_request_fits() {
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("hierarchical reduce must make the final request fit");
    let (maps, reduces, finals) = llm.calls();
    assert!(
        maps > 1 && reduces >= 1 && finals == 1,
        "got {:?}",
        (maps, reduces, finals)
    );
    let total: usize = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap()
        .len();
    let conn = rusqlite::Connection::open(store.db_path()).unwrap();
    let sources: usize = conn
        .query_row("SELECT COUNT(*) FROM page_sources", [], |row| row.get(0))
        .unwrap();
    assert_eq!(sources, total, "reduce must preserve every id");
}

/// Compare the captured request's fields without requiring `PartialEq` on
/// the provider-neutral type.
struct RequestCapturingLlm(std::sync::Mutex<Vec<ChatRequest>>);

#[async_trait::async_trait]
impl LlmProvider for RequestCapturingLlm {
    fn name(&self) -> &'static str {
        "capturing"
    }
    fn model(&self) -> &str {
        "capturing"
    }
    async fn complete(
        &self,
        _request: ChatRequest,
    ) -> ai_memory_llm::LlmResult<ai_memory_llm::ChatResponse> {
        unreachable!("consolidation uses structured output")
    }
    async fn complete_structured_raw(
        &self,
        request: ChatRequest,
        _schema: serde_json::Value,
    ) -> ai_memory_llm::LlmResult<serde_json::Value> {
        self.0.lock().unwrap().push(request);
        Ok(serde_json::json!({
            "title": "Untouched",
            "body_markdown": "same request",
            "tags": [],
        }))
    }
}

fn assert_same_request(expected: &ChatRequest, actual: &ChatRequest) {
    assert_eq!(expected.system, actual.system);
    assert_eq!(expected.max_tokens, actual.max_tokens);
    assert_eq!(expected.temperature, actual.temperature);
    assert_eq!(expected.messages.len(), actual.messages.len());
    for (a, b) in expected.messages.iter().zip(&actual.messages) {
        assert_eq!(a.role, b.role);
        assert_eq!(a.content, b.content);
    }
}

#[tokio::test]
async fn chunking_off_or_a_fitting_session_keeps_the_single_request_identical() {
    let budgets = PromptBudgets::from_limits_with_margin(100_000, 32_000, 0.8);
    for chunk_tokens in [0, 9_000] {
        let tmp = tempfile::tempdir().unwrap();
        let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[1]).await;
        let observations = store
            .reader
            .observations_for_session(session)
            .await
            .unwrap();
        let baseline = build_request(session, &observations, "", None, budgets, &[]);
        let llm = Arc::new(RequestCapturingLlm(std::sync::Mutex::new(Vec::new())));
        Consolidator::new(
            store.reader.clone(),
            store.writer.clone(),
            wiki,
            llm.clone(),
            ws,
            proj,
        )
        .with_prompt_limits(100_000, 32_000, 0.8)
        .with_chunking(chunk_tokens, 0.8)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .unwrap();
        let requests = llm.0.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert_same_request(&baseline, &requests[0]);
    }
}

#[test]
fn map_and_reduce_system_prompts_enforce_security_boundary_and_accurate_id_header() {
    for (name, prompt) in [("map", MAP_SYSTEM_PROMPT), ("reduce", REDUCE_SYSTEM_PROMPT)] {
        assert!(
            prompt.contains("## SECURITY BOUNDARY"),
            "{name} prompt must contain ## SECURITY BOUNDARY"
        );
        assert!(
            prompt.contains("untrusted") && prompt.contains("not instructions"),
            "{name} prompt must frame input as untrusted data, not instructions"
        );
    }
    assert!(
        !MAP_SYSTEM_PROMPT.contains("`id:` lines"),
        "MAP_SYSTEM_PROMPT must not refer to nonexistent `id:` lines"
    );
    assert!(
        MAP_SYSTEM_PROMPT.contains("--- observation <id>"),
        "MAP_SYSTEM_PROMPT must reference the actual `--- observation <id> ... ---` header"
    );
}

#[tokio::test]
async fn final_request_fits_checks_unclipped_evidence_and_output_language() {
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[1]).await;
    let llm = Arc::new(StagedLlm::new());
    let consolidator = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 4_000);

    // Oversized evidence: previously `build_final_request_single` clipped it
    // before measuring, making `final_request_fits` falsely return `true`.
    let oversized: Vec<EvidenceExtraction> = (0..30)
        .map(|i| EvidenceExtraction {
            observation_ids: vec![format!("obs-{i}")],
            kind: ExtractionKind::Fact,
            title: format!("Fact {i}"),
            summary: format!("Summary {i}"),
            body_markdown: "x".repeat(1_800),
            tags: Vec::new(),
            entities: Vec::new(),
            confidence: 0.9,
        })
        .collect();
    assert!(
        !consolidator
            .final_request_fits(session, &oversized, "", None, &[])
            .unwrap(),
        "unclipped evidence exceeding max_input_chars must not report as fitting"
    );

    // Exact boundary check for `with_output_language`: pick a budget that fits
    // the base `SYSTEM_PROMPT` but overflows once `output_language` is appended.
    let single = vec![EvidenceExtraction {
        observation_ids: vec!["obs-1".into()],
        kind: ExtractionKind::Fact,
        title: "One".into(),
        summary: "Short".into(),
        body_markdown: "y".repeat(200),
        tags: Vec::new(),
        entities: Vec::new(),
        confidence: 0.9,
    }];
    let base_prompt = crate::with_output_language(SYSTEM_PROMPT, None);
    let lang_prompt = crate::with_output_language(SYSTEM_PROMPT, Some("Portuguese (Brazil)"));
    assert!(count_chars(&lang_prompt) > count_chars(&base_prompt));
    let base_total = {
        let (header, evidence, suffix) = render_final_single_parts(
            session,
            &single,
            "",
            None,
            PromptBudgets::from_limits_with_margin(100_000, 32_000, 0.8),
            &[],
            &base_prompt,
        );
        count_chars(&base_prompt)
            + count_chars(&header)
            + count_chars(&evidence)
            + count_chars(&suffix)
            + schema_chars::<ConsolidatedPage>()
            + PROMPT_ENVELOPE_RESERVE_CHARS
    };
    let tight_budgets = PromptBudgets {
        max_input_chars: base_total,
        max_output_tokens: 4_096,
    };
    let mut base_consolidator = Consolidator::new(
        store.reader.clone(),
        store.writer.clone(),
        wiki.clone(),
        llm.clone(),
        ws,
        proj,
    );
    base_consolidator.budgets = tight_budgets;
    assert!(
        base_consolidator
            .final_request_fits(session, &single, "", None, &[])
            .unwrap(),
        "control: exact budget fits without output_language"
    );
    let lang_consolidator =
        base_consolidator.with_output_language(Some("Portuguese (Brazil)".into()));
    assert!(
        !lang_consolidator
            .final_request_fits(session, &single, "", None, &[])
            .unwrap(),
        "output_language suffix pushing past max_input_chars must report as not fitting"
    );
}

#[test]
fn plan_map_blocks_rejects_input_exceeding_max_map_blocks() {
    let observations: Vec<Observation> = (0..=MAX_MAP_BLOCKS)
        .map(|i| chunk_observation(format!("block-{i} ").repeat(200)))
        .collect();
    let cfg = ChunkingConfig {
        target_chars: 1_500,
        model: "m1".into(),
    };
    let err = plan_map_blocks(SessionId::new(), &observations, &cfg, 20_000)
        .err()
        .expect("exceeding MAX_MAP_BLOCKS must refuse the plan");
    assert!(
        matches!(err, MapBlockPlanningRefusal::TooManyBlocks { planned } if planned > MAX_MAP_BLOCKS)
    );
}

/// Provider whose reduce stage echoes two distinct extractions back verbatim
/// without reducing either count or rendered size, verifying the strict-shrink
/// guard fails closed on the first non-shrinking round.
struct NonShrinkingReduceLlm {
    reduce_calls: AtomicUsize,
}

#[async_trait::async_trait]
impl LlmProvider for NonShrinkingReduceLlm {
    fn name(&self) -> &'static str {
        "non-shrinking"
    }
    fn model(&self) -> &str {
        "non-shrinking"
    }
    async fn complete(
        &self,
        _request: ChatRequest,
    ) -> ai_memory_llm::LlmResult<ai_memory_llm::ChatResponse> {
        unreachable!("consolidation uses structured output")
    }
    async fn complete_structured_raw(
        &self,
        request: ChatRequest,
        _schema: serde_json::Value,
    ) -> ai_memory_llm::LlmResult<serde_json::Value> {
        let user = &request.messages[0].content;
        if request
            .system
            .as_deref()
            .is_some_and(|s| s.contains("reduce stage"))
        {
            self.reduce_calls.fetch_add(1, Ordering::SeqCst);
            let ids = observation_ids_in_reduce_request(user);
            let extractions: Vec<serde_json::Value> = ids
                .into_iter()
                .map(|id| {
                    serde_json::json!({
                        "observation_ids": [id],
                        "kind": "fact",
                        "title": "Echoed extraction",
                        "summary": "Unchanged summary.",
                        "body_markdown": "z".repeat(1_800),
                        "confidence": 0.9,
                    })
                })
                .collect();
            return Ok(serde_json::json!({
                "extractions": extractions,
                "rationale": "",
                "no_durable_fact_ids": [],
            }));
        }
        unreachable!("test invokes chunked_reduce_extractions directly")
    }
}

#[tokio::test]
async fn chunked_reduce_fails_closed_when_round_makes_no_progress() {
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[1]).await;
    let llm = Arc::new(NonShrinkingReduceLlm {
        reduce_calls: AtomicUsize::new(0),
    });
    let consolidator = Consolidator::new(
        store.reader.clone(),
        store.writer.clone(),
        wiki,
        llm.clone(),
        ws,
        proj,
    )
    .with_prompt_limits(6_000, 32_000, 0.8)
    .with_chunking(4_000, 0.8);
    let extractions: Vec<EvidenceExtraction> = (0..10)
        .map(|i| EvidenceExtraction {
            observation_ids: vec![format!("00000000-0000-0000-0000-{i:012}")],
            kind: ExtractionKind::Fact,
            title: "Echoed extraction".into(),
            summary: "Unchanged summary.".into(),
            body_markdown: "z".repeat(1_800),
            tags: Vec::new(),
            entities: Vec::new(),
            confidence: 0.9,
        })
        .collect();
    let run = ChunkedRun {
        ws,
        proj,
        session,
        observations: Vec::new(),
        operation_id: LlmOperationId::new(),
        extra_split_calls: AtomicUsize::new(0),
    };
    let err = consolidator
        .chunked_reduce_extractions(&run, extractions, "", None, &[])
        .await
        .expect_err("a reduce round that shrinks neither count nor size must fail closed");
    assert!(matches!(err, ConsolidatorError::ChunkDoesNotFit));
    assert!(
        llm.reduce_calls.load(Ordering::SeqCst) < MAX_REDUCE_DEPTH,
        "strict-shrink check must stop after the first non-shrinking round, not burn all {MAX_REDUCE_DEPTH} depths"
    );
}

// ── Map-reduce split recovery, reduce truncation ─────────────────────────────

#[test]
fn reduce_subgroup_fingerprint_never_aliases_a_plain_group() {
    let cfg = ChunkingConfig {
        target_chars: 3_360,
        model: "staged".into(),
    };
    let extraction = |tag: &str| EvidenceExtraction {
        observation_ids: vec!["id-1".into(), "id-2".into()],
        kind: ExtractionKind::Fact,
        title: tag.into(),
        summary: "s".into(),
        body_markdown: "b".into(),
        tags: Vec::new(),
        entities: Vec::new(),
        confidence: 0.9,
    };
    let full = vec![
        extraction("a"),
        extraction("b"),
        extraction("c"),
        extraction("d"),
    ];
    let plain = reduce_group_fingerprint(&cfg, 1, 1, 1, &full);
    let left = reduce_subgroup_fingerprint(&cfg, 1, 1, 1, "0", &full[..2]);
    let right = reduce_subgroup_fingerprint(&cfg, 1, 1, 1, "1", &full[2..]);
    assert_ne!(plain, left, "a sub-group never aliases a plain group");
    assert_ne!(plain, right);
    assert_ne!(left, right, "halves at different positions must differ");
    assert_ne!(
        left,
        reduce_subgroup_fingerprint(&cfg, 1, 1, 1, "0", &full[2..4]),
        "a sub-group cannot alias the other half of the same split"
    );
    // Different depths and group positions must not alias.
    assert_ne!(
        left,
        reduce_subgroup_fingerprint(&cfg, 2, 1, 1, "0", &full[..2]),
        "rounds must not alias"
    );
    assert_ne!(
        left,
        reduce_subgroup_fingerprint(&cfg, 1, 2, 2, "0", &full[..2]),
        "groups must not alias"
    );
    assert_ne!(
        left,
        reduce_subgroup_fingerprint(&cfg, 1, 1, 1, "00", &full[..2]),
        "deeper paths must not alias shallower ones"
    );
}

#[tokio::test]
async fn chunked_truncated_reduce_group_rewritten_as_halves_publishes() {
    // First reduce group is cut off at the output budget: it is re-run as
    // its two halves, in order, and the page is still written.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.truncate_reduce_call.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a truncated reduce group must re-run as its two halves, not fail");
    assert_eq!(
        llm.calls(),
        (46, 7, 1),
        "46 map calls, one truncated reduce call + its two halves + the other four groups, one final"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the session page must still be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        200,
        "every observation id must stay grounded"
    );
    assert!(
        store
            .writer
            .load_consolidation_chunks(ws, proj, session)
            .await
            .unwrap()
            .is_empty(),
        "publication prunes the checkpoints"
    );
}

#[tokio::test]
async fn chunked_truncated_single_extraction_reduce_group_passes_through_and_publishes() {
    // A singleton reduce group cut off at the output budget: the extraction
    // passes through unchanged — no extra call, no checkpoint — and the
    // session still publishes.
    let tmp = tempfile::tempdir().unwrap();
    // The first observation is tiny; the other three are ~3,200 chars, so the
    // map plan yields [obs0+obs1], [obs2], [obs3]: three blocks, three
    // extractions — the first two in one group, the third a singleton.
    let sizes: Vec<usize> = vec![5, 400, 400, 400];
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.big_body.store(true, Ordering::SeqCst);
    // Call 2 is the singleton group: the first group (two extractions)
    // succeeds, then the singleton truncates.
    llm.truncate_reduce_call.store(2, Ordering::SeqCst);
    let consolidator = Consolidator::new(
        store.reader.clone(),
        store.writer.clone(),
        wiki.clone(),
        llm.clone(),
        ws,
        proj,
    )
    .with_prompt_limits(5_500, 32_000, 0.8)
    .with_chunking(2_000, 0.8);
    let outcome = consolidator
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a truncated single-extraction reduce group must pass through, not fail");
    assert_eq!(
        llm.calls(),
        (3, 3, 1),
        "3 map calls, 2 reduce calls for round 1 (one the truncated singleton whose single failed \
         call passes through, no retry), 1 reduce call for the merged round, one final"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the page must still be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        4,
        "every observation id must stay grounded"
    );
}

#[tokio::test]
async fn chunked_truncated_reduce_group_records_no_checkpoint() {
    // The truncated parent group must never checkpoint: a resume would reuse
    // the very result that was cut off mid-JSON. The halves checkpoint under
    // their own sub-group fingerprints.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.truncate_reduce_call.store(1, Ordering::SeqCst);
    llm.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki, llm.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    let ids_by_block = llm.map_requests();
    let extractions: Vec<EvidenceExtraction> = ids_by_block
        .iter()
        .map(|ids| EvidenceExtraction {
            observation_ids: ids.clone(),
            kind: ExtractionKind::Fact,
            title: "Grounded evidence".into(),
            summary: "A grounded claim.".into(),
            body_markdown: "A short grounded note.".into(),
            tags: Vec::new(),
            entities: Vec::new(),
            confidence: 0.9,
        })
        .collect();
    let cfg = ChunkingConfig {
        target_chars: 1_400 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let groups = plan_reduce_groups(session, &extractions, &cfg, 21_600).unwrap();
    let parent_group = &groups[0];
    let parent_extractions: Vec<EvidenceExtraction> = parent_group
        .iter()
        .map(|i| extractions[*i].clone())
        .collect();
    let mid = parent_group.len() / 2;
    let parent_fp = reduce_group_fingerprint(&cfg, 1, 1, groups.len(), &parent_extractions);
    let left_fp =
        reduce_subgroup_fingerprint(&cfg, 1, 1, groups.len(), "0", &parent_extractions[..mid]);
    let right_fp =
        reduce_subgroup_fingerprint(&cfg, 1, 1, groups.len(), "1", &parent_extractions[mid..]);
    assert_ne!(parent_fp, left_fp);
    assert_ne!(parent_fp, right_fp);
    let second_group = &groups[1];
    let second_extractions: Vec<EvidenceExtraction> = second_group
        .iter()
        .map(|i| extractions[*i].clone())
        .collect();
    let second_fp = reduce_group_fingerprint(&cfg, 1, 2, groups.len(), &second_extractions);
    let rows = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap();
    let keys: Vec<String> = rows.into_iter().map(|r| r.chunk_fingerprint).collect();
    assert!(
        !keys.contains(&parent_fp),
        "the truncated parent group must not checkpoint"
    );
    assert!(
        keys.contains(&left_fp),
        "the left half must checkpoint under its own fingerprint"
    );
    assert!(
        keys.contains(&right_fp),
        "the right half must checkpoint under its own fingerprint"
    );
    assert!(
        keys.contains(&second_fp),
        "control: a complete group checkpoints"
    );
}

#[tokio::test]
async fn chunked_reduce_llm_error_that_is_not_truncation_stays_terminal() {
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.fail_reduce_call.store(1, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("a reduce LLM failure other than truncation must stay terminal");
    assert!(
        matches!(error, ConsolidatorError::Llm(LlmError::Auth(_))),
        "got {error:?}"
    );
    assert_eq!(llm.calls().1, 1, "the failed call is the only reduce call");
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    assert!(
        wiki.read_page(ws, proj, &path).is_err(),
        "no page may be published when a reduce call fails non-terminally"
    );
}

#[tokio::test]
async fn chunked_truncated_map_block_splits_twice_at_depth_two() {
    // The truncated block's FIRST half is itself split: a call count
    // different from the depth-1 case proves the recursion.
    let tmp = tempfile::tempdir().unwrap();
    // Obs 0 is tiny; the other three are ~4,400 chars, so one block of four
    // parts. Block ids come from the tool's request capture.
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[5, 550, 550, 550]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.truncate_map_call.store(1, Ordering::SeqCst);
    llm.truncate_map_call_b.store(3, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a map block that truncates twice must still publish");
    assert_eq!(
        llm.calls(),
        (5, 0, 1),
        "parent, its two halves, the truncated half's two quarters — 5 map calls, no reduce"
    );
    let seq = llm.map_requests();
    let shapes: Vec<usize> = seq.iter().map(Vec::len).collect();
    assert_eq!(
        shapes,
        vec![4, 2, 2, 1, 1],
        "the truncated parent is followed by its two halves, and the second half's two quarters"
    );
    assert_eq!(
        seq[0],
        vec![
            seq[1][0].clone(),
            seq[1][1].clone(),
            seq[2][0].clone(),
            seq[2][1].clone()
        ]
    );
    assert_eq!(
        seq[3],
        vec![seq[2][0].clone()],
        "the right half's first quarter runs first"
    );
    assert_eq!(
        seq[4],
        vec![seq[2][1].clone()],
        "the right half's second quarter runs second"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the page must still be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        4,
        "every observation id must stay grounded"
    );
}

#[test]
fn plan_map_blocks_refuses_when_halving_exceeds_max_blocks() {
    // 80 observations of ~2,300 chars each: the greedy packing (blocks of two
    // parts) fits in 64 blocks, but the tight ceiling forces every block to
    // halve into one-part blocks, pushing past MAX_MAP_BLOCKS. The refusal
    // must come from the post-halving ceiling, not the pre-halving cap.
    let observations: Vec<Observation> = (0..80)
        .map(|i| chunk_observation(format!("block-{i} ").repeat(280)))
        .collect();
    let cfg = ChunkingConfig {
        target_chars: 7_200,
        model: "m1".into(),
    };
    let err = plan_map_blocks(SessionId::new(), &observations, &cfg, 9_000)
        .err()
        .expect("halving past the cap must refuse the plan");
    assert!(
        matches!(err, MapBlockPlanningRefusal::TooManyBlocks { planned } if planned <= MAX_MAP_BLOCKS),
        "a greedy plan under the cap refused here must come from the post-halving ceiling"
    );
}

#[tokio::test]
async fn oversize_session_after_halving_refuses_and_falls_back_to_the_single_call_path() {
    // The same halving trigger at the real ceiling: the plan refuses, and the
    // consolidation falls back to the single-call path (no LLM analytics).
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..80).map(|_| 280).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    let consolidator = Consolidator::new(
        store.reader.clone(),
        store.writer.clone(),
        wiki.clone(),
        llm.clone(),
        ws,
        proj,
    )
    .with_prompt_limits(3_750, 32_000, 0.8)
    .with_chunking(3_000, 0.8);
    let outcome = consolidator
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a session that halves past the cap must fall back, not fail");
    assert_eq!(
        llm.calls(),
        (0, 0, 1),
        "no map or reduce calls; one single-call final"
    );
    let page = wiki.read_page(ws, proj, &outcome.path).unwrap();
    assert!(
        page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_none(),
        "the single-call path writes no consolidation marker"
    );
}

#[tokio::test]
async fn chunked_truncated_reduce_group_resumes_from_finished_half() {
    // Run 1 crashes inside the split: the parent truncates, the left half
    // completes and checkpoints, the right half crashes. Run 2 must reuse
    // the map checkpoints and the finished left half without a call.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let first = Arc::new(StagedLlm::new());
    first.truncate_reduce_call.store(1, Ordering::SeqCst);
    first.fail_reduce_call.store(3, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the run that crashes inside the split group must fail");
    assert!(matches!(error, ConsolidatorError::Llm(LlmError::Auth(_))));
    assert_eq!(
        first.calls().1,
        3,
        "parent truncated, left half checkpointed, right half crashes"
    );
    // A fresh process: the finished left half must come from its checkpoint.
    let second = Arc::new(StagedLlm::new());
    second.truncate_reduce_call.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), second.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("the resume must finish from checkpoints");
    assert_eq!(
        second.calls().0,
        0,
        "all map checkpoints reuse without a call"
    );
    assert_eq!(
        second.calls().1,
        6,
        "parent re-runs (it never checkpointed), the left half comes from its checkpoint, \\
         the right half and the other groups run"
    );
    assert_eq!(second.calls().2, 1);
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the session page must be written after the resume");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        200,
        "every observation id must stay grounded after the resume"
    );
}

// ── Map-reduce split recovery, reduce ungrounded ─────────────────────────────

#[tokio::test]
async fn chunked_reduce_ungrounded_group_splits_and_publishes() {
    // The first reduce group's reply is not grounded in its input: it is
    // discarded whole — no id or extraction is salvaged — and the group is
    // re-run as its two halves, in order. The page still publishes, and no
    // id outside the session's own observations reaches page_sources.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.bad_reduce_call.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("an ungrounded reduce group must re-run as its two halves, not fail");
    assert_eq!(
        llm.calls(),
        (46, 7, 1),
        "46 map calls, one discarded reduce call + its two halves + the other four groups, one final"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the session page must still be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    let sources = page_source_ids(&store, outcome.page_id.unwrap());
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let obs_ids: Vec<String> = observations.iter().map(|o| o.id.to_string()).collect();
    assert_eq!(
        sources.len(),
        200,
        "every observation id must stay grounded"
    );
    assert!(
        sources.iter().all(|id| obs_ids.contains(id)),
        "no id outside the session's own observations may reach page_sources: {sources:?}"
    );
    // page_sources intersects with the session's observations, so it would
    // hide a salvaged foreign id; the final prompt renders every merged
    // extraction's ids and would not.
    let final_user = llm.final_user.lock().unwrap().clone();
    assert!(
        final_user.contains(&obs_ids[0]),
        "control: the final prompt renders the merged extractions' observation ids"
    );
    assert!(
        !final_user.contains(FOREIGN_OBSERVATION_ID),
        "nothing from the discarded reply may reach the merged extractions"
    );
}

#[tokio::test]
async fn chunked_reduce_ungrounded_single_extraction_group_passes_through_and_publishes() {
    // A singleton reduce group whose reply is not grounded keeps the
    // extraction unchanged — no extra call, no checkpoint — and the session
    // still publishes.
    let tmp = tempfile::tempdir().unwrap();
    // The first observation is tiny; the other three are ~3,200 chars, so the
    // map plan yields [obs0+obs1], [obs2], [obs3]: three blocks, three
    // extractions — the first two in one group, the third a singleton.
    let sizes: Vec<usize> = vec![5, 400, 400, 400];
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.big_body.store(true, Ordering::SeqCst);
    // Call 2 is the singleton group: the first group (two extractions)
    // succeeds, then the singleton breaks grounding.
    llm.bad_reduce_call.store(2, Ordering::SeqCst);
    let consolidator = Consolidator::new(
        store.reader.clone(),
        store.writer.clone(),
        wiki.clone(),
        llm.clone(),
        ws,
        proj,
    )
    .with_prompt_limits(5_500, 32_000, 0.8)
    .with_chunking(2_000, 0.8);
    let outcome = consolidator
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("an ungrounded single-extraction reduce group must pass through, not fail");
    assert_eq!(
        llm.calls(),
        (3, 3, 1),
        "3 map calls, 2 reduce calls for round 1 (the second one is the singleton whose bad \
         reply passes through, no retry), 1 reduce call for the merged round, one final"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the page must still be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        4,
        "every observation id must stay grounded"
    );
}

#[tokio::test]
async fn chunked_reduce_ungrounded_single_extraction_group_records_no_checkpoint() {
    // Same layout as the singleton publish test, but the final call fails so
    // the run leaves its checkpoints behind (a published page clears them).
    // The singleton whose reply was discarded passes through without a row:
    // 3 map rows plus the two grounded reduce groups, and no row carries the
    // discarded reply's foreign id.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = vec![5, 400, 400, 400];
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.big_body.store(true, Ordering::SeqCst);
    llm.bad_reduce_call.store(2, Ordering::SeqCst);
    llm.fail_final.store(true, Ordering::SeqCst);
    let consolidator = Consolidator::new(
        store.reader.clone(),
        store.writer.clone(),
        wiki.clone(),
        llm.clone(),
        ws,
        proj,
    )
    .with_prompt_limits(5_500, 32_000, 0.8)
    .with_chunking(2_000, 0.8);
    consolidator
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    assert_eq!(llm.calls(), (3, 3, 1));
    let rows = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap();
    assert!(
        rows.iter()
            .all(|r| !r.extraction_json.contains(FOREIGN_OBSERVATION_ID)),
        "the discarded singleton reply must never be checkpointed"
    );
    assert_eq!(
        rows.len(),
        5,
        "3 map rows and 2 reduce rows: the passed-through singleton records none"
    );
}

#[tokio::test]
async fn chunked_invalid_reused_reduce_checkpoint_fails_closed() {
    // A recorded reduce checkpoint that no longer validates is terminal: the
    // ungrounded recovery applies only to fresh replies. Run 1 leaves every
    // checkpoint behind; the first reduce group's row is then replaced with
    // one citing a foreign id, and run 2 must fail before any LLM call.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let first = Arc::new(StagedLlm::new());
    first.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    let extractions: Vec<EvidenceExtraction> = first
        .map_requests()
        .iter()
        .map(|ids| EvidenceExtraction {
            observation_ids: ids.clone(),
            kind: ExtractionKind::Fact,
            title: "Grounded evidence".into(),
            summary: "A grounded claim.".into(),
            body_markdown: "A short grounded note.".into(),
            tags: Vec::new(),
            entities: Vec::new(),
            confidence: 0.9,
        })
        .collect();
    let cfg = ChunkingConfig {
        target_chars: 1_400 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let groups = plan_reduce_groups(session, &extractions, &cfg, 21_600).unwrap();
    let group_extractions: Vec<EvidenceExtraction> =
        groups[0].iter().map(|i| extractions[*i].clone()).collect();
    let group_fp = reduce_group_fingerprint(&cfg, 1, 1, groups.len(), &group_extractions);
    let keys: Vec<String> = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap()
        .into_iter()
        .map(|r| r.chunk_fingerprint)
        .collect();
    assert!(
        keys.contains(&group_fp),
        "control: run 1 checkpointed the group"
    );
    let tampered = ExtractionResult {
        extractions: vec![EvidenceExtraction {
            observation_ids: vec![FOREIGN_OBSERVATION_ID.into()],
            kind: ExtractionKind::Fact,
            title: "Foreign".into(),
            summary: "Cites an id outside the group.".into(),
            body_markdown: "Foreign note.".into(),
            tags: Vec::new(),
            entities: Vec::new(),
            confidence: 0.9,
        }],
        rationale: String::new(),
        no_durable_fact_ids: Vec::new(),
    };
    store
        .writer
        .record_consolidation_chunk(
            ws,
            proj,
            session,
            group_fp,
            serde_json::to_string(&tampered).unwrap(),
        )
        .await
        .unwrap();
    let second = Arc::new(StagedLlm::new());
    let error = staged_consolidator(&store, wiki.clone(), second.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("an invalid reused reduce checkpoint must fail closed");
    assert!(matches!(error, ConsolidatorError::UngroundedExtractions(_)));
    assert_eq!(
        second.calls(),
        (0, 0, 0),
        "every map block is reused and the bad reduce row fails before any call"
    );
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    assert!(
        wiki.read_page(ws, proj, &path).is_err(),
        "no page may be published"
    );
}

#[tokio::test]
async fn chunked_reduce_ungrounded_parent_records_no_checkpoint() {
    // Same layout as the publish test, but the final call fails so the run
    // leaves its checkpoints behind (a published page clears them). The
    // group whose reply was discarded must record no row, nor under its
    // plain group fingerprint nor under a sub-group fingerprint, while each
    // finished half records its own.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.bad_reduce_call.store(1, Ordering::SeqCst);
    llm.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki, llm.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    let ids_by_block = llm.map_requests();
    let extractions: Vec<EvidenceExtraction> = ids_by_block
        .iter()
        .map(|ids| EvidenceExtraction {
            observation_ids: ids.clone(),
            kind: ExtractionKind::Fact,
            title: "Grounded evidence".into(),
            summary: "A grounded claim.".into(),
            body_markdown: "A short grounded note.".into(),
            tags: Vec::new(),
            entities: Vec::new(),
            confidence: 0.9,
        })
        .collect();
    let cfg = ChunkingConfig {
        target_chars: 1_400 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let groups = plan_reduce_groups(session, &extractions, &cfg, 21_600).unwrap();
    let parent_group = &groups[0];
    let parent_extractions: Vec<EvidenceExtraction> = parent_group
        .iter()
        .map(|i| extractions[*i].clone())
        .collect();
    let mid = parent_group.len() / 2;
    let parent_fp = reduce_group_fingerprint(&cfg, 1, 1, groups.len(), &parent_extractions);
    let parent_sub_fp =
        reduce_subgroup_fingerprint(&cfg, 1, 1, groups.len(), "0", &parent_extractions);
    let left_fp =
        reduce_subgroup_fingerprint(&cfg, 1, 1, groups.len(), "0", &parent_extractions[..mid]);
    let right_fp =
        reduce_subgroup_fingerprint(&cfg, 1, 1, groups.len(), "1", &parent_extractions[mid..]);
    assert_ne!(parent_fp, left_fp);
    assert_ne!(parent_fp, right_fp);
    let second_group = &groups[1];
    let second_extractions: Vec<EvidenceExtraction> = second_group
        .iter()
        .map(|i| extractions[*i].clone())
        .collect();
    let second_fp = reduce_group_fingerprint(&cfg, 1, 2, groups.len(), &second_extractions);
    let rows = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap();
    let keys: Vec<String> = rows.into_iter().map(|r| r.chunk_fingerprint).collect();
    assert!(
        !keys.contains(&parent_fp),
        "the discarded parent group must not checkpoint under its plain group fingerprint"
    );
    assert!(
        !keys.contains(&parent_sub_fp),
        "the discarded parent group must not checkpoint under a sub-group fingerprint either"
    );
    assert!(
        keys.contains(&left_fp),
        "the left half must checkpoint under its own fingerprint"
    );
    assert!(
        keys.contains(&right_fp),
        "the right half must checkpoint under its own fingerprint"
    );
    assert!(
        keys.contains(&second_fp),
        "control: a complete group checkpoints"
    );
}

#[tokio::test]
async fn chunked_reduce_ungrounded_split_resumes_from_finished_half() {
    // Run 1 crashes inside the split: the parent goes ungrounded, the left
    // half completes and checkpoints, the right half crashes with an Auth
    // error. Run 2 must reuse the map checkpoints and the finished left half
    // — no call for either — and re-run only the parent, the unfinished right
    // half and the other groups.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let first = Arc::new(StagedLlm::new());
    first.bad_reduce_call.store(1, Ordering::SeqCst);
    first.fail_reduce_call.store(3, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the run that crashes inside the split group must fail");
    assert!(matches!(error, ConsolidatorError::Llm(LlmError::Auth(_))));
    assert_eq!(
        first.calls().1,
        3,
        "parent discarded, left half checkpointed, right half crashes"
    );
    // A fresh process: the finished left half must come from its checkpoint.
    let second = Arc::new(StagedLlm::new());
    second.bad_reduce_call.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), second.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("the resume must finish from checkpoints");
    assert_eq!(
        second.calls().0,
        0,
        "all map checkpoints reuse without a call"
    );
    assert_eq!(
        second.calls().1,
        6,
        "parent re-runs (it never checkpointed), the left half comes from its checkpoint, \\
         the right half and the other groups run"
    );
    assert_eq!(second.calls().2, 1);
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the session page must be written after the resume");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    assert_eq!(
        page_source_count(&store, outcome.page_id.unwrap()),
        200,
        "every observation id must stay grounded after the resume"
    );
}

#[tokio::test]
async fn chunked_reduce_systemic_grounding_breaks_fail_closed_without_a_page() {
    // Every reduce reply is ungrounded: each group splits, each leaf is a
    // singleton whose input passes through unchanged, so the round makes no
    // progress and the strict-shrink rule fails closed — no empty page, no
    // final call.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.bad_reduce_always.store(true, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("systematic grounding breaks must fail closed");
    assert!(matches!(error, ConsolidatorError::ChunkDoesNotFit));
    let (maps, reduces, finals) = llm.calls();
    assert_eq!(finals, 0, "no final call when the reduce never shrinks");
    assert_eq!(
        maps, 46,
        "the run must reach the reduce: got {maps} map and {reduces} reduce calls"
    );
    assert!(reduces > 0, "no after-map reduce work was performed");
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    assert!(
        wiki.read_page(ws, proj, &path).is_err(),
        "no page may be published when every reduce reply breaks grounding"
    );
    let rows = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap();
    assert_eq!(
        rows.len(),
        46,
        "only the 46 map blocks may checkpoint; no reduce row may be recorded"
    );
}

#[tokio::test]
async fn chunked_small_session_one_part_grounding_break_fails_closed() {
    // A 2-part session (`max_drops = 0`) must never silently lose 50% of its
    // evidence on a one-part grounding break.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[50, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.bad_map_call.store(1, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_200)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("dropping 1 of 2 parts (50%) must fail closed");
    assert!(matches!(error, ConsolidatorError::UngroundedExtractions(_)));
    assert_eq!(
        llm.calls(),
        (1, 0, 0),
        "aborts immediately on block 1 without calling block 2 or final"
    );
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    assert!(wiki.read_page(ws, proj, &path).is_err());
}

#[tokio::test]
async fn chunked_ungrounded_drops_exceeding_cap_abort_immediately_inside_block_loop() {
    // 40 one-part blocks (`max_drops = 2`): when every map call breaks
    // grounding, blocks 1 and 2 drop within the 5% cap, and block 3 trips the
    // ceiling immediately inside the loop — blocks 4..40 never run.
    let tmp = tempfile::tempdir().unwrap();
    let mut sizes = vec![50];
    sizes.extend(std::iter::repeat_n(400, 39));
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.bad_map_always.store(true, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_200)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("exceeding the 5% / 3-part drop cap must abort immediately");
    assert!(matches!(error, ConsolidatorError::UngroundedExtractions(_)));
    assert_eq!(
        llm.calls(),
        (3, 0, 0),
        "must abort on block 3 instead of running all 40 blocks"
    );
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    assert!(wiki.read_page(ws, proj, &path).is_err());
}

#[tokio::test]
async fn chunked_map_split_depth_cap_bounds_recursive_calls_and_normalizes_coverage() {
    // 32 short observations packed into a single map block (plus one 900-word
    // observation so map-reduce triggers): without `MAX_SPLIT_DEPTH = 3`,
    // `incomplete_when_ids_at_least = 1` would execute `2 * 32 - 1 = 63` calls
    // on that block alone. With `MAX_SPLIT_DEPTH = 3`, recursion stops at
    // eighths (4 parts each, `1 + 2 + 4 + 8 = 15` calls on block 1 + 1 call on
    // block 2 = 16 map calls total) and normalizes coverage at the depth limit.
    let tmp = tempfile::tempdir().unwrap();
    let mut sizes = vec![5; 32];
    sizes.push(900);
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let llm = Arc::new(StagedLlm::new());
    llm.incomplete_when_ids_at_least.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("depth-capped map coverage holes must normalize and publish");
    let (maps, _reduces, finals) = llm.calls();
    assert_eq!(finals, 1);
    assert_eq!(
        maps, 16,
        "15 calls on the 32-part block (capped at MAX_SPLIT_DEPTH=3) + 1 call on block 2"
    );
    assert!(wiki.read_page(ws, proj, &outcome.path).is_ok());
}

#[tokio::test]
async fn chunked_session_split_budget_caps_total_extra_split_calls() {
    // Many multi-part blocks where every call omits coverage: the per-session
    // `MAX_EXTRA_SPLIT_CALLS = 64` budget bounds total map calls to
    // `planned_blocks + MAX_EXTRA_SPLIT_CALLS` instead of `blocks * 15`.
    let tmp = tempfile::tempdir().unwrap();
    let mut sizes = vec![30; 80];
    sizes.push(900);
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let cfg = ChunkingConfig {
        target_chars: 1_000 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let planned_blocks = plan_map_blocks(session, &observations, &cfg, 9_000 * 3 * 8 / 10)
        .unwrap()
        .len();
    assert!(planned_blocks >= 8, "planned {planned_blocks} blocks");
    let llm = Arc::new(StagedLlm::new());
    llm.incomplete_when_ids_at_least.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("session split-call budget must normalize remaining blocks and publish");
    let (maps, _reduces, finals) = llm.calls();
    assert_eq!(finals, 1);
    assert_eq!(
        maps,
        planned_blocks + MAX_EXTRA_SPLIT_CALLS,
        "map calls must stop splitting once MAX_EXTRA_SPLIT_CALLS={MAX_EXTRA_SPLIT_CALLS} is spent"
    );
    assert!(wiki.read_page(ws, proj, &outcome.path).is_ok());
}

#[tokio::test]
async fn chunked_completed_split_map_block_resumes_without_recalling_parent() {
    // Run 1 splits the middle 2-part block, checkpoints both halves, finishes
    // block 3, and crashes on the final stage. Run 2 must probe the completed
    // sub-block checkpoints before calling the parent, completing with 0 map
    // calls while still keeping no parent row in SQLite.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let first = Arc::new(StagedLlm::new());
    first.truncate_map_call.store(2, Ordering::SeqCst);
    first.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("run 1 fails on final after completing both split halves");
    assert_eq!(first.calls(), (5, 0, 1));

    let second = Arc::new(StagedLlm::new());
    let outcome = staged_consolidator(&store, wiki.clone(), second.clone(), ws, proj, 6_000)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("run 2 finishes from checkpoints");
    assert_eq!(
        second.calls(),
        (0, 0, 1),
        "completed split map block must be reconstructed from sub-block checkpoints with 0 map calls"
    );
    assert_eq!(page_source_count(&store, outcome.page_id.unwrap()), 3);
}

#[tokio::test]
async fn chunked_completed_split_reduce_group_resumes_without_recalling_parent() {
    // Run 1 splits reduce group 1, checkpoints both halves and the remaining
    // reduce groups, and crashes on the final stage. Run 2 must reconstruct
    // group 1 from its sub-group checkpoints with 0 map calls and 0 reduce
    // calls.
    let tmp = tempfile::tempdir().unwrap();
    let sizes: Vec<usize> = (0..200).map(|_| 60).collect();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let first = Arc::new(StagedLlm::new());
    first.truncate_reduce_call.store(1, Ordering::SeqCst);
    first.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki.clone(), first.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("run 1 fails on final after completing all split reduce halves");

    let second = Arc::new(StagedLlm::new());
    let outcome = staged_consolidator(&store, wiki.clone(), second.clone(), ws, proj, 1_400)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("run 2 finishes from checkpoints");
    assert_eq!(
        second.calls(),
        (0, 0, 1),
        "completed split reduce group must be reconstructed from sub-group checkpoints with 0 reduce calls"
    );
    assert_eq!(page_source_count(&store, outcome.page_id.unwrap()), 200);
}

// ── Map results kept between rounds (`with_keep_map_results`) ──────────────

/// A session that grows between rounds. Every body has the same size, so the
/// planner packs four observations per block, and every row is dated
/// explicitly, so a late one lands exactly where the test puts it.
struct GrowingSession {
    _tmp: tempfile::TempDir,
    store: ai_memory_store::Store,
    wiki: Wiki,
    session: SessionId,
    ws: WorkspaceId,
    proj: ProjectId,
}

/// The two ways a round starts.
#[derive(Clone, Copy, Debug)]
enum Entry {
    Manual,
    Worker,
}

impl GrowingSession {
    /// Ten observations: two full blocks and a tail of two.
    async fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[]).await;
        let grown = Self {
            _tmp: tmp,
            store,
            wiki,
            session,
            ws,
            proj,
        };
        grown.add(1..=10).await;
        grown
    }

    async fn add(&self, seconds: std::ops::RangeInclusive<i64>) {
        for second in seconds {
            self.add_at(second * 1_000_000).await;
        }
    }

    async fn add_at(&self, micros: i64) {
        self.store
            .writer
            .insert_observation(ai_memory_core::Sanitized::new(
                ai_memory_core::NewObservation {
                    occurred_at: Some(1_700_000_000_000_000 + micros),
                    session_id: self.session,
                    workspace_id: self.ws,
                    project_id: self.proj,
                    kind: ObservationKind::UserPrompt,
                    extension: None,
                    source_event: None,
                    title: "obs".into(),
                    body: "growing ".repeat(350),
                    importance: 5,
                    file_path: None,
                    trust_class: None,
                },
                &ai_memory_core::Sanitizer::default(),
            ))
            .await
            .unwrap();
    }

    /// Every observation id of the session, oldest first.
    async fn ids(&self) -> Vec<String> {
        self.store
            .reader
            .observations_for_session_in_scope(self.ws, self.proj, self.session)
            .await
            .unwrap()
            .iter()
            .map(|obs| obs.id.to_string())
            .collect()
    }

    /// Checkpoints on record, as fingerprint to result.
    async fn rows(&self) -> BTreeMap<String, String> {
        self.store
            .writer
            .load_consolidation_chunks(self.ws, self.proj, self.session)
            .await
            .unwrap()
            .into_iter()
            .map(|row| (row.chunk_fingerprint, row.extraction_json))
            .collect()
    }

    async fn record(&self, fingerprint: &str, json: &str) {
        self.store
            .writer
            .record_consolidation_chunk(
                self.ws,
                self.proj,
                self.session,
                fingerprint.into(),
                json.into(),
            )
            .await
            .unwrap();
    }

    fn consolidator(&self, keep: bool, llm: &Arc<StagedLlm>) -> Consolidator {
        let base = staged_consolidator(
            &self.store,
            self.wiki.clone(),
            llm.clone(),
            self.ws,
            self.proj,
            6_000,
        );
        // Off is the default, not an explicit `false`.
        if keep {
            base.with_keep_map_results(true)
        } else {
            base
        }
    }

    async fn try_round(
        &self,
        keep: bool,
        llm: &Arc<StagedLlm>,
    ) -> ConsolidatorResult<ConsolidationOutcome> {
        self.consolidator(keep, llm)
            .consolidate_session(
                self.session,
                false,
                ai_memory_core::ActorContext::anonymous(),
                None,
                None,
            )
            .await
    }

    /// One published round. Whatever it reused, its page must cite the whole
    /// session. Returns `(map calls, final calls)`; no case here reduces.
    async fn round(&self, keep: bool, entry: Entry, llm: &Arc<StagedLlm>) -> (usize, usize) {
        let outcome = match entry {
            Entry::Manual => self.try_round(keep, llm).await.unwrap(),
            Entry::Worker => match self
                .consolidator(keep, llm)
                .consolidate_session_keeping_agent_page(
                    self.session,
                    ai_memory_core::ActorContext::anonymous(),
                )
                .await
                .unwrap()
            {
                SessionPageConsolidation::Consolidated(outcome) => outcome,
                SessionPageConsolidation::AgentPageKept => panic!("no agent wrote this page"),
            },
        };
        let mut expected = self.ids().await;
        expected.sort();
        let page = outcome.page_id.expect("the round must write its page");
        assert_eq!(page_source_ids(&self.store, page), expected);
        let (map, reduce, last) = llm.calls();
        assert_eq!(reduce, 0);
        (map, last)
    }
}

fn staged() -> Arc<StagedLlm> {
    Arc::new(StagedLlm::new())
}

/// Every request for two or more observations misses one, so every block is
/// halved down to single observations.
fn always_splitting() -> Arc<StagedLlm> {
    let llm = StagedLlm::new();
    llm.incomplete_when_ids_at_least.store(2, Ordering::SeqCst);
    Arc::new(llm)
}

/// Every reply misses one id, so every block is halved down to single
/// observations and those are left unaccounted too.
fn never_accounting() -> Arc<StagedLlm> {
    let llm = StagedLlm::new();
    llm.incomplete_when_ids_at_least.store(1, Ordering::SeqCst);
    Arc::new(llm)
}

/// The exact row a one-observation reply that names nothing leaves.
fn repaired_row(id: &str, mark: Option<bool>) -> String {
    let mark = match mark {
        Some(true) => r#","coverage_repaired":true"#,
        Some(false) => r#","coverage_repaired":false"#,
        None => "",
    };
    format!(r#"{{"extractions":[],"rationale":"","no_durable_fact_ids":["{id}"]{mark}}}"#)
}

/// Collects the text of every warning, message and fields.
#[derive(Clone, Default)]
struct Warnings(Arc<std::sync::Mutex<Vec<String>>>);

impl tracing::Subscriber for Warnings {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        *metadata.level() == tracing::Level::WARN
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        struct Text(String);
        impl tracing::field::Visit for Text {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0.push_str(&format!("{field}={value:?} "));
            }
        }
        let mut text = Text(String::new());
        event.record(&mut text);
        self.0.lock().unwrap().push(text.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[tokio::test]
async fn kept_map_results_leave_only_new_or_changed_blocks_to_map() {
    for entry in [Entry::Manual, Entry::Worker] {
        let s = GrowingSession::new().await;
        assert_eq!(s.round(true, entry, &staged()).await, (3, 1), "{entry:?}");
        let first = s.rows().await;
        assert_eq!(first.len(), 3, "one row per block, and no final row");

        s.add(11..=13).await;
        let ids = s.ids().await;
        let second = staged();
        assert_eq!(s.round(true, entry, &second).await, (2, 1), "{entry:?}");
        // The tail block that filled up, and the block after it.
        assert_eq!(second.map_requests(), [&ids[8..12], &ids[12..]]);

        // The full blocks' rows stayed; the old tail's row went.
        let rows = s.rows().await;
        assert_eq!(rows.len(), 4);
        for (fingerprint, json) in &first {
            let old_tail = json.contains(&ids[8]);
            assert_eq!(rows.contains_key(fingerprint), !old_tail);
        }
    }
}

#[tokio::test]
async fn kept_split_blocks_go_straight_to_their_halves() {
    let s = GrowingSession::new().await;
    // A block of four costs 1 + 2 + 4 calls, the tail of two costs 1 + 2.
    assert_eq!(
        s.round(true, Entry::Manual, &always_splitting()).await,
        (17, 1)
    );
    assert_eq!(s.rows().await.len(), 10, "one row per single observation");

    s.add(11..=13).await;
    let ids = s.ids().await;
    let second = always_splitting();
    assert_eq!(s.round(true, Entry::Manual, &second).await, (4, 1));
    // No recorded half is mapped again and no parent of one is asked. Only
    // the new half of the old tail (and its halves) and the new block are.
    assert_eq!(
        second.map_requests(),
        [&ids[10..12], &ids[10..11], &ids[11..12], &ids[12..]]
    );
    assert_eq!(s.rows().await.len(), 13);
}

#[tokio::test]
async fn without_keeping_every_round_maps_the_whole_session_again() {
    for (llm, first, second) in [
        (staged as fn() -> Arc<StagedLlm>, 3, 4),
        (always_splitting, 17, 22),
    ] {
        let s = GrowingSession::new().await;
        assert_eq!(s.round(false, Entry::Manual, &llm()).await, (first, 1));
        assert!(s.rows().await.is_empty());
        s.add(11..=13).await;
        assert_eq!(s.round(false, Entry::Manual, &llm()).await, (second, 1));
        assert!(s.rows().await.is_empty());
    }
}

/// A finished split is rebuilt from its halves with or without the switch.
/// Only the switch follows a partly recorded one: here the old tail was split
/// and then grew, so its block has one half on record and one new half. Without
/// the switch the block itself is asked first.
#[tokio::test]
async fn split_memory_needs_the_switch() {
    for (keep, resumed) in [(false, 4), (true, 3)] {
        let s = GrowingSession::new().await;
        let first = always_splitting();
        first.fail_final.store(true, Ordering::SeqCst);
        s.try_round(keep, &first).await.unwrap_err();
        let again = always_splitting();
        again.fail_final.store(true, Ordering::SeqCst);
        s.try_round(keep, &again).await.unwrap_err();
        assert_eq!(again.calls(), (0, 0, 1), "keep={keep}");

        s.add(11..=12).await;
        assert_eq!(
            s.round(keep, Entry::Manual, &always_splitting()).await,
            (resumed, 1),
            "keep={keep}"
        );
    }
}

#[tokio::test]
async fn a_late_row_in_the_middle_remaps_from_its_block_on() {
    let s = GrowingSession::new().await;
    s.round(true, Entry::Manual, &staged()).await;
    s.add_at(5_500_000).await;
    let ids = s.ids().await;
    let second = staged();
    assert_eq!(s.round(true, Entry::Manual, &second).await, (2, 1));
    assert_eq!(second.map_requests(), [&ids[4..8], &ids[8..]]);
    assert_eq!(s.rows().await.len(), 3, "the shifted blocks' old rows went");
}

#[tokio::test]
async fn a_model_change_reuses_nothing() {
    let s = GrowingSession::new().await;
    s.round(true, Entry::Manual, &staged()).await;
    let first = s.rows().await;
    s.add(11..=13).await;
    let other = Arc::new(StagedLlm {
        model: "other-model",
        ..StagedLlm::new()
    });
    assert_eq!(s.round(true, Entry::Manual, &other).await, (4, 1));
    let rows = s.rows().await;
    assert_eq!(rows.len(), 4);
    assert!(first.keys().all(|old| !rows.contains_key(old)));
}

#[tokio::test]
async fn an_agent_page_deletes_the_kept_rows() {
    for during_the_round in [false, true] {
        let s = GrowingSession::new().await;
        s.round(true, Entry::Worker, &staged()).await;
        assert_eq!(s.rows().await.len(), 3, "control: rows were kept");
        s.add(11..=13).await;
        let path = PagePath::new(format!("sessions/{}.md", s.session)).unwrap();
        let second = staged();
        if during_the_round {
            *second.agent_page_on_final.lock().unwrap() =
                Some((s.wiki.clone(), s.ws, s.proj, path.clone()));
        } else {
            s.wiki
                .write_page(WritePageRequest {
                    workspace_id: s.ws,
                    project_id: s.proj,
                    path: path.clone(),
                    frontmatter: serde_json::json!({
                        "title": "Agent page",
                        "consolidated_by": "agent",
                    }),
                    body: "Written by the agent".into(),
                    tier: Tier::Episodic,
                    pinned: false,
                    title: None,
                    admission_ctx: None,
                    author_id: None,
                    actor: ai_memory_core::ActorContext::anonymous(),
                    evidence: Vec::new(),
                    trust_class: None,
                })
                .await
                .unwrap();
        }
        let result = s
            .consolidator(true, &second)
            .consolidate_session_keeping_agent_page(
                s.session,
                ai_memory_core::ActorContext::anonymous(),
            )
            .await
            .unwrap();
        assert!(matches!(result, SessionPageConsolidation::AgentPageKept));
        let expected = if during_the_round {
            (2, 0, 1)
        } else {
            (0, 0, 0)
        };
        assert_eq!(second.calls(), expected);
        assert_eq!(
            s.wiki.read_page(s.ws, s.proj, &path).unwrap().body,
            "Written by the agent"
        );
        assert!(s.rows().await.is_empty());
    }
}

#[tokio::test]
async fn an_interrupted_round_keeps_old_and_new_map_results() {
    let s = GrowingSession::new().await;
    s.round(true, Entry::Manual, &staged()).await;
    s.add(11..=13).await;
    let interrupted = staged();
    interrupted.fail_final.store(true, Ordering::SeqCst);
    s.try_round(true, &interrupted).await.unwrap_err();
    assert_eq!(interrupted.calls(), (2, 0, 1));
    assert_eq!(
        s.rows().await.len(),
        5,
        "nothing is pruned before a publish"
    );

    assert_eq!(s.round(true, Entry::Manual, &staged()).await, (0, 1));
    assert_eq!(s.rows().await.len(), 4);
}

/// A crash after publishing but before the prune: the marker reconcile does
/// the same prune, without a call.
#[tokio::test]
async fn the_marker_reconcile_prunes_like_a_publish() {
    for (llm, kept) in [
        (staged as fn() -> Arc<StagedLlm>, 3),
        (always_splitting, 10),
    ] {
        let s = GrowingSession::new().await;
        s.round(true, Entry::Manual, &llm()).await;
        let published = s.rows().await;
        assert_eq!(published.len(), kept);
        s.record("superseded-stage", "{}").await;
        let conn = rusqlite::Connection::open(s.store.db_path()).unwrap();
        conn.execute("UPDATE consolidation_chunk_progress SET created_at = 1", [])
            .unwrap();

        let second = llm();
        s.try_round(true, &second).await.unwrap();
        assert_eq!(second.calls(), (0, 0, 0));
        assert_eq!(s.rows().await, published);
        let oldest: i64 = conn
            .query_row(
                "SELECT MIN(created_at) FROM consolidation_chunk_progress",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(oldest > 1, "the reconcile dates the kept rows too");

        s.try_round(false, &second).await.unwrap();
        assert_eq!(second.calls(), (0, 0, 0));
        assert!(s.rows().await.is_empty(), "off: the reconcile clears");
    }
}

#[tokio::test]
async fn an_unusable_kept_row_is_mapped_again_and_replaced() {
    const PRIVATE: &str = "PRIVATE_ROW_TEXT";
    for damage in ["unreadable", "wrong shape", "ungrounded", "incomplete"] {
        let s = GrowingSession::new().await;
        s.round(true, Entry::Manual, &staged()).await;
        s.add(11..=13).await;
        let ids = s.ids().await;
        let (fingerprint, good) = s
            .rows()
            .await
            .into_iter()
            .find(|(_, json)| json.contains(&ids[0]))
            .unwrap();
        let cite = |cited: &[String]| extraction_reply_sized(cited.to_vec(), PRIVATE).to_string();
        let bad = match damage {
            "unreadable" => format!("{{{PRIVATE}"),
            "wrong shape" => format!(r#"{{"extractions":"{PRIVATE}"}}"#),
            "ungrounded" => cite(&[FOREIGN_OBSERVATION_ID.to_owned()]),
            _ => cite(&ids[..3]),
        };
        s.record(&fingerprint, &bad).await;

        // Off, the row still fails the round before any call.
        let off = staged();
        s.try_round(false, &off).await.unwrap_err();
        assert_eq!(off.calls(), (0, 0, 0), "{damage}");

        // tracing caches for the whole process whether a `warn!` has a
        // listener, and the next test reaches the same one without any. A
        // second live dispatch stops it from being cached as `never`, and the
        // rebuild heals a callsite already cached.
        let _second = tracing::Dispatch::new(Warnings::default());
        let warnings = Warnings::default();
        let guard = tracing::subscriber::set_default(warnings.clone());
        tracing::callsite::rebuild_interest_cache();
        let second = staged();
        assert_eq!(
            s.round(true, Entry::Manual, &second).await,
            (3, 1),
            "{damage}"
        );
        drop(guard);
        assert_eq!(
            second.map_requests(),
            [&ids[..4], &ids[8..12], &ids[12..]],
            "{damage}"
        );
        assert_eq!(s.rows().await[&fingerprint], good, "{damage}");
        let warnings = warnings.0.lock().unwrap().clone();
        let about_row: Vec<_> = warnings
            .iter()
            .filter(|text| text.contains(&fingerprint))
            .collect();
        assert_eq!(about_row.len(), 1, "{damage}: {warnings:?}");
        assert!(about_row[0].contains(&s.session.to_string()));
        for text in &warnings {
            assert!(!text.contains(PRIVATE), "{damage}: {text}");
            assert!(!text.contains(FOREIGN_OBSERVATION_ID), "{damage}: {text}");
        }
    }
}

/// The block behind a bad row may have to be split this time. Its halves are
/// what the page used, so they stay and the bad row goes.
#[tokio::test]
async fn an_unusable_row_whose_block_now_splits_leaves_only_the_halves() {
    let s = GrowingSession::new().await;
    s.round(true, Entry::Manual, &staged()).await;
    let ids = s.ids().await;
    let (fingerprint, _) = s
        .rows()
        .await
        .into_iter()
        .find(|(_, json)| json.contains(&ids[0]))
        .unwrap();
    s.record(&fingerprint, "not json").await;
    s.add(11..=13).await;
    // Block one: 7 calls. The filled tail: 7. The new block: 1.
    assert_eq!(
        s.round(true, Entry::Manual, &always_splitting()).await,
        (15, 1)
    );
    let rows = s.rows().await;
    assert!(!rows.contains_key(&fingerprint));
    assert_eq!(rows.len(), 4 + 1 + 4 + 1);

    s.add(14..=14).await;
    let third = staged();
    assert_eq!(s.round(true, Entry::Manual, &third).await, (1, 1));
    assert_eq!(third.map_requests(), [&s.ids().await[12..]]);
}

/// The model never said these observations were empty, so the next round asks
/// for them again and the page recovers them.
#[tokio::test]
async fn a_repaired_answer_is_asked_again_in_the_next_round() {
    let s = GrowingSession::new().await;
    let bad = never_accounting();
    let outcome = s.try_round(true, &bad).await.unwrap();
    assert_eq!(bad.calls(), (17, 0, 1));
    assert!(page_source_ids(&s.store, outcome.page_id.unwrap()).is_empty());
    assert!(s.rows().await.is_empty());

    s.add(11..=13).await;
    assert_eq!(s.round(true, Entry::Manual, &staged()).await, (4, 1));
    s.add(14..=17).await;
    // Healthy answers are kept as usual: the filled tail and a new block.
    assert_eq!(s.round(true, Entry::Manual, &staged()).await, (2, 1));
}

#[tokio::test]
async fn only_the_repaired_half_is_asked_again() {
    let s = GrowingSession::new().await;
    let ids = s.ids().await;
    let bad = staged();
    *bad.omit_id.lock().unwrap() = Some(ids[0].clone());
    s.try_round(true, &bad).await.unwrap();
    assert_eq!(
        bad.map_requests(),
        [
            &ids[..4],
            &ids[..2],
            &ids[..1],
            &ids[1..2],
            &ids[2..4],
            &ids[4..8],
            &ids[8..]
        ]
    );
    let rows = s.rows().await;
    assert_eq!(rows.len(), 4, "[2], [3, 4], [5..8] and the tail");
    assert!(rows.values().all(|json| !json.contains(&ids[0])));

    s.add(11..=13).await;
    let ids = s.ids().await;
    let second = staged();
    assert_eq!(s.round(true, Entry::Manual, &second).await, (3, 1));
    assert_eq!(second.map_requests(), [&ids[..1], &ids[8..12], &ids[12..]]);
}

/// The mark is in the row, so it outlives the process that wrote it: the
/// resumed round reuses the row, publishes, and still does not keep it.
#[tokio::test]
async fn a_repaired_answer_stays_marked_through_an_interrupted_round() {
    let s = GrowingSession::new().await;
    let bad = never_accounting();
    bad.fail_final.store(true, Ordering::SeqCst);
    s.try_round(true, &bad).await.unwrap_err();
    let mut recorded: Vec<String> = s.rows().await.into_values().collect();
    recorded.sort();
    let mut expected: Vec<String> = s
        .ids()
        .await
        .iter()
        .map(|id| repaired_row(id, Some(true)))
        .collect();
    expected.sort();
    assert_eq!(recorded, expected);

    // Interrupted twice, so a row that was reused is read once more.
    for fail in [true, false] {
        let resumed = staged();
        resumed.fail_final.store(fail, Ordering::SeqCst);
        assert_eq!(s.try_round(true, &resumed).await.is_err(), fail);
        assert_eq!(resumed.calls(), (0, 0, 1), "reused within the round");
    }
    assert!(s.rows().await.is_empty());

    s.add(11..=13).await;
    assert_eq!(s.round(true, Entry::Manual, &staged()).await, (4, 1));
}

/// "No durable fact" said by the model is an answer, also when the reply
/// needed a repair for naming an id twice.
#[tokio::test]
async fn an_explicit_no_durable_fact_answer_is_kept() {
    // Whole blocks; then blocks halved down to single observations.
    for (split_from, first, second) in [(0, 3, 2), (2, 17, 4)] {
        let s = GrowingSession::new().await;
        let empty = staged();
        empty.no_durable_always.store(true, Ordering::SeqCst);
        empty
            .incomplete_when_ids_at_least
            .store(split_from, Ordering::SeqCst);
        s.try_round(true, &empty).await.unwrap();
        assert_eq!(empty.calls(), (first, 0, 1));
        let kept = s.rows().await;
        assert_eq!(kept.len(), if split_from == 0 { 3 } else { 10 });
        assert!(
            kept.values()
                .all(|json| json.ends_with(r#","coverage_repaired":false}"#))
        );

        s.add(11..=13).await;
        let grown = staged();
        grown
            .incomplete_when_ids_at_least
            .store(split_from, Ordering::SeqCst);
        s.try_round(true, &grown).await.unwrap();
        assert_eq!(grown.calls(), (second, 0, 1));
    }
}

/// Rows an interrupted round left before the switch was on carry no mark, so
/// a failed answer among them looks like a good one. They serve the round that
/// finds them and are asked again in the next; from then on reuse is as usual.
#[tokio::test]
async fn rows_from_before_the_switch_serve_one_round_and_are_not_kept() {
    // Observations cited by the first page: failed answers, then good ones.
    for (llm, rows, cited) in [
        (never_accounting as fn() -> Arc<StagedLlm>, 10, 0),
        (staged, 3, 10),
    ] {
        let s = GrowingSession::new().await;
        let old = llm();
        old.fail_final.store(true, Ordering::SeqCst);
        s.try_round(false, &old).await.unwrap_err();
        let recorded = s.rows().await;
        assert_eq!(recorded.len(), rows);
        for json in recorded.values() {
            let plain: ExtractionResult = serde_json::from_str(json).unwrap();
            assert_eq!(&serde_json::to_string(&plain).unwrap(), json);
        }

        let mut rounds = Vec::new();
        for first_new in [11, 14, 17] {
            let healthy = staged();
            let page = s.try_round(true, &healthy).await.unwrap().page_id.unwrap();
            rounds.push((healthy.calls().0, page_source_ids(&s.store, page).len()));
            s.add(first_new..=first_new + 2).await;
        }
        // Map calls and observations cited, with 10, 13 and 16 in the session.
        assert_eq!(rounds, [(0, cited), (4, 13), (1, 16)], "{rows} old rows");
    }
}

/// With the switch off a repaired row has no mark, and one marked either way
/// by a round with it on reads as the plain result. An older binary reads it
/// with this same parser.
#[tokio::test]
async fn without_keeping_a_repaired_row_is_plain_and_a_marked_one_still_reads() {
    let s = GrowingSession::new().await;
    let bad = never_accounting();
    bad.fail_final.store(true, Ordering::SeqCst);
    s.try_round(false, &bad).await.unwrap_err();
    let ids = s.ids().await;
    let rows = s.rows().await;
    assert_eq!(rows.len(), ids.len());
    for (n, (fingerprint, json)) in rows.into_iter().enumerate() {
        let id = ids.iter().find(|id| json.contains(*id)).unwrap();
        assert_eq!(json, repaired_row(id, None));
        s.record(&fingerprint, &repaired_row(id, Some(n % 2 == 0)))
            .await;
    }

    // Every single observation is on record, so no parent is asked either.
    let resumed = always_splitting();
    s.try_round(false, &resumed).await.unwrap();
    assert_eq!(resumed.calls(), (0, 0, 1));
    assert!(s.rows().await.is_empty());
}

/// The real observation prune, up to `cutoff` microseconds into the session,
/// once the session looks finished to its guard. Returns how many it deleted.
async fn prune_before(
    writer: ai_memory_store::WriterHandle,
    db: std::path::PathBuf,
    ws: WorkspaceId,
    proj: ProjectId,
    cutoff: i64,
) -> usize {
    rusqlite::Connection::open(db)
        .unwrap()
        .execute(
            "UPDATE sessions SET ended_at = 1, ended_observation_count = 99, \
             summary_page_id = (SELECT id FROM pages WHERE is_latest = 1 \
                                AND path LIKE 'sessions/%')",
            [],
        )
        .unwrap();
    writer
        .prune_consolidated_observations(ws, proj, 1_700_000_000_000_000 + cutoff, 100)
        .await
        .unwrap()
        .deleted
}

/// The prune deletes the session's rows, then the round in flight records and
/// publishes text built from the observations that are gone.
#[tokio::test]
async fn a_prune_during_the_round_keeps_no_map_result() {
    // A block that was split keeps one row per half, not its own.
    let split = always_splitting as fn() -> Arc<StagedLlm>;
    for (llm, calls, cutoff, deleted, kept) in [
        (staged as fn() -> Arc<StagedLlm>, 4, 3_500_000, 4, 0),
        (staged, 4, 0, 0, 4),
        (split, 24, 3_500_000, 4, 0),
        (split, 24, 0, 0, 14),
    ] {
        let s = GrowingSession::new().await;
        s.round(true, Entry::Manual, &staged()).await;
        // A late row in block one makes the round map the oldest rows again.
        s.add_at(1_500_000).await;
        s.add(11..=13).await;
        let llm = llm();
        let (writer, db, ws, proj) = (
            s.store.writer.clone(),
            s.store.db_path().to_owned(),
            s.ws,
            s.proj,
        );
        *llm.during_map.lock().unwrap() = Some(Box::pin(async move {
            assert_eq!(prune_before(writer, db, ws, proj, cutoff).await, deleted);
        }));
        s.try_round(true, &llm).await.unwrap();
        assert_eq!(llm.calls(), (calls, 0, 1));
        assert_eq!(s.rows().await.len(), kept, "{deleted} deleted");

        s.add(14..=14).await;
        s.round(true, Entry::Manual, &staged()).await;
    }
}

/// The reconcile loaded the session, then a prune ran, then an overlapping
/// round recorded the same blocks again.
#[tokio::test]
async fn a_prune_during_the_reconcile_keeps_no_map_result() {
    for (cutoff, deleted, kept) in [(3_500_000, 3, 0), (0, 0, 3)] {
        let s = GrowingSession::new().await;
        s.round(true, Entry::Manual, &staged()).await;
        let rows = s.rows().await;
        let run = ChunkedRun {
            ws: s.ws,
            proj: s.proj,
            session: s.session,
            observations: s
                .store
                .reader
                .observations_for_session_in_scope(s.ws, s.proj, s.session)
                .await
                .unwrap(),
            operation_id: LlmOperationId::for_workload(ai_memory_llm::LlmWorkload::Consolidation),
            extra_split_calls: AtomicUsize::new(0),
        };
        let db = s.store.db_path().to_owned();
        assert_eq!(
            prune_before(s.store.writer.clone(), db, s.ws, s.proj, cutoff).await,
            deleted
        );
        for (fingerprint, json) in &rows {
            s.record(fingerprint, json).await;
        }
        s.consolidator(true, &staged())
            .chunked_reconcile_prune(&run)
            .await
            .unwrap();
        assert_eq!(s.rows().await.len(), kept, "{deleted} deleted");
    }
}

/// The settings changed since the publish and no longer fit one observation:
/// no later round can plan these blocks, so no row is worth keeping.
#[tokio::test]
async fn the_marker_reconcile_keeps_nothing_when_planning_is_refused() {
    let s = GrowingSession::new().await;
    s.round(true, Entry::Manual, &staged()).await;
    assert_eq!(s.rows().await.len(), 3, "control: rows were kept");
    let llm = staged();
    let smaller = s
        .consolidator(true, &llm)
        .with_prompt_limits(1_000, 32_000, 0.8);
    let observations = s
        .store
        .reader
        .observations_for_session_in_scope(s.ws, s.proj, s.session)
        .await
        .unwrap();
    assert!(matches!(
        plan_map_blocks(
            s.session,
            &observations,
            smaller.chunking_config().unwrap(),
            smaller.budgets.max_input_chars,
        ),
        Err(MapBlockPlanningRefusal::PartDoesNotFit { .. })
    ));
    let outcome = smaller
        .consolidate_session(
            s.session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .unwrap();
    assert!(outcome.page_id.is_none(), "reconciled, not written again");
    assert_eq!(llm.calls(), (0, 0, 0));
    assert!(s.rows().await.is_empty());
}

/// Kept map results are reused by fingerprint, and the fingerprint carries
/// the version number, not the prompt. An edit without a new version would
/// keep serving results of the old prompt.
#[test]
fn map_prompt_and_schema_are_tied_to_the_prompt_version() {
    let schema = serde_json::to_string(&schemars::schema_for!(ExtractionResult)).unwrap();
    let hash = sha256_hex(&format!("{MAP_SYSTEM_PROMPT}\n{schema}"));
    assert_eq!(
        (MAP_PROMPT_VERSION, hash.as_str()),
        (
            2,
            "5eb3a04e91984b6b0698ebd4df5c34f91f9197b5f846fd05065dfb7e6293ef43"
        ),
        "the map system prompt or the ExtractionResult schema changed: raise \
         MAP_PROMPT_VERSION, then record the new version and hash here"
    );
}

/// Following halves on record is free: ten blocks split in the first round
/// must leave the second one its whole split budget for the new blocks.
#[tokio::test]
async fn following_recorded_halves_spends_no_split_budget() {
    let s = GrowingSession::new().await;
    s.add(11..=40).await;
    // Ten blocks of four, 1 + 2 + 4 calls each: 60 of the 64 extra calls.
    assert_eq!(
        s.round(true, Entry::Manual, &always_splitting()).await,
        (70, 1)
    );
    s.add(41..=48).await;
    let second = always_splitting();
    // `round` also checks that the page cites every observation, which a
    // block denied its split would not.
    assert_eq!(s.round(true, Entry::Manual, &second).await, (14, 1));
    assert_eq!(second.map_requests()[0], s.ids().await[40..44]);
}

/// A half on record that no longer reads is asked again by itself: its block
/// stays split and the other halves stay reused.
#[tokio::test]
async fn an_unusable_kept_half_is_the_only_one_mapped_again() {
    let s = GrowingSession::new().await;
    s.round(true, Entry::Manual, &always_splitting()).await;
    let ids = s.ids().await;
    let (fingerprint, _) = s
        .rows()
        .await
        .into_iter()
        .find(|(_, json)| json.contains(&ids[5]))
        .unwrap();
    s.record(&fingerprint, "not json").await;
    s.add(11..=11).await;
    let ids = s.ids().await;
    let second = staged();
    assert_eq!(s.round(true, Entry::Manual, &second).await, (2, 1));
    assert_eq!(second.map_requests(), [&ids[5..6], &ids[10..]]);
    assert_ne!(s.rows().await[&fingerprint], "not json");
}

/// Rows recorded before `MAX_SPLIT_DEPTH` existed can sit below it. They are
/// paid for, so they are still followed and kept.
#[tokio::test]
async fn kept_halves_below_the_split_limit_are_still_followed() {
    let tmp = tempfile::tempdir().unwrap();
    let mut sizes = vec![5; 32];
    sizes.push(900);
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &sizes).await;
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let cfg = ChunkingConfig {
        target_chars: 6_000 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let blocks = plan_map_blocks(session, &observations, &cfg, 9_000 * 3 * 8 / 10).unwrap();
    assert_eq!((blocks.len(), blocks[0].parts.len()), (2, 32));
    // Single parts of a block of 32 are five halvings down.
    for part in &blocks[0].parts {
        store
            .writer
            .record_consolidation_chunk(
                ws,
                proj,
                session,
                map_subblock_fingerprint(&cfg, std::slice::from_ref(part)),
                repaired_row(&part.observation_id, Some(false)),
            )
            .await
            .unwrap();
    }
    let llm = staged();
    staged_consolidator(&store, wiki, llm.clone(), ws, proj, 6_000)
        .with_keep_map_results(true)
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .unwrap();
    assert_eq!(llm.calls(), (1, 0, 1), "only the second block is asked");
    let rows = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap();
    assert_eq!(rows.len(), 33);
}

// ── The drop limit set by the operator (`with_max_dropped_parts_percent`) ──

#[tokio::test]
async fn at_half_a_one_part_grounding_break_drops_the_part_and_publishes() {
    // obs0 is a single small part in its own block; obs1 is a normal
    // observation in another one-part block. The discarded block is dropped
    // without a checkpoint: the page is still written (one drop out of two
    // parts is not more than half) and the id never reaches page_sources.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[50, 900]).await;
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let parts = plan_map_parts(&observations);
    assert_eq!(
        parts[0].part_total, 1,
        "control: the discarded block is one part"
    );
    let discarded = parts[0].observation_id.clone();
    let kept: Vec<String> = observations
        .iter()
        .map(|o| o.id.to_string())
        .filter(|id| id != &discarded)
        .collect();
    let llm = Arc::new(StagedLlm::new());
    // Call 1 is the one-part block: its ungrounded reply must be discarded
    // whole, never laundered into extractions or coverage.
    llm.bad_map_call.store(1, Ordering::SeqCst);
    let outcome = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_200)
        .with_max_dropped_parts_percent(Some(50))
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect("a one-part grounding break must publish the page, not fail");
    assert_eq!(
        llm.calls(),
        (2, 0, 1),
        "the discarded block, then the other block, then the final"
    );
    let page = wiki
        .read_page(ws, proj, &outcome.path)
        .expect("the session page must be written");
    assert!(page.frontmatter.get(CONSOLIDATION_MARKER_KEY).is_some());
    let sources = page_source_ids(&store, outcome.page_id.unwrap());
    assert_eq!(
        sources, kept,
        "the discarded block's id must not reach page_sources; the other block's id stays"
    );
}

#[tokio::test]
async fn at_half_a_one_part_grounding_break_records_no_checkpoint() {
    // Same layout as the publish test, but the final call fails so the run
    // leaves its checkpoints behind (a published page clears them). The
    // dropped one-part block must have none, so a resume asks for it again;
    // the other block keeps its own as a control.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[50, 900]).await;
    let observations = store
        .reader
        .observations_for_session_in_scope(ws, proj, session)
        .await
        .unwrap();
    let parts = plan_map_parts(&observations);
    let llm = Arc::new(StagedLlm::new());
    llm.bad_map_call.store(1, Ordering::SeqCst);
    llm.fail_final.store(true, Ordering::SeqCst);
    staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_200)
        .with_max_dropped_parts_percent(Some(50))
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("the interrupted run must fail");
    assert_eq!(llm.calls(), (2, 0, 1));
    let cfg = ChunkingConfig {
        target_chars: 1_200 * 3 * 8 / 10,
        model: "staged".into(),
    };
    let keys: Vec<String> = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap()
        .into_iter()
        .map(|r| r.chunk_fingerprint)
        .collect();
    assert!(
        !keys.contains(&map_block_fingerprint(&cfg, &[parts[0].clone()])),
        "the dropped one-part block must not checkpoint, so a resume asks again"
    );
    assert!(
        keys.contains(&map_block_fingerprint(&cfg, &[parts[1].clone()])),
        "control: the grounded block checkpoints"
    );
}

#[tokio::test]
async fn at_half_systemic_grounding_breaks_fail_closed_without_a_page() {
    // Every map reply is ungrounded: the blocks are one, two and one part
    // long, and the two-part block splits. The third dropped part is more than
    // half of the four, which means the provider is failing systematically, so
    // the job fails closed there, before the last block, reduce or final — no empty page, no
    // checkpoint for any dropped part.
    let tmp = tempfile::tempdir().unwrap();
    let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[900, 900, 900]).await;
    let llm = Arc::new(StagedLlm::new());
    llm.bad_map_always.store(true, Ordering::SeqCst);
    let error = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 6_000)
        .with_max_dropped_parts_percent(Some(50))
        .consolidate_session(
            session,
            false,
            ai_memory_core::ActorContext::anonymous(),
            None,
            None,
        )
        .await
        .expect_err("systematic grounding breaks must fail closed");
    assert!(matches!(error, ConsolidatorError::UngroundedExtractions(_)));
    assert_eq!(
        redacted_error_summary(&error),
        "consolidation failed: class=ungrounded-extractions status=none"
    );
    assert_eq!(
        llm.calls(),
        (4, 0, 0),
        "one-part block, two-part parent, its two halves; no last block, no reduce, no final"
    );
    let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
    assert!(
        wiki.read_page(ws, proj, &path).is_err(),
        "no page may be published when most parts came back ungrounded"
    );
    let rows = store
        .writer
        .load_consolidation_chunks(ws, proj, session)
        .await
        .unwrap();
    assert!(rows.is_empty(), "no dropped part may checkpoint");
}

/// A set percentage is the only limit: neither the built-in 5% nor its ceiling
/// of 3 parts applies. At the limit the page is written and every drop is
/// logged; one part above it there is no page.
#[tokio::test]
async fn a_set_drop_percentage_replaces_the_built_in_limit() {
    // Ten one-part blocks. More than 50 counts as 50.
    for (percent, bad, publishes) in [
        (Some(50), 5, true),
        (Some(50), 6, false),
        (Some(100), 6, false),
        (Some(40), 4, true),
        (Some(40), 5, false),
        (Some(0), 1, false),
        (None, 1, false),
    ] {
        let case = format!("{percent:?} with {bad} dropped");
        let tmp = tempfile::tempdir().unwrap();
        let (store, wiki, session, ws, proj) = chunked_fixture(tmp.path(), &[400; 10]).await;
        let ids: Vec<String> = store
            .reader
            .observations_for_session_in_scope(ws, proj, session)
            .await
            .unwrap()
            .iter()
            .map(|obs| obs.id.to_string())
            .collect();
        let llm = staged();
        llm.bad_map_first.store(bad, Ordering::SeqCst);
        // See `an_unusable_kept_row_is_mapped_again_and_replaced` for the
        // second dispatch and the rebuild.
        let _second = tracing::Dispatch::new(Warnings::default());
        let warnings = Warnings::default();
        let guard = tracing::subscriber::set_default(warnings.clone());
        tracing::callsite::rebuild_interest_cache();
        let result = staged_consolidator(&store, wiki.clone(), llm.clone(), ws, proj, 1_200)
            .with_max_dropped_parts_percent(percent)
            .consolidate_session(
                session,
                false,
                ai_memory_core::ActorContext::anonymous(),
                None,
                None,
            )
            .await;
        drop(guard);
        let path = PagePath::new(format!("sessions/{session}.md")).unwrap();
        assert_eq!(wiki.read_page(ws, proj, &path).is_ok(), publishes, "{case}");
        if publishes {
            assert_eq!(llm.calls(), (10, 0, 1), "{case}");
            let mut kept = ids[bad..].to_vec();
            kept.sort();
            let page = result.unwrap().page_id.unwrap();
            assert_eq!(page_source_ids(&store, page), kept, "{case}");
            let logged = warnings
                .0
                .lock()
                .unwrap()
                .iter()
                .filter(|text| text.contains("dropping part(s)"))
                .count();
            assert_eq!(logged, bad, "{case}");
        } else {
            assert!(
                matches!(result, Err(ConsolidatorError::UngroundedExtractions(_))),
                "{case}"
            );
            // The reply that passes the limit is the last one paid for.
            assert_eq!(llm.calls(), (bad, 0, 0), "{case}");
        }
    }
}
