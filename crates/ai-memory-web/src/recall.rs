//! Project search through the same hybrid ranker as `memory_query`.
//!
//! `memory_query` ranks a project or `scopes` search in three steps: embed the
//! query with the configured embedder, fuse the streams with
//! [`ReaderPool::hybrid_search_scopes`], then let the optional reranker reorder
//! a bounded prefix. This module runs the same three steps over the same
//! shared functions (`ai_memory_llm::embed_search_query`,
//! `hybrid_search_scopes`, `ai_memory_llm::RerankStage`), so a query returns
//! the same order from the web as from MCP. The parity test in
//! `ai-memory-mcp/tests/suite/web_search_parity.rs` holds the two together.
//!
//! The assistant asks the same thing in several wordings, and also over every
//! readable project; [`search_wordings`] and [`search_everywhere`] do that.
//!
//! The caller resolves the scopes through the guarded scope helpers, so a
//! search never reaches past what the viewer may read.
//!
//! [`ReaderPool::hybrid_search_scopes`]: ai_memory_store::ReaderPool::hybrid_search_scopes

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use ai_memory_core::{OwnerFilter, PageId, ProjectId, WorkspaceId};
use ai_memory_llm::{Embedder, QueryVector, RerankCandidate, RerankStage};
use ai_memory_store::{
    HybridSearch, PageFilter, PageHit, ReaderPool, ScopeCaller, SearchExplain, StoreResult,
    StreamTimings, VectorQuery,
};

use crate::state::WebState;

/// How long an assistant search waits for the embeddings of all its wordings
/// together. A wording that does not fit is searched by its words only, so a
/// slow embedder never eats the turn's own time budget.
const WORDINGS_EMBED_TIMEOUT: Duration = Duration::from_secs(5);

/// The server's configured retrieval models, handed to the web state once
/// at startup (invariant 1: `serve` reads config once and passes it down).
#[derive(Clone, Default)]
pub struct Recall {
    /// The embedder `memory_query` uses; `None` skips the vector stream.
    pub embedder: Option<Arc<dyn Embedder>>,
    /// The rerank stage `memory_query` uses, sharing its concurrency gate;
    /// `None` keeps the fused order.
    pub rerank: Option<RerankStage>,
}

/// One ranked search and, when asked for, how it was ranked.
pub(crate) struct RecallResult {
    /// Hits best first, each with its explain details when `explain` was set.
    pub hits: Vec<(PageHit, Option<SearchExplain>)>,
    /// Per-stream wall time, summed over the scopes; `explain` only.
    pub timings: Option<StreamTimings>,
    /// The streams that ran, in `memory_query`'s `streams_active` order.
    pub streams_active: Vec<&'static str>,
}

/// Rank `query` over `scopes` as a `memory_query` project/scopes search does
/// (latest versions only, expired pages hidden), keeping only pages that pass
/// `filter`. Every stream applies the filter, so the reranker scores only
/// pages the caller asked for. `owner` is the viewer's
/// session-timeline filter: an observation excerpt is shown only from a
/// session it admits, as in `memory_query`.
pub(crate) async fn search_scopes(
    state: &WebState,
    scopes: &[(WorkspaceId, ProjectId)],
    query: &str,
    limit: usize,
    explain: bool,
    owner: &OwnerFilter,
    filter: PageFilter<'_>,
) -> StoreResult<RecallResult> {
    let query_vector: Option<QueryVector> = match &state.recall.embedder {
        Some(embedder) => ai_memory_llm::embed_search_query(embedder.as_ref(), query).await,
        None => None,
    };
    let fetch_limit = state
        .recall
        .rerank
        .as_ref()
        .map_or(limit, |stage| stage.fetch_limit(limit));
    let (hits, mut timings) = state
        .reader
        .hybrid_search_scopes(
            scopes,
            HybridSearch {
                query,
                vector: query_vector.as_ref().map(as_vector_query),
                limit: fetch_limit,
                expiry_cutoff_us: None,
                include_superseded: false,
                explain,
                owner,
                filter,
            },
        )
        .await?;
    let hits = match &state.recall.rerank {
        Some(stage) => {
            let started = explain.then(std::time::Instant::now);
            let texts = CandidateTexts::load(state, stage, &hits, limit, |(hit, _)| hit).await;
            let hits = stage
                .apply(
                    query,
                    hits,
                    limit,
                    stage.timeout(),
                    |(hit, _)| texts.candidate(hit),
                    |(_, details), relevance| {
                        if let Some(details) = details.as_mut() {
                            details.rerank_score = Some(relevance);
                        }
                    },
                )
                .await;
            if let (Some(timings), Some(started)) = (timings.as_mut(), started) {
                timings.rerank_ms = Some(started.elapsed().as_secs_f64() * 1000.0);
            }
            hits
        }
        None => {
            let mut hits = hits;
            hits.truncate(limit);
            hits
        }
    };
    Ok(RecallResult {
        hits,
        timings,
        streams_active: state.reader.active_streams(query_vector.is_some(), filter),
    })
}

/// Embed the wordings one after the other, in order, for at most `timeout` in
/// all. A wording is `None` when no embedder is configured, or when it failed or
/// was late (logged).
///
/// Never several at once: the local embedder has as few as two slots and a query
/// waits only briefly for one, so one search would take the vector stream from
/// everyone else's (`ai_memory_llm::EmbeddingCapacity`).
async fn embed_wordings(
    embedder: Option<&dyn Embedder>,
    wordings: &[&str],
    timeout: Duration,
) -> Vec<Option<QueryVector>> {
    let Some(embedder) = embedder else {
        return wordings.iter().map(|_| None).collect();
    };
    let deadline = tokio::time::Instant::now() + timeout;
    let mut embedded = Vec::with_capacity(wordings.len());
    for wording in wordings {
        // `timeout_at` polls once even past the deadline, which would start an
        // inference nobody waits for.
        let in_time = if tokio::time::Instant::now() < deadline {
            let embedding = ai_memory_llm::embed_search_query(embedder, wording);
            tokio::time::timeout_at(deadline, embedding).await.ok()
        } else {
            None
        };
        embedded.push(in_time.unwrap_or_else(|| {
            tracing::warn!(
                provider = embedder.provider(),
                model = embedder.model(),
                timeout_ms = timeout.as_millis(),
                "embedder was too slow; searching by words only"
            );
            None
        }));
    }
    embedded
}

/// The embedding of each wording, `None` for one to search by its words only.
/// One call serves every search of the same wordings.
pub(crate) async fn embed(state: &WebState, wordings: &[&str]) -> Vec<Option<QueryVector>> {
    embed_wordings(
        state.recall.embedder.as_deref(),
        wordings,
        WORDINGS_EMBED_TIMEOUT,
    )
    .await
}

/// What [`search_wordings`] found in one project.
pub(crate) struct ProjectHits {
    /// Hits best first.
    pub hits: Vec<PageHit>,
    /// Whether some wording has a word in the project. When false the hits are
    /// only the nearest in meaning, which any project with vectors has for any
    /// question.
    pub lexical_match: bool,
}

/// [`search_scopes`] for several wordings of one question in one project: each
/// is ranked by the hybrid search, the results are merged without repeating a
/// page, and the reranker, when there is one, reads the merged prefix once
/// against the first wording. `embedded` is what [`embed`] gave for them.
pub(crate) async fn search_wordings(
    state: &WebState,
    scope: (WorkspaceId, ProjectId),
    wordings: &[&str],
    embedded: &[Option<QueryVector>],
    limit: usize,
    owner: &OwnerFilter,
) -> StoreResult<ProjectHits> {
    let rerank = state.recall.rerank.as_ref();
    let fetch_limit = rerank.map_or(limit, |stage| stage.fetch_limit(limit));
    let mut lexical_match = false;
    let mut ranked = Vec::with_capacity(wordings.len());
    for (query, vector) in wordings.iter().zip(embedded) {
        let outcome = state
            .reader
            .hybrid_search_scopes_outcome(
                &[scope],
                HybridSearch {
                    query,
                    vector: vector.as_ref().map(as_vector_query),
                    limit: fetch_limit,
                    expiry_cutoff_us: None,
                    include_superseded: false,
                    explain: false,
                    owner,
                    filter: PageFilter::default(),
                },
            )
            .await?;
        lexical_match |= outcome.lexical_match;
        ranked.push(outcome.hits.into_iter().map(|(hit, _)| hit).collect());
    }
    // One wording keeps the order the ranker gave it.
    let mut hits = if ranked.len() == 1 {
        ranked.pop().unwrap_or_default()
    } else {
        ReaderPool::merge_ranked_hits(ranked, fetch_limit)
    };
    if let (Some(stage), Some(query)) = (rerank, wordings.first()) {
        let texts = CandidateTexts::load(state, stage, &hits, limit, |hit| hit).await;
        hits = stage
            .apply(
                query,
                hits,
                limit,
                stage.timeout(),
                |hit| texts.candidate(hit),
                |_, _| {},
            )
            .await;
    }
    hits.truncate(limit);
    Ok(ProjectHits {
        hits,
        lexical_match,
    })
}

/// Search every project `caller` may read, by the words of each wording and,
/// with an embedder, by its meaning. The store filters by the caller before the
/// limit; `excluded` leaves one project out there too.
///
/// The words alone answer when the embedder is off, late or failing, and when
/// the stored vectors cannot be compared.
pub(crate) async fn search_everywhere(
    state: &WebState,
    wordings: &[&str],
    embedded: &[Option<QueryVector>],
    limit: usize,
    caller: ScopeCaller,
    excluded: Option<ProjectId>,
) -> StoreResult<Vec<PageHit>> {
    let vectors: Vec<Option<VectorQuery<'_>>> = embedded
        .iter()
        .map(|embedding| embedding.as_ref().map(as_vector_query))
        .collect();
    if vectors.iter().any(Option::is_some) {
        match state
            .reader
            .search_everywhere(wordings, &vectors, limit, caller, excluded)
            .await
        {
            Ok(hits) => return Ok(hits),
            Err(e) => {
                tracing::warn!(error = %e, "global vector search failed; searching by words only");
            }
        }
    }
    state
        .reader
        .search_everywhere(wordings, &[], limit, caller, excluded)
        .await
}

fn as_vector_query(embedding: &QueryVector) -> VectorQuery<'_> {
    VectorQuery {
        vector: &embedding.vector,
        provider: &embedding.provider,
        model: &embedding.model,
        dim: embedding.dim,
    }
}

/// What the reranker reads of each hit: the snippet, or a window of the page
/// around it when the stage is configured with `candidate_chars`.
struct CandidateTexts {
    bodies: HashMap<PageId, String>,
    window: bool,
}

impl CandidateTexts {
    /// Load the page text of the prefix `stage` will score. A failed read
    /// leaves the snippets.
    async fn load<T>(
        state: &WebState,
        stage: &RerankStage,
        hits: &[T],
        limit: usize,
        hit: impl Fn(&T) -> &PageHit,
    ) -> Self {
        let window = stage.candidate_window();
        let count = stage.candidate_count(hits.len(), limit);
        let bodies = match stage.candidate_chars() {
            Some(max_chars) if count > 0 => {
                let ids = hits.iter().take(count).map(|item| hit(item).id).collect();
                state
                    .reader
                    .page_body_prefixes(ids, max_chars)
                    .await
                    .unwrap_or_default()
            }
            _ => HashMap::new(),
        };
        Self { bodies, window }
    }

    fn candidate(&self, hit: &PageHit) -> RerankCandidate {
        let snippet = ai_memory_store::plain_snippet(&hit.snippet);
        RerankCandidate {
            id: hit.id.to_string(),
            title: hit.title.clone(),
            snippet: ai_memory_llm::reranker::candidate_text_for_hit(
                &snippet,
                self.bodies.get(&hit.id).map(String::as_str),
                self.window,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use ai_memory_llm::{EmbeddingCapacity, LlmError, LlmResult};

    /// Answers at once, except for a text that says otherwise, and notes each
    /// text it starts on.
    #[derive(Default)]
    struct Uneven {
        started: Mutex<Vec<String>>,
    }

    #[async_trait::async_trait]
    impl Embedder for Uneven {
        fn provider(&self) -> &'static str {
            "fake"
        }
        fn model(&self) -> &str {
            "uneven"
        }
        fn dim(&self) -> u32 {
            1
        }
        async fn embed(&self, text: &str) -> LlmResult<Vec<f32>> {
            self.started.lock().unwrap().push(text.to_owned());
            match text {
                "stuck" => std::future::pending().await,
                "broken" => return Err(LlmError::UnexpectedShape("down".into())),
                "slow" => tokio::time::sleep(Duration::from_millis(200)).await,
                _ => {}
            }
            Ok(vec![1.0])
        }
    }

    #[tokio::test]
    async fn the_wordings_share_one_time_limit_and_the_first_goes_first() {
        let embedder = Uneven::default();
        let wordings = ["question", "broken", "ready", "stuck", "late"];
        let limit = Duration::from_millis(300);
        let started = std::time::Instant::now();
        let embedded = embed_wordings(Some(&embedder), &wordings, limit).await;
        let made: Vec<bool> = embedded.iter().map(Option::is_some).collect();
        assert_eq!(made, [true, false, true, false, false]);
        assert!(started.elapsed() >= limit);
        // Past the limit nothing more is asked of the embedder.
        assert_eq!(*embedder.started.lock().unwrap(), wordings[..4]);

        // The limit is for all of them: three of 200 ms do not fit in 500 ms.
        let limit = Duration::from_millis(500);
        let embedded = embed_wordings(Some(&embedder), &["slow"; 3], limit).await;
        assert!(embedded[0].is_some() && embedded[2].is_none());

        let without = embed_wordings(None, &wordings, limit).await;
        assert!(without.len() == 5 && without.iter().all(Option::is_none));
    }

    /// On a small server, with two slots, a search in five wordings leaves one
    /// for the query of someone else, and still embeds all of its own.
    #[tokio::test]
    async fn several_wordings_leave_a_slot_for_the_query_of_someone_else() {
        let embedder: Arc<dyn Embedder> =
            Arc::new(EmbeddingCapacity::new(Arc::new(Uneven::default()), 2).unwrap());
        let other = tokio::spawn({
            let embedder = embedder.clone();
            async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                embedder.embed_query("someone else").await
            }
        });
        let embedded = embed_wordings(
            Some(embedder.as_ref()),
            &["slow"; 5],
            WORDINGS_EMBED_TIMEOUT,
        )
        .await;
        let other = other.await.unwrap();
        assert!(other.is_ok(), "the other query lost its vector: {other:?}");
        assert!(embedded.iter().all(Option::is_some));
    }
}
