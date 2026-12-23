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

use std::sync::Arc;
use std::time::Duration;

use ai_memory_core::{OwnerFilter, ProjectId, UserId, WorkspaceId};
use ai_memory_llm::{Embedder, QueryVector, RerankCandidate, RerankStage};
use ai_memory_store::{
    HybridSearch, PageFilter, PageHit, ReaderPool, SearchExplain, StoreResult, StreamTimings,
    VectorQuery,
};

use crate::state::WebState;

/// How long an assistant search waits for the embeddings of its wordings, which
/// are asked for together. A wording whose embedding is late is searched by its
/// words only, so a slow embedder never eats the turn's own time budget.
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
            let hits = stage
                .apply(
                    query,
                    hits,
                    limit,
                    stage.timeout(),
                    |(hit, _)| rerank_candidate(hit),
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

/// Embed every wording at once, each for at most `timeout`. A wording is `None`
/// when no embedder is configured, or when it failed or was late (logged).
async fn embed_wordings(
    embedder: Option<&dyn Embedder>,
    wordings: &[&str],
    timeout: Duration,
) -> Vec<Option<QueryVector>> {
    let Some(embedder) = embedder else {
        return wordings.iter().map(|_| None).collect();
    };
    futures_util::future::join_all(wordings.iter().map(|wording| async move {
        let embedding = ai_memory_llm::embed_search_query(embedder, wording);
        tokio::time::timeout(timeout, embedding)
            .await
            .unwrap_or_else(|_| {
                tracing::warn!(
                    provider = embedder.provider(),
                    model = embedder.model(),
                    timeout_ms = timeout.as_millis(),
                    "embedder was too slow; searching by words only"
                );
                None
            })
    }))
    .await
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
        hits = stage
            .apply(
                query,
                hits,
                limit,
                stage.timeout(),
                rerank_candidate,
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

/// Search every project `viewer` may read, by the words of each wording and,
/// with an embedder, by its meaning. Never call it for a caller that has no
/// viewer and is not unrestricted: `None` reads every project. `excluded` leaves
/// one project out, before the limit.
///
/// The words alone answer when the embedder is off, late or failing, and when
/// the stored vectors cannot be compared.
pub(crate) async fn search_everywhere(
    state: &WebState,
    wordings: &[&str],
    embedded: &[Option<QueryVector>],
    limit: usize,
    viewer: Option<UserId>,
    excluded: Option<ProjectId>,
) -> StoreResult<Vec<PageHit>> {
    let vectors: Vec<Option<VectorQuery<'_>>> = embedded
        .iter()
        .map(|embedding| embedding.as_ref().map(as_vector_query))
        .collect();
    if vectors.iter().any(Option::is_some) {
        match state
            .reader
            .search_everywhere(wordings, &vectors, limit, viewer, excluded)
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
        .search_everywhere(wordings, &[], limit, viewer, excluded)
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

fn rerank_candidate(hit: &PageHit) -> RerankCandidate {
    RerankCandidate {
        id: hit.id.to_string(),
        title: hit.title.clone(),
        snippet: ai_memory_store::plain_snippet(&hit.snippet),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai_memory_llm::{LlmError, LlmResult};

    /// Answers at once, except for a text that says otherwise.
    struct Uneven;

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
            match text {
                "stuck" => std::future::pending().await,
                "broken" => Err(LlmError::UnexpectedShape("down".into())),
                _ => Ok(vec![1.0]),
            }
        }
    }

    #[tokio::test]
    async fn a_late_or_failed_embedding_leaves_only_its_own_wording_without_one() {
        let wordings = ["stuck", "ready", "broken", "stuck"];
        let started = std::time::Instant::now();
        let limit = Duration::from_millis(50);
        let embedded = embed_wordings(Some(&Uneven), &wordings, limit).await;
        let made: Vec<bool> = embedded.iter().map(Option::is_some).collect();
        assert_eq!(made, [false, true, false, false]);
        // Together, not one after the other, and never for good.
        assert!(started.elapsed() >= limit);
        assert!(started.elapsed() < Duration::from_secs(5));
        let without = embed_wordings(None, &wordings, limit).await;
        assert!(without.len() == 4 && without.iter().all(Option::is_none));
    }
}
