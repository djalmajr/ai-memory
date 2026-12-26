//! Web router state — the handle a request handler receives.
//!
//! Holds the read-only store pool + the wiki handle. Cheap to clone
//! (everything inside is `Arc`-shaped already), so axum's
//! `State<Arc<WebState>>` extractor stays free of clone-heavy code.

use std::sync::Arc;
use std::time::Duration;

use ai_memory_store::ReaderPool;
use ai_memory_wiki::Wiki;

use crate::health::HealthSources;
use crate::notices::NoticeSettings;
use crate::recall::Recall;
use crate::routes::assistant_notices::NoticeCache;
use crate::slots::Slots;

/// Questions with images one server reads and checks at a time.
const IMAGE_UPLOADS: usize = 2;
/// How long the body of one of them may take to arrive.
const IMAGE_UPLOAD_LIMIT: Duration = Duration::from_secs(30);

/// Shared state for every web route. Construct once via
/// [`crate::router`].
#[derive(Clone)]
pub struct WebState {
    /// Safe effective startup configuration; absent for unwired embedders.
    pub runtime: Option<crate::features::RuntimeFeatures>,
    /// Read-only SQLite pool — drives FTS5 search, page metadata,
    /// project list aggregates.
    pub reader: ReaderPool,
    /// Wiki handle — reads page bodies from disk.
    pub wiki: Wiki,
    /// Process-lifetime, content-free hook-ingestion counters. `None` keeps
    /// standalone embedders and tests backward-compatible.
    pub ingest_metrics: Option<Arc<ai_memory_core::IngestMetrics>>,
    /// A trusted identity proxy asserts usernames, so the deployment tells
    /// operators apart even with no `users` rows. Root-only pages pass it to
    /// `ReaderPool::distinguishes_operators`, as the `/admin` gate does.
    pub trusted_proxy_identity: bool,
    /// The configured embedder and reranker, so project search runs the same
    /// hybrid ranker as `memory_query`. Empty on a zero-LLM server.
    pub recall: Recall,
    /// The `QueryAnswer`-workload LLM provider, so the `/api/v1` assistant
    /// turn runs the server's model. `None` on a zero-LLM server: the
    /// assistant routes then report `not_configured` and refuse turns.
    pub llm: Option<Arc<dyn ai_memory_llm::LlmProvider>>,
    /// The operator's speech service for `/api/v1/assistant/transcribe`.
    /// `None` (the default) reports transcription as unavailable.
    pub transcription: Option<Arc<crate::TranscriptionService>>,
    /// The operator lets questions to the assistant carry images. They are
    /// taken only while [`Self::llm`] accepts them too.
    pub assistant_images: bool,
    /// What bounds the bodies of those questions held in memory.
    pub(crate) image_uploads: Slots,
    /// See [`IMAGE_UPLOAD_LIMIT`].
    pub(crate) image_upload_limit: Duration,
    /// Where the turns of the assistant that go wrong are kept. `None` (the
    /// default) keeps none.
    pub assistant_cases: Option<Arc<ai_memory_store::assistant_cases::AssistantCases>>,
    /// Which projects of one name an administrator said are different. `None`
    /// when the host did not wire it: its routes then answer `503`.
    pub distinct_projects: Option<ai_memory_store::distinct_projects::DistinctProjects>,
    /// Process-side sources for the root-only health page. `None` when the
    /// host did not wire them (the page then says so).
    pub health: Option<Arc<HealthSources>>,
    /// When a measured fact is a notice.
    pub notice_settings: NoticeSettings,
    /// What was measured for each person a moment ago.
    pub(crate) notices: NoticeCache,
}

impl WebState {
    /// Build a new shared state.
    #[must_use]
    pub fn new(reader: ReaderPool, wiki: Wiki) -> Self {
        Self {
            runtime: None,
            reader,
            wiki,
            ingest_metrics: None,
            trusted_proxy_identity: false,
            recall: Recall::default(),
            llm: None,
            transcription: None,
            assistant_images: false,
            image_uploads: Slots::new(IMAGE_UPLOADS),
            image_upload_limit: IMAGE_UPLOAD_LIMIT,
            assistant_cases: None,
            distinct_projects: None,
            health: None,
            notice_settings: NoticeSettings::default(),
            notices: NoticeCache::default(),
        }
    }

    /// Attach safe startup switches without retaining raw configuration.
    pub fn with_runtime(mut self, runtime: Option<crate::features::RuntimeFeatures>) -> Self {
        self.runtime = runtime;
        self
    }

    /// Attach the server's shared hook-health counters to a web surface.
    #[must_use]
    pub fn with_ingest_metrics(mut self, metrics: Arc<ai_memory_core::IngestMetrics>) -> Self {
        self.ingest_metrics = Some(metrics);
        self
    }

    /// Record whether a trusted identity proxy is configured.
    #[must_use]
    pub fn with_trusted_proxy_identity(mut self, trusted_proxy_identity: bool) -> Self {
        self.trusted_proxy_identity = trusted_proxy_identity;
        self
    }

    /// Use the server's configured embedder and reranker for search.
    #[must_use]
    pub fn with_recall(mut self, recall: Recall) -> Self {
        self.recall = recall;
        self
    }

    /// Attach the server's `QueryAnswer` provider for the assistant routes.
    #[must_use]
    pub fn with_llm(mut self, llm: Arc<dyn ai_memory_llm::LlmProvider>) -> Self {
        self.llm = Some(llm);
        self
    }

    /// Attach the operator's speech service.
    #[must_use]
    pub fn with_transcription(mut self, transcription: Arc<crate::TranscriptionService>) -> Self {
        self.transcription = Some(transcription);
        self
    }

    /// Let questions to the assistant carry images.
    #[must_use]
    pub fn with_assistant_images(mut self, assistant_images: bool) -> Self {
        self.assistant_images = assistant_images;
        self
    }

    /// Keep the turns of the assistant that go wrong.
    #[must_use]
    pub fn with_assistant_cases(
        mut self,
        cases: Option<Arc<ai_memory_store::assistant_cases::AssistantCases>>,
    ) -> Self {
        self.assistant_cases = cases;
        self
    }

    /// Use the decisions about projects that share a name.
    #[must_use]
    pub fn with_distinct_projects(
        mut self,
        distinct: Option<ai_memory_store::distinct_projects::DistinctProjects>,
    ) -> Self {
        self.distinct_projects = distinct;
        self
    }

    /// Set when a measured fact is a notice.
    #[must_use]
    pub fn with_notice_settings(mut self, settings: NoticeSettings) -> Self {
        self.notice_settings = settings;
        self
    }

    /// Attach the process-side sources the health page reads.
    #[must_use]
    pub fn with_health(mut self, health: Arc<HealthSources>) -> Self {
        self.health = Some(health);
        self
    }
}
