//! The operator's speech service as the assistant routes use it: the client,
//! the limits, and the slots that bound how many recordings are in flight.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use ai_memory_llm::Transcriber;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Recordings one server transcribes at a time. A slot is taken before the
/// body is read, so it also bounds how many recordings are in memory.
const MAX_CONCURRENT: usize = 2;
/// Budget of one request: the upload, the call and its one retry.
const TIME_LIMIT: Duration = Duration::from_secs(60);
/// Longest wait for the next piece of an upload. A stalled connection holds a
/// server slot, so it is let go well before the whole budget ends.
const UPLOAD_IDLE_LIMIT: Duration = Duration::from_secs(10);

/// Speech to text for `/api/v1/assistant/transcribe`.
pub struct TranscriptionService {
    pub(crate) transcriber: Transcriber,
    pub(crate) max_bytes: usize,
    pub(crate) max_seconds: u32,
    pub(crate) time_limit: Duration,
    pub(crate) upload_idle_limit: Duration,
    slots: Arc<Semaphore>,
    /// People with a recording in flight.
    people: Arc<Mutex<HashSet<String>>>,
}

impl TranscriptionService {
    /// Wrap a client with the operator's limits. `max_bytes` is enforced
    /// here; `max_seconds` is reported to the interface, which stops the
    /// recording.
    #[must_use]
    pub fn new(transcriber: Transcriber, max_bytes: usize, max_seconds: u32) -> Self {
        Self {
            transcriber,
            max_bytes,
            max_seconds,
            time_limit: TIME_LIMIT,
            upload_idle_limit: UPLOAD_IDLE_LIMIT,
            slots: Arc::new(Semaphore::new(MAX_CONCURRENT)),
            people: Arc::default(),
        }
    }

    /// Take a server slot and this person's only slot, or `None` when either
    /// is in use. Never waits.
    pub(crate) fn try_slot(&self, person: String) -> Option<TranscriptionSlot> {
        let permit = Arc::clone(&self.slots).try_acquire_owned().ok()?;
        let inserted = self
            .people
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(person.clone());
        inserted.then(|| TranscriptionSlot {
            person,
            people: Arc::clone(&self.people),
            _permit: permit,
        })
    }
}

/// One recording in flight; dropping it frees both limits, also when the
/// request is cancelled.
pub(crate) struct TranscriptionSlot {
    person: String,
    people: Arc<Mutex<HashSet<String>>>,
    _permit: OwnedSemaphorePermit,
}

impl Drop for TranscriptionSlot {
    fn drop(&mut self) {
        self.people
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.person);
    }
}
