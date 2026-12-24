//! Places for work that holds a large upload in memory: a few for the whole
//! server and one for each person.

use std::collections::HashSet;
use std::sync::{Arc, Mutex, PoisonError};

use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Clones share the same places.
#[derive(Clone)]
pub(crate) struct Slots {
    server: Arc<Semaphore>,
    /// People who hold a place.
    people: Arc<Mutex<HashSet<String>>>,
}

impl Slots {
    pub(crate) fn new(server: usize) -> Self {
        Self {
            server: Arc::new(Semaphore::new(server)),
            people: Arc::default(),
        }
    }

    /// Take a place of the server and this person's only one, or `None` when
    /// either is in use. Never waits.
    pub(crate) fn try_take(&self, person: String) -> Option<Slot> {
        let permit = Arc::clone(&self.server).try_acquire_owned().ok()?;
        let inserted = self
            .people
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(person.clone());
        inserted.then(|| Slot {
            person,
            people: Arc::clone(&self.people),
            _permit: permit,
        })
    }
}

/// One place taken; dropping it frees both limits, also when the request is
/// cancelled.
pub(crate) struct Slot {
    person: String,
    people: Arc<Mutex<HashSet<String>>>,
    _permit: OwnedSemaphorePermit,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.people
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.person);
    }
}
