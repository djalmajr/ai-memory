//! Whether a failed call had an earlier candidate out with a 503.
//!
//! A fallback chain that stops at a candidate returns that candidate's error
//! untouched: callers match on its variant, class, status and text. The error
//! has no room to say that the primary was out, so that fact travels beside it,
//! to the one caller that opens a scope for it with [`noting_earlier_outage`].
//! The scope belongs to the calling task: concurrent callers of the same chain
//! never see each other's note, and calls outside any scope record nothing.

use std::cell::Cell;
use std::future::Future;

tokio::task_local! {
    static EARLIER_OUTAGE: Cell<bool>;
}

/// Run `work` and also return whether its last LLM call reached a candidate
/// only after an earlier one of the chain was out with a non-quota HTTP 503,
/// answered then or still holding its circuit open. A call that exhausted the
/// chain counts a 503 of any candidate, the last one included.
///
/// Meaningful when `work` failed with the error of that call, or because it
/// refused the answer of that call. It is `false` for a single provider, when
/// the call was refused before the chain, and when `work` made no call.
/// Calls that `work` moves to another task are not seen.
pub async fn noting_earlier_outage<F: Future>(work: F) -> (F::Output, bool) {
    EARLIER_OUTAGE
        .scope(Cell::new(false), async {
            let output = work.await;
            (output, EARLIER_OUTAGE.with(Cell::get))
        })
        .await
}

/// The note of the current scope; `false` outside any.
pub(crate) fn noted() -> bool {
    EARLIER_OUTAGE.try_with(Cell::get).unwrap_or(false)
}

/// Replace the note of the current scope, if there is one.
pub(crate) fn note(earlier_outage: bool) {
    let _ = EARLIER_OUTAGE.try_with(|noted| noted.set(earlier_outage));
}
