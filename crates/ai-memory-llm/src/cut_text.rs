//! What a model had written when its structured answer was cut at the token
//! budget, for the one caller that asks for it.
//!
//! [`crate::LlmError::TruncatedResponse`] never carries model output: errors are
//! printed, logged and stored. A caller that needs the text to decide its next
//! request wraps its own call in [`keeping_cut_text`]; for every other caller
//! the providers' [`keep_cut_text`] does nothing.

use std::cell::RefCell;

tokio::task_local! {
    static KEPT: RefCell<Option<CutText>>;
}

/// The text of a cut answer: untrusted model output, usually broken JSON. Its
/// `Debug` shows only the length, so a log line cannot carry it by accident.
#[derive(Clone, PartialEq, Eq)]
pub struct CutText(String);

impl CutText {
    /// The text itself. Never log it, and never show it to a person.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for CutText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CutText({} bytes)", self.0.len())
    }
}

/// Run one provider call, and also return what the model had written if the
/// answer was cut. `None` when nothing was cut, or the provider gave no text.
pub async fn keeping_cut_text<F: Future>(call: F) -> (F::Output, Option<CutText>) {
    KEPT.scope(RefCell::new(None), async {
        let output = call.await;
        (output, KEPT.with(RefCell::take))
    })
    .await
}

/// Leave the text of a cut answer to the [`keeping_cut_text`] around this call,
/// if there is one. For a provider, right before it returns
/// [`crate::LlmError::TruncatedResponse`].
pub fn keep_cut_text(text: &str) {
    if !text.is_empty() {
        // An error only says that nobody asked for the text.
        let _ = KEPT.try_with(|kept| kept.replace(Some(CutText(text.to_owned()))));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn the_cut_text_reaches_only_the_call_that_asked_for_it() {
        keep_cut_text("nobody asked");
        let ((), kept) = keeping_cut_text(async {}).await;
        assert_eq!(kept, None);
        let one = keeping_cut_text(async {
            keep_cut_text("one");
            tokio::task::yield_now().await;
        });
        let other = keeping_cut_text(async { tokio::task::yield_now().await });
        let ((_, one), (_, other)) = tokio::join!(one, other);
        let one = one.unwrap();
        assert_eq!(one.as_str(), "one");
        assert_eq!(other, None);
        assert_eq!(format!("{one:?}"), "CutText(3 bytes)");
    }
}
