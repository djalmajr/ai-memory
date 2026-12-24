//! Images attached to a user message: the type, the refusal every provider
//! without image support answers with, and the fixed texts that replace what a
//! provider answered to a request with images.

use std::sync::Arc;

use base64::display::Base64Display;
use base64::engine::general_purpose::{GeneralPurpose, STANDARD};
use serde::{Serialize, Serializer};

use crate::error::{LlmError, LlmResult};
use crate::openai_compat::rejects_response_format;
use crate::provider::{DeltaStream, LlmProvider};
use crate::quota::is_quota_exhaustion;
use crate::types::{ChatRequest, Role};

/// Input tokens counted for each attached image, whatever its size, by the
/// admission limit and the health estimate.
///
/// An estimate: providers bill an image by its dimensions, never by the length
/// of its base64. Claude covers it with 28 px patches
/// (<https://platform.claude.com/docs/en/build-with-claude/vision#resolution-and-token-cost>),
/// so this is the most an image of up to 1568 px a side costs there: 56 x 56.
/// A smaller image costs less. OpenAI counts by other rules
/// (<https://developers.openai.com/api/docs/guides/images-vision#calculating-costs>),
/// and `gpt-4o-mini` reports several times more than this per image.
pub const IMAGE_INPUT_TOKENS: usize = 3_136;

/// Image formats both the OpenAI and the Anthropic APIs document.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageMediaType {
    /// `image/png`.
    Png,
    /// `image/jpeg`.
    Jpeg,
    /// `image/webp`.
    Webp,
}

impl ImageMediaType {
    /// The MIME type sent to the provider.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
        }
    }
}

/// One image attached to a user message.
///
/// `Debug` shows the format and the size, never the bytes. Cloning shares the
/// bytes, so a retry or a fallback candidate does not copy them. The caller
/// checks the bytes and their limits: this crate does not inspect them.
#[derive(Clone, PartialEq, Eq)]
pub struct ChatImage {
    media_type: ImageMediaType,
    bytes: Arc<[u8]>,
}

impl ChatImage {
    /// Wrap raw (not base64) image bytes.
    #[must_use]
    pub fn new(media_type: ImageMediaType, bytes: impl Into<Arc<[u8]>>) -> Self {
        Self {
            media_type,
            bytes: bytes.into(),
        }
    }

    /// Format of the image.
    #[must_use]
    pub const fn media_type(&self) -> ImageMediaType {
        self.media_type
    }

    fn base64(&self) -> Base64Display<'_, 'static, GeneralPurpose> {
        Base64Display::new(&self.bytes, &STANDARD)
    }
}

impl std::fmt::Debug for ChatImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatImage")
            .field("media_type", &self.media_type)
            .field("size", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

/// Serializes as the bare base64 of the image.
#[derive(Debug)]
pub(crate) struct Base64Data<'a>(pub &'a ChatImage);

impl Serialize for Base64Data<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&self.0.base64())
    }
}

/// Serializes as `data:<media type>;base64,<data>`.
#[derive(Debug)]
pub(crate) struct DataUrl<'a>(pub &'a ChatImage);

impl Serialize for DataUrl<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&format_args!(
            "data:{};base64,{}",
            self.0.media_type.as_str(),
            self.0.base64()
        ))
    }
}

/// Refuse a request whose images `provider` would not deliver, before any
/// queue or network. Every provider and wrapper calls this first, so an image
/// is never dropped in silence. A request without images always passes.
pub(crate) fn ensure_images_accepted<P: LlmProvider + ?Sized>(
    provider: &P,
    request: &ChatRequest,
) -> LlmResult<()> {
    if !request.has_images() {
        return Ok(());
    }
    if !provider.supports_images() {
        return Err(LlmError::ImagesUnsupported(format!(
            "provider {} (model {}) does not accept images",
            provider.name(),
            provider.model()
        )));
    }
    if request
        .messages
        .iter()
        .any(|message| message.role != Role::User && !message.images.is_empty())
    {
        return Err(LlmError::ImagesUnsupported(
            "only a user message can carry images".into(),
        ));
    }
    Ok(())
}

/// What stands for text a provider sent about a request with images.
const WITHHELD: &str = "content withheld: the request carried images";

/// Whether `value` is a plain error identifier such as `invalid_request_error`:
/// short lowercase words joined by `_`. A provider can put anything in
/// `error.type`, so a piece of base64 or hexadecimal is turned away by its
/// uppercase letters and digits. The word `base64` itself may name the problem.
fn is_plain_identifier(value: &str) -> bool {
    value.len() <= 48
        && value.split('_').all(|word| {
            word == "base64"
                || (1..=16).contains(&word.len()) && word.bytes().all(|b| b.is_ascii_lowercase())
        })
}

/// The body kept from a failed request with images. It repeats nothing the
/// provider wrote except a plain `error.type` and `error.code`: an echoed image
/// can come back in any encoding, so none is searched for. `body` must be the
/// whole one, because the message says what it was classified as, in words that
/// [`is_quota_exhaustion`] and [`rejects_response_format`] read again later.
pub(crate) fn withheld_error_body(status: u16, body: &str) -> String {
    let reason = if is_quota_exhaustion(status, body) {
        "the account is out of credits or quota; "
    } else if rejects_response_format(status, body) {
        "the endpoint rejected response_format; "
    } else {
        ""
    };
    let mut kept = serde_json::Map::new();
    if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
        // An error inside a stream arrives without its `error` wrapper.
        let error = value.get("error").unwrap_or(&value);
        for key in ["type", "code"] {
            match error.get(key) {
                Some(serde_json::Value::String(id)) if is_plain_identifier(id) => {
                    kept.insert(key.into(), id.as_str().into());
                }
                // OpenRouter repeats the HTTP status here.
                Some(code) if code.as_u64() == Some(u64::from(status)) => {
                    kept.insert(key.into(), status.into());
                }
                _ => {}
            }
        }
    }
    kept.insert("message".into(), format!("{reason}{WITHHELD}").into());
    serde_json::json!({ "error": kept }).to_string()
}

/// Replace whatever text of the provider an error holds. Errors reach logs,
/// health and the caller. Applied only to requests that carried images, so
/// every other error keeps its text. Applying it twice changes nothing.
pub(crate) fn hide_image_data(error: LlmError, had_images: bool) -> LlmError {
    if !had_images {
        return error;
    }
    match error {
        LlmError::Provider {
            status,
            body,
            retry_after,
        } => LlmError::Provider {
            status,
            body: withheld_error_body(status, &body),
            retry_after,
        },
        LlmError::RateLimited {
            body,
            retry_after_secs,
        } => LlmError::RateLimited {
            body: withheld_error_body(429, &body),
            retry_after_secs,
        },
        LlmError::Capacity {
            body,
            retry_after_secs,
        } => LlmError::Capacity {
            body: withheld_error_body(503, &body),
            retry_after_secs,
        },
        // serde quotes the value it did not expect.
        LlmError::Serde(_) => LlmError::Serde(format!("unexpected response; {WITHHELD}")),
        // The URL can be the target of a redirect, which the endpoint chose.
        LlmError::Http(error) => LlmError::Http(error.without_url()),
        // The rest holds no text of the provider; `QuotaUnavailable` is built
        // with the withheld body.
        other => other,
    }
}

/// [`hide_image_data`] for the errors a stream reports after it starts.
pub(crate) fn hide_image_data_in_stream(stream: DeltaStream, had_images: bool) -> DeltaStream {
    use futures_util::StreamExt as _;

    if !had_images {
        return stream;
    }
    Box::pin(stream.map(|item| item.map_err(|error| hide_image_data(error, true))))
}
