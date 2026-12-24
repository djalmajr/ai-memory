//! Images attached to a user message: the type, the refusal every provider
//! without image support answers with, and the scrub that keeps an echoed
//! image out of provider errors.

use std::sync::{Arc, LazyLock};

use base64::display::Base64Display;
use base64::engine::general_purpose::{GeneralPurpose, STANDARD};
use regex::Regex;
use serde::{Serialize, Serializer};

use crate::error::{LlmError, LlmResult};
use crate::provider::{DeltaStream, LlmProvider};
use crate::types::{ChatRequest, Role};

/// Input tokens counted for each attached image, whatever its size, by the
/// admission limit and the health estimate.
///
/// Providers bill an image by its dimensions, never by the length of its
/// base64. This is the most one image costs on a high-resolution Claude model
/// (<https://platform.claude.com/docs/en/build-with-claude/vision#resolution-and-token-cost>).
/// It also covers the OpenAI models that bill by patch at a 1.62 multiplier or
/// less, for an image of up to 1568 px a side
/// (<https://developers.openai.com/api/docs/guides/images-vision#calculating-costs>).
/// `gpt-4o-mini` reports more than this per image, so the count is low there.
pub const IMAGE_INPUT_TOKENS: usize = 4_784;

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

/// A data URL's payload, or a run of base64 long enough to be image data.
/// `\` and `%` keep JSON- and URL-escaped runs in one piece. `_` and `-` end a
/// run, so error codes such as `billing_hard_limit_reached` survive.
static IMAGE_DATA_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r#"(?i)base64,[^"\s]*|[a-z0-9+/=\\%]{24,}"#).unwrap());

/// Remove image data a provider echoed in its error. Errors reach logs,
/// health and the caller. Applied only to requests that carried images, so
/// every other error keeps its text.
pub(crate) fn hide_image_data(error: LlmError, had_images: bool) -> LlmError {
    if !had_images {
        return error;
    }
    let hide = |text: String| {
        IMAGE_DATA_RE
            .replace_all(&text, "[image data]")
            .into_owned()
    };
    match error {
        LlmError::Provider {
            status,
            body,
            retry_after,
        } => LlmError::Provider {
            status,
            body: hide(body),
            retry_after,
        },
        LlmError::RateLimited {
            body,
            retry_after_secs,
        } => LlmError::RateLimited {
            body: hide(body),
            retry_after_secs,
        },
        LlmError::Capacity {
            body,
            retry_after_secs,
        } => LlmError::Capacity {
            body: hide(body),
            retry_after_secs,
        },
        LlmError::Serde(text) => LlmError::Serde(hide(text)),
        LlmError::UnexpectedShape(text) => LlmError::UnexpectedShape(hide(text)),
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
