//! The images of an assistant question: what the route accepts and refuses,
//! decided from the bytes before any model call.
//!
//! Nothing here decodes a picture. The headers give the format and the size in
//! pixels, and the containers are walked only to find an animation. No refusal
//! repeats what was sent.

use std::borrow::Cow;
use std::marker::PhantomData;

use ai_memory_llm::{ChatImage, ImageMediaType};
use axum::http::StatusCode;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::de::{Deserializer, IgnoredAny, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;

/// Images one request may carry, all its questions together.
pub(super) const MAX_COUNT: usize = 4;
/// Largest image, in bytes, once decoded from base64.
pub(super) const MAX_BYTES: usize = 1024 * 1024;
/// Longest side of an image, in pixels.
pub(super) const MAX_SIDE: u32 = 1_568;
/// Characters [`MAX_BYTES`] take in padded base64.
const MAX_DATA_CHARS: usize = MAX_BYTES.div_ceil(3) * 4;
/// What the images add to the largest request body.
pub(super) const MAX_BODY_BYTES: usize = MAX_COUNT * MAX_DATA_CHARS;

const TYPES: [ImageMediaType; 3] = [
    ImageMediaType::Png,
    ImageMediaType::Jpeg,
    ImageMediaType::Webp,
];

/// `images` of the assistant's status: the limits above.
#[derive(Serialize)]
pub(super) struct ImageStatus {
    max_count: usize,
    max_bytes: usize,
    max_side: u32,
    types: [&'static str; 3],
}

impl ImageStatus {
    pub(super) fn limits() -> Self {
        Self {
            max_count: MAX_COUNT,
            max_bytes: MAX_BYTES,
            max_side: MAX_SIDE,
            types: TYPES.map(ImageMediaType::as_str),
        }
    }
}

/// The first `N` items of a JSON list and how many it has. The rest is skipped
/// without being kept, so a short text cannot make the server build a large
/// list.
#[derive(Debug)]
pub(super) struct FirstOf<T, const N: usize> {
    pub(super) items: Vec<T>,
    pub(super) count: usize,
}

impl<T, const N: usize> Default for FirstOf<T, N> {
    fn default() -> Self {
        Self {
            items: Vec::new(),
            count: 0,
        }
    }
}

impl<'de, T: Deserialize<'de>, const N: usize> Deserialize<'de> for FirstOf<T, N> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct List<T, const N: usize>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>, const N: usize> Visitor<'de> for List<T, N> {
            type Value = FirstOf<T, N>;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a list")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut list: A) -> Result<Self::Value, A::Error> {
                let mut first = FirstOf::default();
                while first.items.len() < N {
                    let Some(item) = list.next_element()? else {
                        break;
                    };
                    first.items.push(item);
                }
                first.count = first.items.len();
                while list.next_element::<IgnoredAny>()?.is_some() {
                    first.count += 1;
                }
                Ok(first)
            }
        }

        deserializer.deserialize_seq(List(PhantomData))
    }
}

/// The `images` of one message, as sent and not read yet: a piece of the body.
/// It takes any JSON, so a malformed value gets its own refusal, and `Debug`
/// never shows it. `null` is the same as leaving the field out.
#[derive(Default, Deserialize)]
#[serde(transparent)]
pub(super) struct SentImages<'a>(#[serde(borrow)] Option<&'a RawValue>);

impl std::fmt::Debug for SentImages<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SentImages(..)")
    }
}

/// The images of one message, each still a piece of the body.
pub(super) type ImageList<'a> = FirstOf<&'a RawValue, MAX_COUNT>;

impl<'a> SentImages<'a> {
    pub(super) fn list(&self) -> Result<ImageList<'a>, ImageRefusal> {
        self.0.map_or_else(
            || Ok(FirstOf::default()),
            |list| serde_json::from_str(list.get()).map_err(|_| ImageRefusal::Invalid),
        )
    }
}

/// The two fields of an image. Any other, such as its name, is skipped.
#[derive(Deserialize)]
struct SentImage<'a> {
    #[serde(borrow)]
    media_type: Cow<'a, str>,
    #[serde(borrow)]
    data: Cow<'a, str>,
}

/// The images of a request, decoded.
pub(super) struct Accepted {
    /// Those of each message.
    pub(super) images: Vec<Vec<ChatImage>>,
    /// Characters their data had, which the limit of the text leaves out.
    pub(super) data_chars: usize,
}

/// Every way a request with images is refused. The codes are a public contract
/// (`docs/frontend-api.md` §4.16).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ImageRefusal {
    /// Images are off, or the provider takes none.
    Unavailable,
    TooMany,
    TooLarge,
    Type,
    Invalid,
    /// An assistant message carries images.
    NotAQuestion,
    /// Every place to read a large body is taken, or this person has one.
    Busy,
    /// The body took too long to arrive.
    TimedOut,
}

impl ImageRefusal {
    pub(super) const fn code(self) -> &'static str {
        match self {
            Self::Unavailable => "images_unavailable",
            Self::TooMany => "images_too_many",
            Self::TooLarge => "image_too_large",
            Self::Type => "image_type",
            Self::Invalid | Self::NotAQuestion => "image_invalid",
            Self::Busy => "images_busy",
            Self::TimedOut => "images_timeout",
        }
    }

    /// A body that took too long is not a 408: Chromium repeats by itself a
    /// POST that gets one on a connection already used.
    pub(super) const fn status(self) -> StatusCode {
        match self {
            Self::Busy => StatusCode::TOO_MANY_REQUESTS,
            _ => StatusCode::BAD_REQUEST,
        }
    }

    pub(super) fn message(self) -> String {
        match self {
            Self::Unavailable => "this server does not accept images in a question".to_owned(),
            Self::TooMany => format!("at most {MAX_COUNT} images per request are accepted"),
            Self::TooLarge => format!(
                "an image exceeds {MAX_BYTES} bytes or {MAX_SIDE} pixels on its longest side"
            ),
            Self::Type => "an image is not a readable, still PNG, JPEG or WebP of the type it \
                           declares"
                .to_owned(),
            Self::Invalid => "an image must be an object with `media_type` and base64 `data`, \
                              without a prefix"
                .to_owned(),
            Self::NotAQuestion => "only a user message can carry images".to_owned(),
            Self::Busy => {
                "the server is reading other questions with images; try again in a moment"
                    .to_owned()
            }
            Self::TimedOut => "the question with images took too long to arrive".to_owned(),
        }
    }
}

/// Check the images of a whole request, given as `(from the person, images)`
/// for each message, and decode them. `accepted` says whether this server takes
/// images at all. The cheap refusals come before any decoding.
pub(super) fn accept(
    messages: &[(bool, &SentImages<'_>)],
    accepted: bool,
) -> Result<Accepted, ImageRefusal> {
    let lists: Vec<_> = messages.iter().map(|(_, images)| images.list()).collect();
    // What is not a list is something too. An empty list is not.
    let any = |list: &Result<ImageList<'_>, _>| list.as_ref().map_or(true, |list| list.count > 0);
    if !accepted && lists.iter().any(any) {
        return Err(ImageRefusal::Unavailable);
    }
    if lists
        .iter()
        .zip(messages)
        .any(|(list, (person, _))| !person && any(list))
    {
        return Err(ImageRefusal::NotAQuestion);
    }
    let lists = lists.into_iter().collect::<Result<Vec<_>, _>>()?;
    if lists.iter().map(|list| list.count).sum::<usize>() > MAX_COUNT {
        return Err(ImageRefusal::TooMany);
    }
    let mut data_chars = 0;
    let images = lists
        .into_iter()
        .map(|list| {
            let images = list.items.into_iter();
            images
                .map(|image| {
                    // A list of two texts would pass for the two fields.
                    let object = Some(image.get()).filter(|image| image.starts_with('{'));
                    let image: SentImage<'_> = object
                        .and_then(|image| serde_json::from_str(image).ok())
                        .ok_or(ImageRefusal::Invalid)?;
                    data_chars += image.data.len();
                    accept_one(&image)
                })
                .collect()
        })
        .collect::<Result<_, _>>()?;
    Ok(Accepted { images, data_chars })
}

fn accept_one(image: &SentImage<'_>) -> Result<ChatImage, ImageRefusal> {
    let data = image.data.as_ref();
    if data.is_empty() {
        return Err(ImageRefusal::Invalid);
    }
    if data.len() > MAX_DATA_CHARS {
        return Err(ImageRefusal::TooLarge);
    }
    let bytes = STANDARD.decode(data).map_err(|_| ImageRefusal::Invalid)?;
    if bytes.len() > MAX_BYTES {
        return Err(ImageRefusal::TooLarge);
    }
    let (media_type, width, height) = inspect(&bytes).ok_or(ImageRefusal::Type)?;
    if media_type.as_str() != image.media_type {
        return Err(ImageRefusal::Type);
    }
    if width.max(height) > MAX_SIDE {
        return Err(ImageRefusal::TooLarge);
    }
    Ok(ChatImage::new(media_type, bytes))
}

/// The format and the size in pixels the bytes themselves state, or `None` when
/// they are not one still image of an accepted format with a readable header.
fn inspect(bytes: &[u8]) -> Option<(ImageMediaType, u32, u32)> {
    let (media_type, (width, height)) = if bytes.starts_with(PNG_SIGNATURE) {
        (ImageMediaType::Png, png_size(bytes)?)
    } else if bytes.starts_with(&[0xFF, 0xD8]) {
        (ImageMediaType::Jpeg, jpeg_size(bytes)?)
    } else if bytes.starts_with(b"RIFF") {
        (ImageMediaType::Webp, webp_size(bytes)?)
    } else {
        return None;
    };
    (width > 0 && height > 0).then_some((media_type, width, height))
}

fn be_u32(bytes: &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(bytes.get(..4)?.try_into().ok()?))
}

const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

/// The size in `IHDR`, once every chunk up to `IEND` is whole and none belongs
/// to an animation (<https://www.w3.org/TR/png-3/#5DataRep>). The checksum of
/// `IHDR` is checked too, so a size edited by hand is not believed.
fn png_size(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut rest = bytes.strip_prefix(PNG_SIGNATURE)?;
    let mut size = None;
    let mut pixels = false;
    loop {
        let length = usize::try_from(be_u32(rest)?).ok()?;
        let body = rest.get(4..)?;
        let checked = body.get(..length.checked_add(4)?)?;
        let crc = be_u32(body.get(checked.len()..)?)?;
        let (kind, data) = checked.split_at(4);
        match kind {
            b"IHDR" => {
                if size.is_some() || length != 13 || crc32(checked) != crc {
                    return None;
                }
                size = Some((be_u32(data)?, be_u32(&data[4..])?));
            }
            _ if size.is_none() => return None,
            b"acTL" | b"fcTL" | b"fdAT" => return None,
            b"IDAT" => pixels = true,
            b"IEND" => return size.filter(|_| pixels),
            _ => {}
        }
        rest = body.get(checked.len() + 4..)?;
    }
}

/// The CRC-32 of a PNG chunk. Bit by bit: it only covers the 17 bytes of `IHDR`.
fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc, byte| {
        (0..8).fold(crc ^ u32::from(*byte), |crc, _| {
            (crc >> 1) ^ (0xEDB8_8320 & 0u32.wrapping_sub(crc & 1))
        })
    })
}

/// The size in the frame header, reached segment by segment so that the
/// thumbnail inside an EXIF block is never taken for it. Only the baseline and
/// progressive frames that decoders commonly take, and only one before the scan
/// (<https://www.w3.org/Graphics/JPEG/itu-t81.pdf>, annex B).
fn jpeg_size(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut rest = bytes.get(2..)?;
    let mut size = None;
    loop {
        rest = rest.strip_prefix(&[0xFF])?;
        // Any number of 0xFF may come before the marker itself.
        while let Some(after) = rest.strip_prefix(&[0xFF]) {
            rest = after;
        }
        let (marker, after) = rest.split_first()?;
        let length = usize::from(u16::from_be_bytes(after.get(..2)?.try_into().ok()?));
        let segment = after.get(..length)?.get(2..)?;
        match marker {
            0xC0..=0xC2 => {
                let &[_, h1, h0, w1, w0, ..] = segment else {
                    return None;
                };
                if size.is_some() {
                    return None;
                }
                size = Some((
                    u32::from(u16::from_be_bytes([w1, w0])),
                    u32::from(u16::from_be_bytes([h1, h0])),
                ));
            }
            0xDA => return size,
            // Tables, application data, comments and restart intervals.
            0xC4 | 0xDB | 0xDD | 0xE0..=0xEF | 0xFE => {}
            _ => return None,
        }
        rest = &after[length..];
    }
}

/// The size of a still WebP. An extended file states it twice, on its canvas and
/// in the picture, and the two must agree
/// (<https://developers.google.com/speed/webp/docs/riff_container>).
fn webp_size(bytes: &[u8]) -> Option<(u32, u32)> {
    let le = |bytes: &[u8]| -> Option<usize> {
        usize::try_from(u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?)).ok()
    };
    let riff = bytes.get(8..)?.get(..le(&bytes[4..])?)?;
    let mut rest = riff.strip_prefix(b"WEBP")?;
    let mut canvas = None;
    let mut picture = None;
    while !rest.is_empty() {
        let kind = rest.get(..4)?;
        let length = le(&rest[4..])?;
        let data = rest.get(8..)?.get(..length)?;
        match kind {
            b"VP8X" => {
                let &[flags, _, _, _, w0, w1, w2, h0, h1, h2] = data else {
                    return None;
                };
                const ANIMATION: u8 = 0b10;
                if flags & ANIMATION != 0 || canvas.is_some() || picture.is_some() {
                    return None;
                }
                canvas = Some((
                    u32::from_le_bytes([w0, w1, w2, 0]) + 1,
                    u32::from_le_bytes([h0, h1, h2, 0]) + 1,
                ));
            }
            b"ANIM" | b"ANMF" => return None,
            b"VP8 " | b"VP8L" if picture.is_some() => return None,
            b"VP8 " => picture = Some(lossy_size(data)?),
            b"VP8L" => picture = Some(lossless_size(data)?),
            _ => {}
        }
        // Chunks are padded to an even length; the last may leave the pad out.
        let next = 8 + length + length % 2;
        rest = rest.get(next..).unwrap_or_default();
    }
    picture.filter(|picture| canvas.is_none_or(|canvas| canvas == *picture))
}

/// The size in the key frame header of a VP8 stream (RFC 6386, section 9.1).
fn lossy_size(data: &[u8]) -> Option<(u32, u32)> {
    let &[tag, _, _, 0x9D, 0x01, 0x2A, w0, w1, h0, h1, ..] = data else {
        return None;
    };
    let side = |low, high| u32::from(u16::from_le_bytes([low, high]) & 0x3FFF);
    (tag & 1 == 0).then(|| (side(w0, w1), side(h0, h1)))
}

/// The size in the header of a lossless stream: 14 bits a side, less one, then
/// the alpha bit and a version that is zero.
fn lossless_size(data: &[u8]) -> Option<(u32, u32)> {
    let &[0x2F, b0, b1, b2, b3, ..] = data else {
        return None;
    };
    let bits = u32::from_le_bytes([b0, b1, b2, b3]);
    (bits >> 29 == 0).then_some(((bits & 0x3FFF) + 1, (bits >> 14 & 0x3FFF) + 1))
}
