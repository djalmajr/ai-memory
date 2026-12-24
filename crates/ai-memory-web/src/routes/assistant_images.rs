//! The images of an assistant question: what the route accepts and refuses,
//! decided from the bytes before any model call.
//!
//! Nothing here decodes a picture. The headers give the format and the size in
//! pixels, and the containers are walked only to find an animation. No refusal
//! repeats what was sent.

use ai_memory_llm::{ChatImage, ImageMediaType};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::Value;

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

/// The `images` of one message, as sent and not checked yet. It takes any JSON,
/// so a malformed value gets its own refusal, and `Debug` never shows it.
#[derive(Default, Deserialize)]
#[serde(transparent)]
pub(super) struct SentImages(Value);

impl std::fmt::Debug for SentImages {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SentImages(..)")
    }
}

impl SentImages {
    /// Whether the message brings anything in the field. `null` and an empty
    /// list are the same as leaving it out.
    pub(super) fn any(&self) -> bool {
        !(self.0.is_null() || self.0.as_array().is_some_and(Vec::is_empty))
    }

    /// Characters of the image data, which the limit of the text leaves out.
    pub(super) fn data_chars(&self) -> usize {
        self.0
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|image| image.get("data")?.as_str())
            .map(str::len)
            .sum()
    }

    fn list(&self) -> Result<&[Value], ImageRefusal> {
        match &self.0 {
            Value::Null => Ok(&[]),
            Value::Array(images) => Ok(images),
            _ => Err(ImageRefusal::Invalid),
        }
    }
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
}

impl ImageRefusal {
    pub(super) const fn code(self) -> &'static str {
        match self {
            Self::Unavailable => "images_unavailable",
            Self::TooMany => "images_too_many",
            Self::TooLarge => "image_too_large",
            Self::Type => "image_type",
            Self::Invalid | Self::NotAQuestion => "image_invalid",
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
        }
    }
}

/// Check the images of a whole request, given as `(from the person, images)`
/// for each message, and decode them. `accepted` says whether this server takes
/// images at all. The cheap refusals come before any decoding.
pub(super) fn accept(
    messages: &[(bool, &SentImages)],
    accepted: bool,
) -> Result<Vec<Vec<ChatImage>>, ImageRefusal> {
    if !messages.iter().any(|(_, images)| images.any()) {
        return Ok(vec![Vec::new(); messages.len()]);
    }
    if !accepted {
        return Err(ImageRefusal::Unavailable);
    }
    if messages
        .iter()
        .any(|(person, images)| !person && images.any())
    {
        return Err(ImageRefusal::NotAQuestion);
    }
    let lists = messages
        .iter()
        .map(|(_, images)| images.list())
        .collect::<Result<Vec<_>, _>>()?;
    if lists.iter().map(|list| list.len()).sum::<usize>() > MAX_COUNT {
        return Err(ImageRefusal::TooMany);
    }
    lists
        .into_iter()
        .map(|list| list.iter().map(accept_one).collect())
        .collect()
}

fn accept_one(image: &Value) -> Result<ChatImage, ImageRefusal> {
    let field = |name| image.get(name).and_then(Value::as_str);
    let (Some(declared), Some(data)) = (field("media_type"), field("data")) else {
        return Err(ImageRefusal::Invalid);
    };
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
    if media_type.as_str() != declared {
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
