//! Speech to text through an OpenAI-format service
//! (`POST {base}/audio/transcriptions`).
//!
//! The recording and the bearer key travel in one request, so the client
//! follows no redirect at all: the configured URL is the only host that ever
//! receives them. A failure carries at most the HTTP status, never the
//! service's own message, because callers show and log it.

use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use reqwest::{StatusCode, Url};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;

use crate::response::response_bytes_limited;

/// Wait before the single retry of a busy (`503`) service. One recording
/// takes a second or two, so a slot is usually free by then.
const BUSY_RETRY_DELAY: Duration = Duration::from_millis(500);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// A transcript of minutes of speech is a few KiB.
const MAX_RESPONSE_BYTES: usize = 1024 * 1024;

/// Where and how to transcribe. `Debug` redacts the key.
#[derive(Debug, Clone)]
pub struct TranscriptionConfig {
    /// Service root, for example `http://127.0.0.1:8000/v1`.
    pub base_url: String,
    /// Model name sent with every recording.
    pub model: String,
    /// Bearer key; `None` for a service that needs no key.
    pub api_key: Option<SecretString>,
    /// Language hint passed through as given.
    pub language: Option<String>,
}

/// A configuration the client refuses. No variant repeats the value it
/// refuses: the base URL may embed a credential.
#[derive(Debug, thiserror::Error)]
pub enum TranscriptionConfigError {
    /// The base URL does not parse as `http(s)://host/...`.
    #[error("transcription_base_url must be an http:// or https:// URL")]
    InvalidBaseUrl,
    /// The base URL carries `user:password@`.
    #[error(
        "transcription_base_url must not contain a username or password; use transcription_api_key"
    )]
    CredentialsInBaseUrl,
    /// The model is blank.
    #[error("transcription_base_url is set but transcription_model is not; set both or neither")]
    MissingModel,
    /// The key cannot be an HTTP header value.
    #[error("transcription_api_key contains characters an HTTP header cannot carry")]
    InvalidApiKey,
    /// The HTTP client could not be built.
    #[error("could not build the transcription HTTP client")]
    Client,
}

impl TranscriptionConfig {
    /// Check everything that can be checked without building a client.
    ///
    /// # Errors
    /// Returns the first setting the client would refuse.
    pub fn validate(&self) -> Result<(), TranscriptionConfigError> {
        self.endpoint()?;
        self.authorization()?;
        if self.model.trim().is_empty() {
            return Err(TranscriptionConfigError::MissingModel);
        }
        Ok(())
    }

    fn endpoint(&self) -> Result<Url, TranscriptionConfigError> {
        let mut url = Url::parse(self.base_url.trim())
            .map_err(|_| TranscriptionConfigError::InvalidBaseUrl)?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(TranscriptionConfigError::InvalidBaseUrl);
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(TranscriptionConfigError::CredentialsInBaseUrl);
        }
        url.path_segments_mut()
            .map_err(|()| TranscriptionConfigError::InvalidBaseUrl)?
            .pop_if_empty()
            .extend(["audio", "transcriptions"]);
        Ok(url)
    }

    fn authorization(&self) -> Result<Option<HeaderValue>, TranscriptionConfigError> {
        let Some(key) = &self.api_key else {
            return Ok(None);
        };
        let mut value = HeaderValue::from_str(&format!("Bearer {}", key.expose_secret()))
            .map_err(|_| TranscriptionConfigError::InvalidApiKey)?;
        value.set_sensitive(true);
        Ok(Some(value))
    }
}

/// An audio container the service accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    /// WebM (Opus), what Chromium and Firefox record.
    Webm,
    /// Ogg (Opus).
    Ogg,
    /// MPEG-4 audio, what Safari records.
    M4a,
    /// RIFF/WAVE.
    Wav,
}

impl AudioFormat {
    /// The format a `Content-Type` names, ignoring parameters such as
    /// `codecs=opus`. `None` for anything the service does not accept.
    #[must_use]
    pub fn from_content_type(value: &str) -> Option<Self> {
        let essence = value.split(';').next().unwrap_or_default().trim();
        match essence.to_ascii_lowercase().as_str() {
            "audio/webm" => Some(Self::Webm),
            "audio/ogg" => Some(Self::Ogg),
            "audio/mp4" | "audio/m4a" | "audio/x-m4a" => Some(Self::M4a),
            "audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave" => Some(Self::Wav),
            _ => None,
        }
    }

    /// The format the leading bytes of a recording show, or `None` when they
    /// open none of the accepted containers.
    #[must_use]
    pub fn sniff(audio: &[u8]) -> Option<Self> {
        if audio.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
            Some(Self::Webm)
        } else if audio.starts_with(b"OggS") {
            Some(Self::Ogg)
        } else if audio.get(4..8) == Some(b"ftyp") {
            Some(Self::M4a)
        } else if audio.starts_with(b"RIFF") && audio.get(8..12) == Some(b"WAVE") {
            Some(Self::Wav)
        } else {
            None
        }
    }

    /// File name and media type of the upload part. Services pick the decoder
    /// by extension.
    const fn upload_names(self) -> (&'static str, &'static str) {
        match self {
            Self::Webm => ("recording.webm", "audio/webm"),
            Self::Ogg => ("recording.ogg", "audio/ogg"),
            Self::M4a => ("recording.m4a", "audio/mp4"),
            Self::Wav => ("recording.wav", "audio/wav"),
        }
    }
}

/// Why a recording did not become text. Holds nothing the service wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TranscriptionError {
    /// The service answered `503` twice.
    #[error("the transcription service is busy")]
    Busy,
    /// Any other failure, with the HTTP status when there was one.
    #[error("the transcription service failed (status {status:?})")]
    Service {
        /// HTTP status of the answer; `None` when no answer arrived.
        status: Option<u16>,
    },
}

#[derive(Deserialize)]
struct TranscriptionBody {
    text: String,
}

/// Client of one configured speech service.
#[derive(Clone)]
pub struct Transcriber {
    client: reqwest::Client,
    endpoint: Url,
    authorization: Option<HeaderValue>,
    model: String,
    language: Option<String>,
}

impl Transcriber {
    /// Build the client. Sends nothing.
    ///
    /// # Errors
    /// Refuses what [`TranscriptionConfig::validate`] refuses, and reports a
    /// client that could not be built.
    pub fn new(config: &TranscriptionConfig) -> Result<Self, TranscriptionConfigError> {
        config.validate()?;
        let client = reqwest::Client::builder()
            .user_agent(crate::DEFAULT_USER_AGENT)
            .connect_timeout(CONNECT_TIMEOUT)
            // An environment proxy would read the key and the recording of a
            // plain `http://` service, loopback included.
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .map_err(|_| TranscriptionConfigError::Client)?;
        Ok(Self {
            client,
            endpoint: config.endpoint()?,
            authorization: config.authorization()?,
            model: config.model.trim().to_owned(),
            language: config.language.clone(),
        })
    }

    /// Send one recording and return its text. Retries once, after a short
    /// wait, when the service has no free slot. The caller sets the overall
    /// time limit; dropping the future closes the connection.
    ///
    /// # Errors
    /// [`TranscriptionError::Busy`] after the second `503`, and
    /// [`TranscriptionError::Service`] for every other failure.
    pub async fn transcribe(
        &self,
        audio: &[u8],
        format: AudioFormat,
    ) -> Result<String, TranscriptionError> {
        let first = self.request(audio, format);
        // The body is one shared buffer, so the clone copies no audio.
        let second = first.try_clone();
        match (send(first).await, second) {
            (Err(TranscriptionError::Busy), Some(second)) => {
                tokio::time::sleep(BUSY_RETRY_DELAY).await;
                send(second).await
            }
            (result, _) => result,
        }
    }

    fn request(&self, audio: &[u8], format: AudioFormat) -> reqwest::RequestBuilder {
        let boundary = format!("ai-memory-{}", uuid::Uuid::new_v4().simple());
        let mut request = self
            .client
            .post(self.endpoint.clone())
            .header(
                CONTENT_TYPE,
                format!("multipart/form-data; boundary={boundary}"),
            )
            .body(self.multipart(&boundary, audio, format));
        if let Some(authorization) = &self.authorization {
            request = request.header(AUTHORIZATION, authorization.clone());
        }
        request
    }

    /// reqwest's `multipart` feature would add a dependency for this one
    /// fixed form. The random boundary cannot occur in the recording.
    fn multipart(&self, boundary: &str, audio: &[u8], format: AudioFormat) -> Vec<u8> {
        let mut head = String::new();
        let fields = [
            ("model", Some(self.model.as_str())),
            ("response_format", Some("json")),
            ("language", self.language.as_deref()),
        ];
        for (name, value) in fields {
            if let Some(value) = value {
                head.push_str(&format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
                ));
            }
        }
        let (file_name, media_type) = format.upload_names();
        head.push_str(&format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\nContent-Type: {media_type}\r\n\r\n"
        ));
        let tail = format!("\r\n--{boundary}--\r\n");
        let mut body = Vec::with_capacity(head.len() + audio.len() + tail.len());
        body.extend_from_slice(head.as_bytes());
        body.extend_from_slice(audio);
        body.extend_from_slice(tail.as_bytes());
        body
    }
}

async fn send(request: reqwest::RequestBuilder) -> Result<String, TranscriptionError> {
    let response = request
        .send()
        .await
        .map_err(|_| TranscriptionError::Service { status: None })?;
    let status = response.status();
    if status == StatusCode::SERVICE_UNAVAILABLE {
        return Err(TranscriptionError::Busy);
    }
    let failed = TranscriptionError::Service {
        status: Some(status.as_u16()),
    };
    if !status.is_success() {
        return Err(failed);
    }
    let bytes = response_bytes_limited(response, MAX_RESPONSE_BYTES)
        .await
        .map_err(|_| failed)?;
    serde_json::from_slice::<TranscriptionBody>(&bytes)
        .map(|body| body.text)
        .map_err(|_| failed)
}
