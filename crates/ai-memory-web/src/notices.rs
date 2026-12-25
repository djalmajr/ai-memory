//! When a measured fact becomes a notice: the `[notices]` settings.

use serde::{Deserialize, Serialize};

/// `[notices]`: what `GET /api/v1/assistant/notices` and the assistant's
/// `notices` tool tell a person without being asked by name.
///
/// Env form: `AI_MEMORY_NOTICES__PENDING_PROPOSAL_DAYS=30`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NoticeSettings {
    /// `false` leaves the list empty and takes the tool from the assistant.
    pub enabled: bool,
    /// A session summary that failed counts for this many days.
    pub failed_summary_days: u32,
    /// A provider whose last call failed counts for this many minutes.
    pub provider_error_minutes: u32,
    /// Days a proposal waits for a decision before it is a notice.
    pub pending_proposal_days: u32,
    /// Days a message or a handoff waits before it is a notice.
    pub unanswered_days: u32,
    /// Free disk below this share of the filesystem and also below
    /// `warn_free_disk_bytes` is a warning. `0` turns the warning off.
    pub min_free_disk_percent: u8,
    /// The most free bytes a warning needs, never under `min_free_disk_bytes`: a
    /// small share of a large disk still has room.
    pub warn_free_disk_bytes: u64,
    /// Free disk below this many bytes is an error. `0` turns the error off.
    pub min_free_disk_bytes: u64,
}

impl Default for NoticeSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            failed_summary_days: 7,
            provider_error_minutes: 15,
            pending_proposal_days: 14,
            unanswered_days: 7,
            min_free_disk_percent: 10,
            warn_free_disk_bytes: 20 * 1024 * 1024 * 1024,
            min_free_disk_bytes: 2 * 1024 * 1024 * 1024,
        }
    }
}

/// Longest period a setting in days takes: ten years.
const MAX_DAYS: u32 = 3_650;
/// Longest period of `provider_error_minutes`: a week.
const MAX_MINUTES: u32 = 7 * 24 * 60;
/// Most bytes a setting of free disk takes: 1 PiB.
const MAX_FREE_BYTES: u64 = 1 << 50;

impl NoticeSettings {
    /// Refuse a period of zero or one that is surely a typing mistake.
    ///
    /// # Errors
    /// The message names the key and what it takes.
    pub fn validate(&self) -> Result<(), String> {
        let periods = [
            ("failed_summary_days", self.failed_summary_days, MAX_DAYS),
            (
                "provider_error_minutes",
                self.provider_error_minutes,
                MAX_MINUTES,
            ),
            (
                "pending_proposal_days",
                self.pending_proposal_days,
                MAX_DAYS,
            ),
            ("unanswered_days", self.unanswered_days, MAX_DAYS),
        ];
        for (key, value, max) in periods {
            if !(1..=max).contains(&value) {
                return Err(format!(
                    "notices.{key} must be from 1 to {max}; got {value}"
                ));
            }
        }
        if self.min_free_disk_percent > 100 {
            return Err(format!(
                "notices.min_free_disk_percent must be from 0 to 100; got {}",
                self.min_free_disk_percent
            ));
        }
        for (key, value) in [
            ("min_free_disk_bytes", self.min_free_disk_bytes),
            ("warn_free_disk_bytes", self.warn_free_disk_bytes),
        ] {
            if value > MAX_FREE_BYTES {
                return Err(format!(
                    "notices.{key} must be from 0 to {MAX_FREE_BYTES} (1 PiB); got {value}"
                ));
            }
        }
        if self.warn_free_disk_bytes < self.min_free_disk_bytes {
            return Err(format!(
                "notices.warn_free_disk_bytes must not be less than \
                 notices.min_free_disk_bytes ({}); got {}",
                self.min_free_disk_bytes, self.warn_free_disk_bytes
            ));
        }
        Ok(())
    }
}
