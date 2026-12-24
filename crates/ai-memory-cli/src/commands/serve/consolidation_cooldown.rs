//! Persistent billing pause and in-memory provider-outage pause for the
//! HTTP server's session-consolidation worker.

use std::path::{Path, PathBuf};
use std::time::Duration;

use ai_memory_llm::{LlmError, LlmResult, ProviderConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::{Config, ConsolidationSettings};

const STATE_FILE: &str = "session-consolidation-cooldown.json";

#[derive(Deserialize, Serialize)]
struct State {
    route: [u8; 32],
    retry_at: i64,
}

/// Schedule of the provider-outage pause: it starts at `initial` and doubles
/// for each further outage in a row, up to `max`.
#[derive(Clone, Copy)]
pub(super) struct OutagePause {
    pub(super) initial: Duration,
    pub(super) max: Duration,
}

impl From<&ConsolidationSettings> for OutagePause {
    fn from(settings: &ConsolidationSettings) -> Self {
        Self {
            initial: Duration::from_secs(settings.outage_pause_initial_secs),
            max: Duration::from_secs(settings.outage_pause_max_secs),
        }
    }
}

impl OutagePause {
    fn delay(self, streak: u32, retry_hint: Duration) -> Duration {
        self.initial
            .saturating_mul(2_u32.saturating_pow(streak))
            .max(retry_hint)
            .min(self.max)
    }
}

pub(super) struct ConsolidationCooldown {
    path: PathBuf,
    route: [u8; 32],
    retry_at: i64,
    restart_retry_at: i64,
    quota_cooldown: Duration,
    outage_pause: OutagePause,
    outage_retry_at: Option<tokio::time::Instant>,
    outage_streak: u32,
}

impl ConsolidationCooldown {
    pub(super) fn open(
        data_dir: &Path,
        route: [u8; 32],
        quota_cooldown: Duration,
        outage_pause: OutagePause,
    ) -> Self {
        let path = data_dir.join(STATE_FILE);
        let state = match std::fs::read(&path) {
            Ok(bytes) => match serde_json::from_slice::<State>(&bytes) {
                Ok(state) => Some(state),
                Err(_) => {
                    tracing::warn!("invalid session consolidation cooldown state");
                    None
                }
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => {
                tracing::warn!(kind = ?error.kind(), "could not read session consolidation cooldown");
                None
            }
        };
        let restart_retry_at = state
            .filter(|state| state.route == route)
            .map_or(0, |state| state.retry_at);
        Self {
            path,
            route,
            retry_at: restart_retry_at,
            restart_retry_at,
            quota_cooldown,
            outage_pause,
            outage_retry_at: None,
            outage_streak: 0,
        }
    }

    pub(super) fn billing_delays(&self, error: &LlmError) -> Option<(Duration, Duration)> {
        match error {
            LlmError::FallbackQuotaExhausted {
                retry_after,
                restart_retry_after,
                ..
            } => Some((*retry_after, *restart_retry_after)),
            error if error.is_quota_exhausted() => {
                let delay = error
                    .retry_after()
                    .unwrap_or_default()
                    .max(self.quota_cooldown)
                    .min(Duration::from_secs(3600).max(self.quota_cooldown));
                Some((delay, delay))
            }
            _ => None,
        }
    }

    pub(super) fn remaining(&self, now: i64) -> Option<Duration> {
        let billing_micros = self
            .retry_at
            .checked_sub(now)
            .and_then(|micros| u64::try_from(micros).ok().filter(|micros| *micros != 0));
        let billing_delay = billing_micros
            .map(Duration::from_micros)
            .unwrap_or_default();
        let outage_delay = self.outage_retry_at.map_or(Duration::ZERO, |deadline| {
            deadline.saturating_duration_since(tokio::time::Instant::now())
        });
        let delay = billing_delay.max(outage_delay);
        (!delay.is_zero()).then_some(delay)
    }

    pub(super) fn pause(&mut self, now: i64, delay: Duration, restart_delay: Duration) {
        let deadline = |delay: Duration| {
            now.saturating_add(i64::try_from(delay.as_micros()).unwrap_or(i64::MAX))
        };
        // The live chain still knows which candidates can be tried early.
        // After a restart the individual circuits are gone, so keep the
        // latest known deadline until a real queued consolidation succeeds.
        self.retry_at = deadline(delay);
        self.restart_retry_at = self.restart_retry_at.max(deadline(restart_delay));
        self.persist();
    }

    /// Pause the whole queue for a route-wide provider outage. The returned
    /// streak is one for the first outage and grows for each consecutive one.
    /// This deadline is deliberately process-local: a restart must probe the
    /// provider immediately instead of inheriting an outage deadline.
    ///
    /// `error` is `None` when the consolidator refused the answer instead.
    /// `fallback_failure` says that the failure is a fallback's own, given
    /// while a candidate before it was out with a 503: the route is out all the
    /// same.
    pub(super) fn outage_pause(
        &mut self,
        error: Option<&LlmError>,
        fallback_failure: bool,
    ) -> Option<(Duration, u32)> {
        if !fallback_failure && !error.is_some_and(LlmError::is_provider_unavailable) {
            return None;
        }
        let retry_hint = error.and_then(LlmError::retry_after).unwrap_or_default();
        let delay = self.outage_pause.delay(self.outage_streak, retry_hint);
        self.outage_streak = self.outage_streak.saturating_add(1);
        self.outage_retry_at = Some(tokio::time::Instant::now() + delay);
        Some((delay, self.outage_streak))
    }

    /// A written page or an HTTP 2xx response proves the route is alive again.
    pub(super) fn clear_outage(&mut self) {
        self.outage_retry_at = None;
        self.outage_streak = 0;
    }

    #[cfg(test)]
    pub(super) fn outage_streak(&self) -> u32 {
        self.outage_streak
    }

    pub(super) fn clear(&mut self, now: i64) {
        if self.restart_retry_at > now {
            self.retry_at = now;
            self.restart_retry_at = now;
            self.persist();
        }
    }

    fn persist(&self) {
        let persisted = serde_json::to_vec(&State {
            route: self.route,
            retry_at: self.restart_retry_at,
        })
        .is_ok_and(|bytes| ai_memory_wiki::write_atomic(&self.path, &bytes).is_ok());
        if !persisted {
            tracing::warn!("could not persist session consolidation cooldown");
        }
    }
}

// Match the effective consolidation chain, including candidate order and the
// names of explicit credential sources. Never read or hash credential values.
pub(super) fn route_fingerprint(config: &Config) -> LlmResult<[u8; 32]> {
    let mut digest = Sha256::new();
    digest.update(b"session-consolidation-route-v1");
    let mut candidate =
        |provider: &ProviderConfig, key_env: Option<&str>, key_file: Option<&Path>| {
            let endpoint = provider
                .base_url
                .as_deref()
                .and_then(|url| reqwest::Url::parse(url).ok());
            let port = endpoint
                .as_ref()
                .and_then(reqwest::Url::port)
                .map_or_else(String::new, |port| port.to_string());
            for part in [
                provider.provider.name(),
                &provider.model,
                endpoint.as_ref().map_or("", |url| url.scheme()),
                endpoint
                    .as_ref()
                    .and_then(|url| url.host_str())
                    .unwrap_or(""),
                &port,
                endpoint.as_ref().map_or("", |url| url.path()),
                key_env.unwrap_or(""),
            ] {
                digest.update((part.len() as u64).to_le_bytes());
                digest.update(part.as_bytes());
            }
            let key_file = key_file.map_or(&[][..], |path| path.as_os_str().as_encoded_bytes());
            digest.update((key_file.len() as u64).to_le_bytes());
            digest.update(key_file);
        };
    if let Some(task) = config.llm_task_configs.get("consolidation") {
        let settings = config.llm.get("consolidation");
        let key_env = settings.and_then(|task| task.api_key_env.as_deref());
        let key_file = if key_env.is_none() {
            config.llm_api_key_file.as_deref()
        } else {
            None
        };
        candidate(&task.primary, key_env, key_file);
        for (index, provider) in task.fallbacks.iter().enumerate() {
            let key_env = settings
                .and_then(|task| task.fallbacks.get(index))
                .and_then(|profile| profile.api_key_env.as_deref());
            candidate(provider, key_env, None);
        }
    } else if let Some(primary) = config.llm_provider_config()? {
        candidate(&primary, None, config.llm_api_key_file.as_deref());
        for (provider, profile) in config
            .llm_fallback_configs
            .iter()
            .zip(&config.llm_fallbacks)
        {
            candidate(provider, profile.api_key_env.as_deref(), None);
        }
    }
    Ok(digest.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The schedule an operator who sets nothing gets.
    fn default_pause() -> OutagePause {
        OutagePause::from(&ConsolidationSettings::default())
    }

    fn unavailable(retry_after: Option<Duration>) -> LlmError {
        LlmError::Provider {
            status: 503,
            body: "overloaded".into(),
            retry_after,
        }
    }

    #[tokio::test(start_paused = true)]
    async fn provider_outage_pause_follows_the_configured_bounds() {
        let dir = tempfile::tempdir().unwrap();
        let open = |initial, max| {
            ConsolidationCooldown::open(
                dir.path(),
                [0; 32],
                Duration::from_secs(15),
                OutagePause {
                    initial: Duration::from_secs(initial),
                    max: Duration::from_secs(max),
                },
            )
        };
        for (initial, max, expected) in [
            (10, 45, [10, 20, 40, 45, 45]),
            (30, 30, [30, 30, 30, 30, 30]),
            (1, 3600, [1, 2, 4, 8, 16]),
        ] {
            let mut cooldown = open(initial, max);
            for seconds in expected {
                assert_eq!(
                    cooldown
                        .outage_pause(Some(&unavailable(None)), false)
                        .unwrap()
                        .0,
                    Duration::from_secs(seconds),
                    "{initial}..{max}"
                );
            }
        }
        // The provider's hint stops at the configured maximum, below and above
        // the default one.
        for (max, hint, expected) in [(45, 90, 45), (3600, 1800, 1800), (3600, 7200, 3600)] {
            assert_eq!(
                open(10, max)
                    .outage_pause(Some(&unavailable(Some(Duration::from_secs(hint)))), false)
                    .unwrap()
                    .0,
                Duration::from_secs(expected),
                "max {max}, hint {hint}"
            );
        }
        // A long streak keeps the maximum instead of overflowing.
        let mut cooldown = open(60, 600);
        for _ in 0..100 {
            cooldown
                .outage_pause(Some(&unavailable(None)), false)
                .unwrap();
        }
        assert_eq!(cooldown.remaining(0), Some(Duration::from_secs(600)));
    }

    #[test]
    fn restart_honors_the_longest_deadline_until_a_real_success_clears_it() {
        let dir = tempfile::tempdir().unwrap();
        let open = || {
            ConsolidationCooldown::open(
                dir.path(),
                [0; 32],
                Duration::from_secs(15),
                default_pause(),
            )
        };
        let mut live = open();
        let short = Duration::from_secs(15);
        let long = Duration::from_secs(30);
        let short_deadline = 15_000_000;
        live.pause(0, short, long);
        assert_eq!(live.remaining(short_deadline), None);
        assert_eq!(open().remaining(short_deadline), Some(short));
        assert_eq!(open().remaining(30_000_000), None);

        // A later failed attempt can set a shorter live pause without
        // discarding a previous candidate's still-active longer deadline.
        let shorter_retry = Duration::from_secs(5);
        live.pause(short_deadline, shorter_retry, shorter_retry);
        assert_eq!(live.remaining(20_000_000), None);
        assert_eq!(open().remaining(20_000_000), Some(Duration::from_secs(10)));

        live.clear(20_000_000);
        assert_eq!(open().remaining(20_000_000), None);
    }

    #[tokio::test(start_paused = true)]
    async fn provider_outage_pause_uses_the_bounded_streak_schedule() {
        let dir = tempfile::tempdir().unwrap();
        let mut cooldown = ConsolidationCooldown::open(
            dir.path(),
            [0; 32],
            Duration::from_secs(15),
            default_pause(),
        );
        let error = LlmError::AmbiguousRetryExhausted {
            class: "provider",
            status: Some(503),
        };
        for (index, expected) in [60, 120, 240, 480, 600, 600].into_iter().enumerate() {
            let (delay, streak) = cooldown.outage_pause(Some(&error), false).unwrap();
            assert_eq!(delay, Duration::from_secs(expected));
            assert_eq!(streak, u32::try_from(index).unwrap() + 1);
            assert_eq!(
                cooldown.remaining(1_000),
                Some(Duration::from_secs(expected))
            );
        }
        cooldown.clear_outage();
        assert_eq!(cooldown.outage_streak(), 0);
        assert_eq!(cooldown.remaining(1_000), None);
    }

    #[tokio::test(start_paused = true)]
    async fn remaining_is_the_later_of_the_billing_and_outage_deadlines() {
        let dir = tempfile::tempdir().unwrap();
        let mut cooldown = ConsolidationCooldown::open(
            dir.path(),
            [0; 32],
            Duration::from_secs(15),
            default_pause(),
        );
        let billing = Duration::from_secs(300);
        cooldown.pause(0, billing, billing);
        let error = LlmError::AmbiguousRetryExhausted {
            class: "provider",
            status: Some(503),
        };
        let (outage, _) = cooldown.outage_pause(Some(&error), false).unwrap();
        assert_eq!(outage, Duration::from_secs(60));
        assert_eq!(cooldown.remaining(0), Some(billing));

        let short = Duration::from_secs(30);
        cooldown.pause(0, short, short);
        assert_eq!(cooldown.remaining(0), Some(outage));
    }

    #[tokio::test(start_paused = true)]
    async fn provider_outage_honors_retry_hint_and_is_not_persisted() {
        let dir = tempfile::tempdir().unwrap();
        let mut cooldown = ConsolidationCooldown::open(
            dir.path(),
            [0; 32],
            Duration::from_secs(15),
            default_pause(),
        );
        let error = LlmError::Provider {
            status: 503,
            body: "overloaded".into(),
            retry_after: Some(Duration::from_secs(90)),
        };
        let (delay, streak) = cooldown.outage_pause(Some(&error), false).unwrap();
        assert_eq!(delay, Duration::from_secs(90));
        assert_eq!(streak, 1);
        assert_eq!(cooldown.remaining(0), Some(Duration::from_secs(90)));
        assert_eq!(
            ConsolidationCooldown::open(
                dir.path(),
                [0; 32],
                Duration::from_secs(15),
                default_pause()
            )
            .remaining(0),
            None
        );

        let mut capped = ConsolidationCooldown::open(
            dir.path(),
            [1; 32],
            Duration::from_secs(15),
            default_pause(),
        );
        let huge = LlmError::Provider {
            status: 503,
            body: "overloaded".into(),
            retry_after: Some(Duration::from_secs(3600)),
        };
        assert_eq!(
            capped.outage_pause(Some(&huge), false).unwrap().0,
            Duration::from_secs(600)
        );
    }

    #[test]
    fn route_fingerprint_covers_endpoint_and_ignores_url_credentials() {
        let mut config = Config {
            llm_provider: Some("openai".into()),
            llm_base_url: Some("https://fake-user:fake-secret@example.invalid/v1?key=fake".into()),
            ..Config::default()
        };
        let route = route_fingerprint(&config).unwrap();
        config.llm_base_url =
            Some("https://different-user:different-secret@example.invalid/v1?key=other".into());
        assert_eq!(route_fingerprint(&config).unwrap(), route);
        config.llm_base_url = Some("https://example.invalid/v2".into());
        assert_ne!(route_fingerprint(&config).unwrap(), route);
    }
}
