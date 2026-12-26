//! The turns that a person may still rate, in memory and nowhere else.
//!
//! What is here is already the text of a case: [`super::CaseDraft::into_body`] ran
//! before it came in. It leaves by age, when its person has too many, when all of
//! them take too much, with its person and when its case is analyzed.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use jiff::Timestamp;

use super::{CaseOwner, CaseVoter, Rating, Turn};

/// The most turns of one person.
pub const RECENT_PER_PERSON: usize = 20;
/// The most bytes of all of them together.
pub const RECENT_MAX_BYTES: usize = 16 * 1024 * 1024;
/// What a turn is charged besides its text, so that thousands of short ones count.
const OVERHEAD_BYTES: usize = 1024;

/// A vote that was counted, and the day it counts in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Counted {
    pub(super) rating: Rating,
    pub(super) day: String,
}

/// What the votes on a turn did so far.
#[derive(Debug, Clone, Default)]
pub(super) struct Votes {
    pub(super) counted: Option<Counted>,
    /// The day in which its case took a place, when a vote made the case.
    pub(super) recorded_on: Option<String>,
    /// The day in which it was counted as left out.
    pub(super) discarded_on: Option<String>,
}

/// One turn that may be rated.
#[derive(Clone)]
pub(super) struct RecentTurn {
    pub(super) turn: Arc<Turn>,
    /// `None` once its case was analyzed: the text does not come back.
    pub(super) body: Option<Arc<str>>,
    pub(super) votes: Votes,
}

struct Entry {
    id: String,
    voter: CaseVoter,
    kept_at: Timestamp,
    recent: RecentTurn,
}

impl Entry {
    fn bytes(&self) -> usize {
        OVERHEAD_BYTES + self.recent.body.as_ref().map_or(0, |body| body.len())
    }
}

/// The turns of everybody, the oldest first.
pub(super) struct Recent {
    /// How long a turn stays. Zero keeps none.
    pub(super) period: Duration,
    entries: VecDeque<Entry>,
    bytes: usize,
    /// People who were deleted: a turn of theirs that was still running stays out.
    refused: HashSet<CaseOwner>,
}

impl Recent {
    pub(super) fn new(period: Duration) -> Self {
        Self {
            period,
            entries: VecDeque::new(),
            bytes: 0,
            refused: HashSet::new(),
        }
    }

    /// Keep a turn, and let go of the oldest ones that no longer fit. Whether it
    /// was kept.
    pub(super) fn keep(
        &mut self,
        id: String,
        voter: CaseVoter,
        turn: Arc<Turn>,
        body: Arc<str>,
        now: Timestamp,
    ) -> bool {
        self.expire(now);
        let refused = turn.owner.as_ref();
        if self.period.is_zero() || refused.is_some_and(|owner| self.refused.contains(owner)) {
            return false;
        }
        let entry = Entry {
            id,
            voter,
            kept_at: now,
            recent: RecentTurn {
                turn,
                body: Some(body),
                votes: Votes::default(),
            },
        };
        let theirs = |kept: &&Entry| kept.voter == entry.voter;
        if self.entries.iter().filter(theirs).count() >= RECENT_PER_PERSON {
            let oldest = self.entries.iter().position(|kept| theirs(&kept));
            if let Some(gone) = oldest.and_then(|at| self.entries.remove(at)) {
                self.bytes -= gone.bytes();
            }
        }
        self.bytes += entry.bytes();
        self.entries.push_back(entry);
        while self.bytes > RECENT_MAX_BYTES {
            let Some(gone) = self.entries.pop_front() else {
                break;
            };
            self.bytes -= gone.bytes();
        }
        true
    }

    /// The turn, for the person who asked and nobody else.
    pub(super) fn of(&mut self, id: &str, voter: &CaseVoter, now: Timestamp) -> Option<RecentTurn> {
        self.expire(now);
        let mut entries = self.entries.iter();
        let found = entries.find(|entry| entry.id == id && entry.voter == *voter);
        found.map(|entry| entry.recent.clone())
    }

    fn change(&mut self, which: impl Fn(&Entry) -> bool, change: impl FnOnce(&mut RecentTurn)) {
        if let Some(entry) = self.entries.iter_mut().find(|entry| which(entry)) {
            self.bytes -= entry.bytes();
            change(&mut entry.recent);
            self.bytes += entry.bytes();
        }
    }

    /// What a vote did, if the turn is still here. `before` is the mark of being left
    /// out that the vote started from. The day in which the turn was counted as left
    /// out meanwhile, when the vote gave it another place.
    pub(super) fn voted(
        &mut self,
        id: &str,
        before: Option<String>,
        mut votes: Votes,
    ) -> Option<String> {
        let mut twice = None;
        self.change(
            |entry| entry.id == id,
            |recent| {
                let now = recent.votes.discarded_on.take();
                if now != before {
                    if votes.recorded_on.is_some() || votes.discarded_on.is_some() {
                        twice = now;
                    } else {
                        votes.discarded_on = now;
                    }
                }
                recent.votes = votes;
            },
        );
        twice
    }

    /// Mark a turn that found no way into the file. Whether it is to be counted: a
    /// vote may have made its case, or counted it as left out.
    pub(super) fn leave_out(&mut self, case: &str, day: &str) -> bool {
        let mut counts = true;
        self.change(
            |entry| entry.recent.turn.case_id == case,
            |recent| {
                let votes = &mut recent.votes;
                counts = votes.recorded_on.is_none() && votes.discarded_on.is_none();
                if counts {
                    votes.discarded_on = Some(day.to_owned());
                }
            },
        );
        counts
    }

    /// The case has no place in the day.
    pub(super) fn discarded(&mut self, case: &str, day: &str) {
        self.change(
            |entry| entry.recent.turn.case_id == case,
            |recent| recent.votes.discarded_on = Some(day.to_owned()),
        );
    }

    /// Whether a turn that is still here was counted as left out.
    pub(super) fn was_discarded(&self, case: &str) -> bool {
        self.entries.iter().any(|entry| {
            entry.recent.turn.case_id == case && entry.recent.votes.discarded_on.is_some()
        })
    }

    /// The case was analyzed, so its text goes from here too.
    pub(super) fn analyzed(&mut self, case: &str) {
        self.change(
            |entry| entry.recent.turn.case_id == case,
            |recent| recent.body = None,
        );
    }

    /// Let go of the turns of these people. Those marked stay refused.
    pub(super) fn forget(&mut self, owners: &[(CaseOwner, bool)]) {
        self.retain(|entry| {
            let whose = entry.recent.turn.owner.as_ref();
            !owners.iter().any(|(owner, _)| Some(owner) == whose)
        });
        let stay = owners.iter().filter(|(_, stays_refused)| *stays_refused);
        self.refused.extend(stay.map(|(owner, _)| owner.clone()));
    }

    /// Let go of what is past its period.
    pub(super) fn expire(&mut self, now: Timestamp) {
        let period = self.period;
        self.retain(|entry| left(period, entry.kept_at, now) > Duration::ZERO);
    }

    fn retain(&mut self, stays: impl Fn(&Entry) -> bool) {
        self.entries.retain(stays);
        self.bytes = self.entries.iter().map(Entry::bytes).sum();
    }

    /// How long until the next one leaves by age. `None` when there is none.
    pub(super) fn next_expiry(&self, now: Timestamp) -> Option<Duration> {
        let mut lefts = self
            .entries
            .iter()
            .map(|kept| left(self.period, kept.kept_at, now));
        let first = lefts.next()?;
        Some(lefts.fold(first, Duration::min))
    }

    /// The people of the database who have a turn here.
    pub(super) fn people(&self) -> impl Iterator<Item = &str> {
        self.entries
            .iter()
            .filter_map(|entry| entry.recent.turn.owner.as_ref())
            .map(|CaseOwner(owner)| owner.as_str())
            .filter(|owner| owner.starts_with("id:"))
    }
}

/// How much of its period a turn has left. After the clock was set back that is never
/// more than the whole period.
fn left(period: Duration, kept_at: Timestamp, now: Timestamp) -> Duration {
    let age = now.duration_since(kept_at);
    period.saturating_sub(Duration::try_from(age).unwrap_or_default())
}

#[cfg(test)]
mod tests {
    use jiff::SignedDuration;

    use super::*;

    const HOUR: Duration = Duration::from_secs(3_600);

    fn voter(name: &str) -> CaseVoter {
        CaseVoter(name.to_owned())
    }

    fn keep(recent: &mut Recent, id: &str, who: &str, bytes: usize, now: Timestamp) -> bool {
        let turn = Turn {
            case_id: format!("case-{id}"),
            owner: Some(CaseOwner(who.to_owned())),
            at_us: now.as_microsecond(),
            reasons: Vec::new(),
            version: "test",
            model: "fake".into(),
            duration_ms: 1,
            model_ms: 1,
            admission_wait_ms: 0,
        };
        let body = "x".repeat(bytes).into();
        recent.keep(id.to_owned(), voter(who), Arc::new(turn), body, now)
    }

    fn has(recent: &mut Recent, id: &str, who: &str, now: Timestamp) -> bool {
        recent.of(id, &voter(who), now).is_some()
    }

    #[test]
    fn a_turn_leaves_when_its_period_ends() {
        let (mut recent, start) = (Recent::new(HOUR), Timestamp::now());
        keep(&mut recent, "old", "alice", 10, start);
        let later = start + SignedDuration::from_mins(30);
        keep(&mut recent, "new", "alice", 10, later);
        let almost = start + SignedDuration::from_mins(59);
        assert!(has(&mut recent, "old", "alice", almost));
        assert_eq!(recent.next_expiry(almost), Some(Duration::from_secs(60)));
        let end = start + SignedDuration::from_mins(60);
        assert!(!has(&mut recent, "old", "alice", end));
        assert!(has(&mut recent, "new", "alice", end));
        assert_eq!(recent.entries.len(), 1);
        assert_eq!(recent.bytes, OVERHEAD_BYTES + 10);
    }

    /// The limit of one person takes nothing from another.
    #[test]
    fn a_person_with_too_many_loses_their_oldest() {
        let (mut recent, now) = (Recent::new(HOUR), Timestamp::now());
        keep(&mut recent, "hers", "alice", 10, now);
        for at in 0..=RECENT_PER_PERSON {
            keep(&mut recent, &format!("his-{at}"), "walt", 10, now);
        }
        assert!(has(&mut recent, "hers", "alice", now));
        assert!(!has(&mut recent, "his-0", "walt", now));
        assert!(has(&mut recent, "his-1", "walt", now));
        assert!(has(&mut recent, "his-20", "walt", now));
        assert_eq!(recent.entries.len(), RECENT_PER_PERSON + 1);
    }

    /// Thousands of turns of many people never pass the limit of the server, long or
    /// short, and it is the oldest that leave.
    #[test]
    fn the_server_has_a_limit_of_bytes_and_the_oldest_leave_first() {
        for (turns, bytes) in [(200, super::super::CASE_MAX_BYTES), (4_000, 8 * 1024)] {
            let (mut recent, now) = (Recent::new(HOUR), Timestamp::now());
            for at in 0..turns {
                keep(&mut recent, &format!("{at}"), &format!("p{at}"), bytes, now);
                let held: usize = recent.entries.iter().map(Entry::bytes).sum();
                assert_eq!(held, recent.bytes);
                assert!(held <= 16 * 1024 * 1024, "{held}");
            }
            let fit = 16 * 1024 * 1024 / (bytes + OVERHEAD_BYTES);
            assert_eq!(recent.entries.len(), fit);
            assert!(!has(&mut recent, "0", "p0", now));
            let first = turns - fit;
            assert!(has(
                &mut recent,
                &format!("{first}"),
                &format!("p{first}"),
                now
            ));
        }
    }

    #[test]
    fn a_deleted_person_leaves_and_a_turn_still_running_stays_out() {
        let (mut recent, now) = (Recent::new(HOUR), Timestamp::now());
        for who in ["id:1", "actor:1", "id:2"] {
            assert!(keep(&mut recent, who, who, 10, now));
        }
        let owner = |name: &str| CaseOwner(name.to_owned());
        recent.forget(&[(owner("id:1"), true), (owner("actor:1"), false)]);
        assert_eq!(recent.people().collect::<Vec<_>>(), ["id:2"]);
        assert_eq!(recent.entries.len(), 1);
        assert!(!keep(&mut recent, "late", "id:1", 10, now));
        // The name may be of somebody new.
        assert!(keep(&mut recent, "late", "actor:1", 10, now));
    }

    /// A turn is left out while a vote on it is being written. Whichever place the
    /// vote gave it, it is counted once.
    #[test]
    fn a_turn_left_out_during_a_vote_has_one_place() {
        let day = |name: &str| Some(name.to_owned());
        for (recorded_on, discarded_on, twice, mark) in [
            (day("vote"), None, day("queue"), None),
            (None, day("vote"), day("queue"), day("vote")),
            // A good one gives no place, so the mark stays for the next.
            (None, None, None, day("queue")),
        ] {
            let (mut recent, now) = (Recent::new(HOUR), Timestamp::now());
            keep(&mut recent, "one", "alice", 10, now);
            let before = recent.of("one", &voter("alice"), now).unwrap().votes;
            assert!(recent.leave_out("case-one", "queue"));
            assert!(!recent.leave_out("case-one", "queue"), "only once");
            let votes = Votes {
                counted: None,
                recorded_on: recorded_on.clone(),
                discarded_on,
            };
            assert_eq!(recent.voted("one", before.discarded_on, votes), twice);
            let after = recent.of("one", &voter("alice"), now).unwrap().votes;
            assert_eq!((after.recorded_on, after.discarded_on), (recorded_on, mark));
            assert!(!recent.leave_out("case-one", "later"), "it has its place");
        }
        // One that nobody may rate any more is counted, and nothing is marked.
        let mut recent = Recent::new(HOUR);
        assert!(recent.leave_out("case-gone", "queue"));
    }

    #[test]
    fn with_no_period_nothing_is_kept() {
        let mut recent = Recent::new(Duration::ZERO);
        assert!(!keep(&mut recent, "one", "alice", 10, Timestamp::now()));
        assert!(recent.entries.is_empty());
    }
}
