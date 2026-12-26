//! The file of the assistant's cases by itself: under several threads, held by
//! somebody else, broken, or left half way by a crash. What a case has and who
//! reads it is tested through the routes, in the web crate.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ai_memory_core::{ActorContext, AuthLevel, IdentityKey, Sanitizer, UserId};
use ai_memory_store::assistant_cases::{
    AssistantCases, CASE_MAX_BYTES, COMMENT_MAX_CHARS, CaseAccess, CaseDay, CaseDraft, CaseMessage,
    CaseOwner, CasePage, CaseReason, CaseSettings, CaseStep, CaseVoter, Rateable, Rated, Rating,
};
use ai_memory_store::{Store, StoreError};
use jiff::{SignedDuration, Timestamp};
use rusqlite::Connection;

const KEPT: CaseSettings = CaseSettings {
    enabled: true,
    retention_days: 30,
    max_per_day: 1_000,
    slow_ms: 60_000,
    feedback_minutes: 60,
};

fn draft(at: Timestamp) -> CaseDraft {
    CaseDraft {
        owner: None,
        asker: None,
        scope: None,
        at,
        reasons: vec![CaseReason::Error],
        version: "test",
        model: "fake".into(),
        duration_ms: 1,
        model_ms: 1,
        admission_wait_ms: 0,
        question: CaseMessage {
            role: "user",
            text: "asked".into(),
            images: 0,
        },
        conversation: Vec::new(),
        mentions: Vec::new(),
        steps: Vec::new(),
        answer: None,
        error: None,
        page_texts: Vec::new(),
    }
}

fn of(owner: &CaseOwner) -> CaseDraft {
    CaseDraft {
        owner: Some(owner.clone()),
        ..draft(Timestamp::now())
    }
}

fn open(folder: &Path, settings: CaseSettings) -> Arc<AssistantCases> {
    let cases = AssistantCases::open(folder, settings, Sanitizer::builtin());
    Arc::new(cases.unwrap().unwrap())
}

async fn all(cases: &AssistantCases) -> CasePage {
    cases.list(CaseAccess::All, None, 1_000).await.unwrap()
}

/// Hold the file as another process would.
fn hold(folder: &Path) -> Connection {
    let holder = Connection::open(AssistantCases::path(folder)).unwrap();
    holder.busy_timeout(Duration::from_secs(5)).unwrap();
    holder.execute_batch("BEGIN EXCLUSIVE").unwrap();
    holder
}

fn has(path: &Path, text: &str) -> bool {
    let bytes = std::fs::read(path).unwrap();
    bytes
        .windows(text.len())
        .any(|window| window == text.as_bytes())
}

/// Turns that end together while the sweep runs: the day keeps exactly its limit,
/// every other is counted, what expired is not there and nothing else is lost.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn turns_that_end_together_and_a_sweep_keep_the_count_of_the_day() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let settings = CaseSettings {
        max_per_day: 11,
        ..KEPT
    };
    let cases = open(tmp.path(), settings);
    let long_ago = Timestamp::now() - SignedDuration::from_hours(24 * 31);
    cases.submit(draft(long_ago));

    let sweeping = {
        let (cases, users) = (Arc::clone(&cases), store.reader.clone());
        tokio::spawn(async move {
            for _ in 0..20 {
                cases.sweep(&users).await.unwrap();
            }
        })
    };
    let turns: Vec<_> = (0..4)
        .map(|_| {
            let cases = Arc::clone(&cases);
            tokio::spawn(async move {
                for _ in 0..5 {
                    cases.submit(draft(Timestamp::now()));
                    cases.settle().await;
                }
            })
        })
        .collect();
    for turn in turns {
        turn.await.unwrap();
    }
    sweeping.await.unwrap();
    let page = all(&cases).await;
    assert_eq!(page.cases.len(), 11);
    let day = CaseDay {
        recorded: 11,
        discarded: 9,
    };
    assert_eq!(page.today, day);
}

/// Slow turns and those without an answer leave half of the day to the errors.
#[tokio::test]
async fn half_of_the_day_is_for_errors_and_cut_steps() {
    let tmp = tempfile::tempdir().unwrap();
    let settings = CaseSettings {
        max_per_day: 5,
        ..KEPT
    };
    let cases = open(tmp.path(), settings);
    let submit = async |reasons: &[CaseReason]| {
        cases.submit(CaseDraft {
            reasons: reasons.to_vec(),
            ..draft(Timestamp::now())
        });
        cases.settle().await;
        let page = all(&cases).await;
        (page.today.recorded, page.today.discarded)
    };
    use CaseReason::{Error, NotFound, Slow, StepCut};
    assert_eq!(submit(&[NotFound]).await, (1, 0));
    assert_eq!(submit(&[Slow, NotFound]).await, (2, 0));
    assert_eq!(submit(&[Slow]).await, (2, 1));
    assert_eq!(submit(&[NotFound]).await, (2, 2));
    // With an error too it is one of the others, which may use the whole day.
    assert_eq!(submit(&[Error, Slow, NotFound]).await, (3, 2));
    assert_eq!(submit(&[StepCut]).await, (4, 2));
    assert_eq!(submit(&[Error]).await, (5, 2));
    assert_eq!(submit(&[Error]).await, (5, 3));

    let tmp = tempfile::tempdir().unwrap();
    let cases = open(tmp.path(), settings);
    for _ in 0..5 {
        cases.submit(draft(Timestamp::now()));
    }
    cases.settle().await;
    assert_eq!(all(&cases).await.today.recorded, 5);
}

/// A file that a newer version wrote is left as it is.
#[tokio::test]
async fn a_file_of_a_newer_version_is_refused_and_left_alone() {
    let tmp = tempfile::tempdir().unwrap();
    let cases = open(tmp.path(), KEPT);
    cases.submit(draft(Timestamp::now()));
    cases.settle().await;
    // Opened again as it is.
    let cases = open(tmp.path(), KEPT);
    assert_eq!(all(&cases).await.cases.len(), 1);
    let db = Connection::open(AssistantCases::path(tmp.path())).unwrap();
    db.pragma_update(None, "user_version", 9).unwrap();
    let cases = open(tmp.path(), KEPT);
    let refused = cases.list(CaseAccess::All, None, 1).await;
    assert!(matches!(
        refused,
        Err(StoreError::AssistantCasesUnavailable)
    ));
    let kept: (i64, i64) = db
        .query_row(
            "SELECT (SELECT user_version FROM pragma_user_version), COUNT(*) FROM cases",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .unwrap();
    assert_eq!(kept, (9, 1));
}

/// A file of the first version keeps its cases and counts, and gives up the text
/// in its free pages.
#[tokio::test]
async fn a_file_of_the_first_version_is_brought_up_to_date() {
    let tmp = tempfile::tempdir().unwrap();
    let path = AssistantCases::path(tmp.path());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let old = Connection::open(&path).unwrap();
    let today = Timestamp::now().strftime("%Y-%m-%d").to_string();
    old.execute_batch(&format!(
        "CREATE TABLE cases (id TEXT PRIMARY KEY, at_us INTEGER NOT NULL, owner TEXT, \
             reasons TEXT NOT NULL, version TEXT NOT NULL, model TEXT NOT NULL, \
             duration_ms INTEGER NOT NULL, model_ms INTEGER NOT NULL, \
             admission_wait_ms INTEGER NOT NULL, analyzed_at_us INTEGER, body TEXT); \
         CREATE TABLE days (day TEXT PRIMARY KEY, recorded INTEGER NOT NULL DEFAULT 0, \
             discarded INTEGER NOT NULL DEFAULT 0); \
         CREATE TABLE removed_owners (owner TEXT PRIMARY KEY, at_us INTEGER NOT NULL); \
         INSERT INTO cases VALUES ('old', {now}, NULL, 'error', 'v', 'm', 1, 1, 0, NULL, '{{}}'); \
         INSERT INTO cases VALUES ('gone', {now}, NULL, 'error', 'v', 'm', 1, 1, 0, NULL, \
             '{text}'); \
         INSERT INTO days VALUES ('{today}', 2, 3); \
         DELETE FROM cases WHERE id = 'gone'; \
         PRAGMA user_version = 1;",
        now = Timestamp::now().as_microsecond(),
        text = "OLDTEXT ".repeat(4_000),
    ))
    .unwrap();
    assert!(has(&path, "OLDTEXT"));
    drop(old);

    let cases = open(tmp.path(), KEPT);
    cases.submit(draft(Timestamp::now()));
    cases.settle().await;
    let page = all(&cases).await;
    assert_eq!(page.cases.len(), 2);
    assert_eq!((page.today.recorded, page.today.discarded), (3, 3));
    assert!(!has(&path, "OLDTEXT"));
    drop(cases);
    let db = Connection::open(&path).unwrap();
    let full: i64 = db
        .query_row("PRAGMA auto_vacuum", [], |row| row.get(0))
        .unwrap();
    assert_eq!(full, 1);
}

/// The server falls after the write and before the journal goes: the next start
/// undoes the case, and its text is not in the file either.
#[tokio::test]
async fn a_case_undone_after_a_crash_leaves_no_text() {
    let tmp = tempfile::tempdir().unwrap();
    let path = AssistantCases::path(tmp.path());
    let cases = open(tmp.path(), KEPT);
    let mut first = draft(Timestamp::now());
    first.question.text = "FIRSTCASE ".repeat(3_000);
    cases.submit(first);
    cases.settle().await;
    let id = all(&cases).await.cases[0].id.clone();
    let marked = cases.mark_analyzed(CaseAccess::All, id).await.unwrap();
    assert!(marked.is_some());
    drop(cases);

    // The same write by hand, on the file as the server left it. A second name for
    // its journal keeps it past the commit.
    let journal = |path: &Path| format!("{}-journal", path.display());
    let saved = tmp.path().join("saved-journal");
    let db = Connection::open(&path).unwrap();
    db.busy_timeout(Duration::from_secs(5)).unwrap();
    db.pragma_update(None, "secure_delete", "ON").unwrap();
    db.execute_batch("BEGIN IMMEDIATE").unwrap();
    db.execute(
        "INSERT INTO cases (id, at_us, reasons, version, model, duration_ms, model_ms, \
             admission_wait_ms, body) VALUES ('crashed', ?1, 'error', 'v', 'm', 1, 1, 0, ?2)",
        rusqlite::params![
            Timestamp::now().as_microsecond(),
            "CRASHEDCASE ".repeat(2_000)
        ],
    )
    .unwrap();
    std::fs::hard_link(journal(&path), &saved).unwrap();
    db.execute_batch("COMMIT").unwrap();

    let crashed = tempfile::tempdir().unwrap();
    let after = AssistantCases::path(crashed.path());
    std::fs::create_dir_all(after.parent().unwrap()).unwrap();
    std::fs::copy(&path, &after).unwrap();
    std::fs::copy(&saved, journal(&after)).unwrap();
    assert!(has(&after, "CRASHEDCASE"));

    let cases = open(crashed.path(), KEPT);
    let left = all(&cases).await.cases;
    // Undone, so the journal was a real one.
    assert_eq!(left.len(), 1);
    assert!(left[0].analyzed_at.is_some());
    assert!(!Path::new(&journal(&after)).exists());
    assert!(!has(&after, "CRASHEDCASE"));
}

/// Somebody holds the file when the server starts. The start does not wait, and
/// the cases are there once the file is free.
#[tokio::test]
async fn a_start_does_not_wait_for_a_file_that_is_held() {
    let tmp = tempfile::tempdir().unwrap();
    let cases = open(tmp.path(), KEPT);
    cases.submit(draft(Timestamp::now()));
    cases.settle().await;
    drop(cases);
    let holder = hold(tmp.path());
    let started = Instant::now();
    let cases = open(tmp.path(), KEPT);
    cases.submit(draft(Timestamp::now()));
    assert!(started.elapsed() < Duration::from_secs(1));
    drop(holder);
    cases.settle().await;
    assert_eq!(all(&cases).await.cases.len(), 2);
}

/// A person is deleted while the file does not open. It opens at a later sweep,
/// and the first thing it does is to let go of them.
#[tokio::test]
async fn a_person_deleted_while_the_file_was_broken_leaves_when_it_opens() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let path = AssistantCases::path(tmp.path());
    let id = UserId::new();
    let (person, name) = (
        CaseOwner::user(id),
        CaseOwner::identity(&IdentityKey::User("alice".into())),
    );
    let cases = open(tmp.path(), KEPT);
    // Only through a proxy: the sweep, which compares ids, would not find it.
    cases.submit(of(&name));
    cases.submit(draft(Timestamp::now()));
    cases.settle().await;
    assert_eq!(all(&cases).await.cases.len(), 2);
    drop(cases);
    let whole = std::fs::read(&path).unwrap();
    std::fs::write(&path, [b'x'; 4096]).unwrap();

    let cases = open(tmp.path(), KEPT);
    let unavailable = |result| matches!(result, Err(StoreError::AssistantCasesUnavailable));
    assert!(unavailable(cases.forget_user(id, "alice").await));
    assert!(unavailable(cases.sweep(&store.reader).await));
    std::fs::write(&path, whole).unwrap();
    cases.sweep(&store.reader).await.unwrap();
    assert_eq!(all(&cases).await.cases.len(), 1);
    // A turn of theirs that was still running.
    cases.submit(of(&person));
    cases.settle().await;
    assert_eq!(all(&cases).await.cases.len(), 1);
}

/// With the file held, few turns wait and the others are only counted, at once.
#[tokio::test]
async fn turns_that_find_the_queue_full_are_counted() {
    let tmp = tempfile::tempdir().unwrap();
    let cases = open(tmp.path(), KEPT);
    cases.settle().await;
    let holder = hold(tmp.path());
    let started = Instant::now();
    for _ in 0..100 {
        cases.submit(draft(Timestamp::now()));
    }
    assert!(started.elapsed() < Duration::from_secs(1));
    drop(holder);
    cases.settle().await;
    let page = all(&cases).await;
    // The one that was being written, and those that waited.
    assert!(
        (16..=17).contains(&page.cases.len()),
        "{}",
        page.cases.len()
    );
    assert_eq!(page.today.recorded + page.today.discarded, 100);
    assert_eq!(
        page.today.recorded,
        i64::try_from(page.cases.len()).unwrap()
    );
}

/// Who is deleted, and what expired, is not written from the queue either.
#[tokio::test]
async fn a_person_deleted_while_their_turns_wait_has_no_case() {
    let tmp = tempfile::tempdir().unwrap();
    let cases = open(tmp.path(), KEPT);
    cases.settle().await;
    let id = UserId::new();
    let (person, name) = (
        CaseOwner::user(id),
        CaseOwner::identity(&IdentityKey::User("alice".into())),
    );
    let other = CaseOwner::user(UserId::new());
    let holder = hold(tmp.path());
    for owner in [&person, &name, &other, &person, &name] {
        cases.submit(of(owner));
    }
    let long_ago = Timestamp::now() - SignedDuration::from_hours(24 * 31);
    cases.submit(draft(long_ago));
    let forgetting = {
        let cases = Arc::clone(&cases);
        tokio::spawn(async move { cases.forget_user(id, "alice").await })
    };
    tokio::time::sleep(Duration::from_millis(100)).await;
    cases.submit(of(&person));
    drop(holder);
    forgetting.await.unwrap().unwrap();
    cases.settle().await;
    assert_eq!(all(&cases).await.cases.len(), 1);
    let others = cases.list(CaseAccess::Own(other), None, 10).await.unwrap();
    assert_eq!(others.cases.len(), 1);
}

/// The server lets go of the cases with turns still waiting: they are written.
#[tokio::test]
async fn turns_that_wait_when_the_server_stops_are_written() {
    let tmp = tempfile::tempdir().unwrap();
    let cases = open(tmp.path(), KEPT);
    cases.settle().await;
    let holder = hold(tmp.path());
    for _ in 0..5 {
        cases.submit(draft(Timestamp::now()));
    }
    drop(cases);
    drop(holder);
    let started = Instant::now();
    loop {
        let again = open(tmp.path(), KEPT);
        if all(&again).await.cases.len() == 5 {
            break;
        }
        assert!(started.elapsed() < Duration::from_secs(5));
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

// ---------------------------------------------------------------------------
// Votes
// ---------------------------------------------------------------------------

fn voter(name: &str) -> CaseVoter {
    let actor = ActorContext {
        user: Some(name.into()),
        ..ActorContext::default()
    };
    CaseVoter::of_caller(Some(AuthLevel::User), None, Some(&actor)).unwrap()
}

async fn rate(cases: &AssistantCases, who: &str, turn: &Rateable, rating: Rating) -> Rated {
    let said = (rating == Rating::Bad).then(|| "SAID".to_owned());
    let rated = cases.rate(voter(who), turn.turn_id.clone(), rating, said);
    rated.await.unwrap()
}

/// Who may rate is who asked: the root key and a server without sign-in are somebody,
/// and a proxy that names nobody is not.
#[test]
fn a_voter_is_exactly_one_caller() {
    let named = |name: &str| ActorContext {
        user: Some(name.into()),
        ..ActorContext::default()
    };
    let (alice, root) = (named("alice"), named("root"));
    let of = CaseVoter::of_caller;
    let all = [
        of(Some(AuthLevel::User), Some(UserId::new()), Some(&alice)),
        of(Some(AuthLevel::User), Some(UserId::new()), Some(&alice)),
        of(Some(AuthLevel::User), None, Some(&alice)),
        of(Some(AuthLevel::User), None, Some(&root)),
        of(Some(AuthLevel::Root), None, Some(&root)),
        of(Some(AuthLevel::Anonymous), None, None),
    ];
    for (at, one) in all.iter().enumerate() {
        assert!(one.is_some(), "{at}");
        for (other_at, other) in all.iter().enumerate() {
            assert_eq!(one == other, at == other_at, "{at} and {other_at}");
        }
    }
    let nobody = ActorContext::default();
    assert_eq!(of(Some(AuthLevel::User), None, Some(&nobody)), None);
    // Without sign-in there is one person, whichever way the server says it.
    assert_eq!(
        of(None, None, None),
        of(Some(AuthLevel::Anonymous), None, None)
    );
}

/// The comment comes after the rest was measured, and fits all the same.
#[tokio::test]
async fn the_longest_comment_fits_the_limit_of_a_case() {
    let tmp = tempfile::tempdir().unwrap();
    let cases = open(tmp.path(), KEPT);
    // Each letter takes two bytes in JSON, and no field takes as many.
    let long = "\"".repeat(30_000);
    let message = CaseMessage {
        role: "assistant",
        text: "\"".repeat(1_000),
        images: 1_000,
    };
    let step = CaseStep {
        kind: "model",
        name: long.clone(),
        arguments: Some(long.clone()),
        duration_ms: u64::MAX,
        end: long.clone(),
        error_class: Some("truncated-response"),
        input_tokens: Some(u32::MAX),
        output_tokens: Some(u32::MAX),
        written: Some(long.clone()),
        page: Some(long.clone()),
    };
    let largest = CaseDraft {
        asker: Some(long.clone()),
        scope: Some((long.clone(), long.clone())),
        conversation: vec![message; 100],
        mentions: vec![long.clone(); 100],
        steps: vec![step; 100],
        answer: Some(long),
        ..draft(Timestamp::now())
    };
    let turn = cases.remember(largest, voter("alice")).unwrap();
    let comment = "😀".repeat(COMMENT_MAX_CHARS);
    let rated = cases.rate(
        voter("alice"),
        turn.turn_id,
        Rating::Bad,
        Some(comment.clone()),
    );
    assert!(matches!(
        rated.await,
        Ok(Rated::Kept {
            comment_kept: true,
            ..
        })
    ));
    let db = Connection::open(AssistantCases::path(tmp.path())).unwrap();
    let size = "SELECT length(CAST(body AS BLOB)), json_extract(body, '$.comment') FROM cases";
    let (size, kept): (usize, String) = db
        .query_row(size, [], |row| Ok((row.get(0)?, row.get(1)?)))
        .unwrap();
    assert_eq!(kept, comment);
    // It is a full one, or this would prove nothing.
    assert!(size > CASE_MAX_BYTES - 48 * 1024, "{size}");
    assert!(size <= CASE_MAX_BYTES, "{size}");
}

/// The votes of the last 30 days are counted also where a case stays less than that.
/// Those before are not, and leave the file.
#[tokio::test]
async fn the_votes_count_for_thirty_days() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let settings = CaseSettings {
        retention_days: 1,
        ..KEPT
    };
    let cases = open(tmp.path(), settings);
    let turn = cases
        .remember(draft(Timestamp::now()), voter("alice"))
        .unwrap();
    let good = rate(&cases, "alice", &turn, Rating::Good).await;
    assert!(matches!(good, Rated::Kept { case_id: None, .. }));
    let db = Connection::open(AssistantCases::path(tmp.path())).unwrap();
    for (days, bad) in [(1, 2), (29, 4), (30, 8), (31, 16)] {
        let day = Timestamp::now() - SignedDuration::from_hours(24 * days);
        let day = day.strftime("%Y-%m-%d").to_string();
        db.execute("INSERT INTO days (day, bad) VALUES (?1, ?2)", (day, bad))
            .unwrap();
    }
    cases.sweep(&store.reader).await.unwrap();
    let feedback = all(&cases).await.feedback;
    assert_eq!((feedback.today.good, feedback.today.bad), (1, 0));
    let month = feedback.last_30_days;
    assert_eq!((month.good, month.bad), (1, 6));
    let old: i64 = db
        .query_row("SELECT COUNT(*) FROM days WHERE bad = 16", [], |row| {
            row.get(0)
        })
        .unwrap();
    assert_eq!(old, 0);
}

/// A file of the second version keeps its cases, analyzed ones and counts, and takes
/// votes.
#[tokio::test]
async fn a_file_of_the_second_version_is_brought_up_to_date() {
    let tmp = tempfile::tempdir().unwrap();
    let path = AssistantCases::path(tmp.path());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let old = Connection::open(&path).unwrap();
    let today = Timestamp::now().strftime("%Y-%m-%d").to_string();
    old.execute_batch(&format!(
        "PRAGMA auto_vacuum = FULL; \
         CREATE TABLE cases (id TEXT PRIMARY KEY, at_us INTEGER NOT NULL, owner TEXT, \
             reasons TEXT NOT NULL, version TEXT NOT NULL, model TEXT NOT NULL, \
             duration_ms INTEGER NOT NULL, model_ms INTEGER NOT NULL, \
             admission_wait_ms INTEGER NOT NULL, analyzed_at_us INTEGER, body TEXT); \
         CREATE INDEX cases_by_time ON cases (at_us DESC, id DESC); \
         CREATE INDEX cases_by_owner ON cases (owner); \
         CREATE TABLE days (day TEXT PRIMARY KEY, recorded INTEGER NOT NULL DEFAULT 0, \
             minor INTEGER NOT NULL DEFAULT 0, discarded INTEGER NOT NULL DEFAULT 0); \
         CREATE TABLE removed_owners (owner TEXT PRIMARY KEY, at_us INTEGER NOT NULL); \
         INSERT INTO cases VALUES ('old', {now}, NULL, 'slow', 'v', 'm', 1, 1, 0, NULL, \
             '{{\"answer\":\"kept\"}}'); \
         INSERT INTO cases VALUES ('read', {now}, NULL, 'error', 'v', 'm', 1, 1, 0, {now}, NULL); \
         INSERT INTO days VALUES ('{today}', 2, 1, 3); \
         PRAGMA user_version = 2;",
        now = Timestamp::now().as_microsecond(),
    ))
    .unwrap();
    drop(old);
    for _ in 0..2 {
        let cases = open(tmp.path(), KEPT);
        let page = all(&cases).await;
        assert_eq!(page.cases.len(), 2);
        assert_eq!((page.today.recorded, page.today.discarded), (2, 3));
        let kept = cases.get(CaseAccess::All, "old".into()).await.unwrap();
        assert_eq!(kept.unwrap().case.unwrap()["answer"], "kept");
        let turn = cases
            .remember(draft(Timestamp::now()), voter("alice"))
            .unwrap();
        let good = rate(&cases, "alice", &turn, Rating::Good).await;
        assert!(matches!(good, Rated::Kept { .. }));
    }
    assert_eq!(all(&open(tmp.path(), KEPT)).await.feedback.today.good, 2);
}

/// Whoever leaves the database by any way leaves the memory at the next sweep, also
/// while the file of the cases does not open, and whoever stays keeps their turn.
#[tokio::test]
async fn the_sweep_takes_the_turns_in_memory_of_who_is_gone() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let path = AssistantCases::path(tmp.path());
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, [b'x'; 4096]).unwrap();
    let new = |name: &str| ai_memory_core::NewUser {
        username: name.into(),
        name: None,
        email: None,
    };
    let role = ai_memory_core::UserRole::User;
    let stays = store
        .writer
        .create_human_user(new("walt"), role, Some("phc".into()), false)
        .await
        .unwrap();
    let cases = open(tmp.path(), KEPT);
    let as_user = |id| CaseVoter::of_caller(Some(AuthLevel::User), Some(id), None).unwrap();
    let mut turns = Vec::new();
    for id in [UserId::new(), stays, UserId::new()] {
        let turn = cases.remember(of(&CaseOwner::user(id)), as_user(id));
        turns.push((id, turn.unwrap()));
    }
    let failed = cases.sweep(&store.reader).await;
    assert!(matches!(failed, Err(StoreError::AssistantCasesUnavailable)));
    std::fs::remove_file(&path).unwrap();
    cases.sweep(&store.reader).await.unwrap();
    for (id, turn) in turns {
        let rated = cases
            .rate(as_user(id), turn.turn_id, Rating::Bad, None)
            .await;
        assert_eq!(rated.unwrap() != Rated::Gone, id == stays);
    }
    assert_eq!(all(&cases).await.cases.len(), 1);
}

/// The place of a turn in the counts of the day, `(recorded, discarded)`.
async fn places(cases: &AssistantCases) -> (i64, i64) {
    cases.settle().await;
    let today = all(cases).await.today;
    (today.recorded, today.discarded)
}

/// A turn that the server kept and that its person may rate.
fn kept_turn(cases: &AssistantCases) -> (CaseDraft, Rateable) {
    let turn = draft(Timestamp::now());
    let rateable = cases.remember(turn.clone(), voter("alice")).unwrap();
    (turn, rateable)
}

/// A full day leaves a turn out once, whether the vote or the server comes first.
#[tokio::test]
async fn a_turn_that_a_full_day_leaves_out_is_counted_once() {
    for vote_first in [true, false] {
        let tmp = tempfile::tempdir().unwrap();
        let settings = CaseSettings {
            max_per_day: 1,
            ..KEPT
        };
        let cases = open(tmp.path(), settings);
        cases.submit(draft(Timestamp::now()));
        assert_eq!(places(&cases).await, (1, 0));
        let (turn, rateable) = kept_turn(&cases);
        if vote_first {
            let rated = rate(&cases, "alice", &rateable, Rating::Bad).await;
            assert_eq!(rated, Rated::DayFull);
        }
        cases.submit_rateable(turn, &rateable);
        assert_eq!(places(&cases).await, (1, 1));
        let rated = rate(&cases, "alice", &rateable, Rating::Bad).await;
        assert_eq!(rated, Rated::DayFull);
        assert_eq!(places(&cases).await, (1, 1));
    }
}

// ---------------------------------------------------------------------------
// A server that falls
// ---------------------------------------------------------------------------

/// Every file beside the cases, the cases included, as text.
fn folder_text(folder: &Path) -> String {
    let cases = AssistantCases::path(folder);
    let entries = std::fs::read_dir(cases.parent().unwrap()).unwrap();
    let mut text = String::new();
    for entry in entries {
        let bytes = std::fs::read(entry.unwrap().path()).unwrap();
        text.push_str(&String::from_utf8_lossy(&bytes));
    }
    text
}

/// The file has the size its database says, and nothing is beside it.
fn exact(folder: &Path) -> bool {
    let path = AssistantCases::path(folder);
    let files = std::fs::read_dir(path.parent().unwrap()).unwrap().count();
    let db = Connection::open(&path).unwrap();
    let size = "SELECT page_count * page_size FROM pragma_page_count, pragma_page_size";
    let size: u64 = db.query_row(size, [], |row| row.get(0)).unwrap();
    files == 1 && std::fs::metadata(path).unwrap().len() == size
}

const ERASED: &str = "ERASEDTEXT ";

/// The four ways a text leaves the file.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Way {
    GoodVote,
    Analyzed,
    Period,
    Person,
}

/// A file as a server leaves it that falls right after the commit that erased a case:
/// the database is without it, and the pages it gave back are still past its end. The
/// case of somebody else stays.
async fn fallen(folder: &Path, way: Way) {
    let store = Store::open(folder).unwrap();
    let cases = open(folder, KEPT);
    let id = UserId::new();
    let person = CaseOwner::user(id);
    let mut stays = draft(Timestamp::now());
    stays.question.text = "STAYS".into();
    cases.submit(stays);
    cases.settle().await;
    let mut erased = draft(Timestamp::now());
    erased.owner = (way == Way::Person).then_some(person);
    erased.question.text = ERASED.repeat(4_000);
    erased.reasons = Vec::new();
    let turn = cases.remember(erased, voter("alice")).unwrap();
    let rated = cases.rate(voter("alice"), turn.turn_id.clone(), Rating::Bad, None);
    let Rated::Kept { case_id, .. } = rated.await.unwrap() else {
        panic!("not kept");
    };
    let case_id = case_id.unwrap();
    let path = AssistantCases::path(folder);
    if way == Way::Period {
        let long_ago = Timestamp::now() - SignedDuration::from_hours(24 * 31);
        let db = Connection::open(&path).unwrap();
        db.execute(
            "UPDATE cases SET at_us = ?1 WHERE id = ?2",
            (long_ago.as_microsecond(), &case_id),
        )
        .unwrap();
    }
    let before = std::fs::read(&path).unwrap();
    match way {
        Way::GoodVote => {
            rate(&cases, "alice", &turn, Rating::Good).await;
        }
        Way::Analyzed => {
            let marked = cases.mark_analyzed(CaseAccess::All, case_id).await;
            assert!(marked.unwrap().is_some());
        }
        Way::Period => cases.sweep(&store.reader).await.unwrap(),
        Way::Person => cases.forget_user(id, "alice").await.unwrap(),
    }
    drop(cases);
    let mut after = std::fs::read(&path).unwrap();
    assert!(!folder_text(folder).contains(ERASED), "{way:?}");
    let end = after.len();
    after.extend(&before[end..]);
    std::fs::write(&path, after).unwrap();
    assert!(folder_text(folder).contains(ERASED), "{way:?}");
}

/// What is left of the case that nobody erased.
async fn stays(cases: &AssistantCases) -> bool {
    let page = all(cases).await;
    let mut found = 0;
    for case in page.cases {
        let case = cases.get(CaseAccess::All, case.id).await.unwrap().unwrap();
        let text = case.case.map(|case| case["question"]["text"].clone());
        found += usize::from(text.is_some_and(|text| text == "STAYS"));
    }
    found == 1
}

/// Whichever way a text was erased, the next start takes what the fall left of it.
#[tokio::test]
async fn pages_past_the_end_leave_at_the_next_start() {
    for way in [Way::GoodVote, Way::Analyzed, Way::Period, Way::Person] {
        let tmp = tempfile::tempdir().unwrap();
        fallen(tmp.path(), way).await;
        let cases = open(tmp.path(), KEPT);
        assert!(stays(&cases).await, "{way:?}");
        assert!(!folder_text(tmp.path()).contains(ERASED), "{way:?}");
        assert!(exact(tmp.path()), "{way:?}");
        // And the file is as good as any.
        cases.submit(draft(Timestamp::now()));
        cases.settle().await;
        assert!(stays(&cases).await, "{way:?}");
    }
}

/// A server that keeps cases no more still takes what a fall left.
#[tokio::test]
async fn pages_past_the_end_leave_also_when_cases_are_turned_off() {
    let tmp = tempfile::tempdir().unwrap();
    fallen(tmp.path(), Way::GoodVote).await;
    let off = CaseSettings {
        enabled: false,
        ..KEPT
    };
    let cases = open(tmp.path(), off);
    assert!(stays(&cases).await);
    assert!(!folder_text(tmp.path()).contains(ERASED));
}

/// A journal whose first bytes never reached the disk undoes nothing, and SQLite
/// leaves it where it is until something is written. The start does not.
#[tokio::test]
async fn a_journal_that_undoes_nothing_leaves_at_the_next_start() {
    let tmp = tempfile::tempdir().unwrap();
    let path = AssistantCases::path(tmp.path());
    let cases = open(tmp.path(), KEPT);
    let mut first = draft(Timestamp::now());
    first.question.text = "STAYS".into();
    cases.submit(first);
    cases.settle().await;
    drop(cases);
    let journal = format!("{}-journal", path.display());
    let mut left = vec![0; 512];
    left.extend(ERASED.repeat(1_000).bytes());
    std::fs::write(&journal, left).unwrap();
    // As it is for SQLite alone.
    let db = Connection::open(&path).unwrap();
    db.execute_batch("BEGIN IMMEDIATE; SELECT COUNT(*) FROM cases; COMMIT")
        .unwrap();
    drop(db);
    assert!(folder_text(tmp.path()).contains(ERASED));

    let cases = open(tmp.path(), KEPT);
    assert!(stays(&cases).await);
    assert!(!folder_text(tmp.path()).contains(ERASED));
    assert!(exact(tmp.path()));
}

/// Says to the process a test starts where to work. That process is this same test.
const CHILD: &str = "AI_MEMORY_TEST_CASES_CHILD";

/// This test again, in a process of its own that works on `folder`. Its temporary
/// files, if it makes any, are in `folder/tmp`.
fn child(folder: &Path, shell: Option<&str>) -> std::process::Command {
    let test = std::thread::current().name().unwrap().to_owned();
    let exe = std::env::current_exe().unwrap();
    let mut command = match shell {
        Some(first) => {
            let mut sh = std::process::Command::new("sh");
            sh.arg("-c")
                .arg(format!("{first}; exec \"$0\" \"$@\""))
                .arg(exe);
            sh
        }
        None => std::process::Command::new(exe),
    };
    let temporary = folder.join("tmp");
    std::fs::create_dir_all(&temporary).unwrap();
    command
        .args([test.as_str(), "--exact", "--nocapture"])
        .env(CHILD, folder)
        .env("TMPDIR", &temporary)
        .env("SQLITE_TMPDIR", &temporary)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    command
}

/// The number of the case that nobody erases.
const STAYS: usize = 999_999;

/// The text of turn `at`, long enough for pages of its own.
fn numbered(at: usize) -> String {
    format!("ROUND{at:06}X ").repeat(1_500)
}

/// A server that is killed at any moment while people change their minds, cases are
/// analyzed and people are deleted. After the next start no text is there but that of
/// the cases it lists.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_server_killed_at_any_moment_leaves_no_erased_text() {
    if let Some(folder) = std::env::var_os(CHILD) {
        let cases = open(Path::new(&folder), KEPT);
        let mut stays = draft(Timestamp::now());
        stays.question.text = numbered(STAYS);
        cases.submit(stays);
        cases.settle().await;
        for at in 0..STAYS {
            let id = UserId::new();
            let mut turn = of(&CaseOwner::user(id));
            turn.question.text = numbered(at);
            let turn = cases.remember(turn, voter("alice")).unwrap();
            let rated = rate(&cases, "alice", &turn, Rating::Bad).await;
            let Rated::Kept { case_id, .. } = rated else {
                panic!("not kept");
            };
            std::fs::write(Path::new(&folder).join("started"), "").unwrap();
            if at % 2 == 0 {
                let marked = cases.mark_analyzed(CaseAccess::All, case_id.unwrap());
                marked.await.unwrap();
            }
            cases.forget_user(id, "nobody").await.unwrap();
        }
        return;
    }
    for round in 0..40_u64 {
        let tmp = tempfile::tempdir().unwrap();
        let mut server = child(tmp.path(), None).spawn().unwrap();
        let started = Instant::now();
        while !tmp.path().join("started").exists() {
            assert!(started.elapsed() < Duration::from_secs(20));
            std::thread::sleep(Duration::from_millis(1));
        }
        // Another moment each time, also within one write.
        std::thread::sleep(Duration::from_micros(round * 685));
        server.kill().unwrap();
        server.wait().unwrap();

        let cases = open(tmp.path(), KEPT);
        let mut listed = Vec::new();
        for case in all(&cases).await.cases {
            let case = cases.get(CaseAccess::All, case.id).await.unwrap().unwrap();
            if let Some(text) = case.case {
                let text = text["question"]["text"].as_str().unwrap().to_owned();
                listed.push(text[..12].to_owned());
            }
        }
        // The search sees what is there, or it would prove nothing.
        let stays = numbered(STAYS)[..12].to_owned();
        assert!(listed.contains(&stays), "round {round}");
        let left = folder_text(tmp.path());
        assert!(left.contains(&stays), "round {round}");
        for (at, _) in left.match_indices("ROUND") {
            let whose: String = left[at..].chars().take(12).collect();
            // One that goes on in another page is not whole; its page has others.
            if whose.ends_with('X') {
                assert!(listed.contains(&whose), "round {round}: {whose} was erased");
            }
        }
        assert!(exact(tmp.path()), "round {round}");
        let temporary = std::fs::read_dir(tmp.path().join("tmp")).unwrap();
        assert_eq!(temporary.count(), 0, "round {round}");
    }
}

/// The disk has no room for the journal of the new file. The cases are unavailable,
/// nothing is lost, and the next start does it.
#[cfg(unix)]
#[tokio::test]
async fn a_full_disk_at_the_start_loses_no_case() {
    if let Some(folder) = std::env::var_os(CHILD) {
        let cases = open(Path::new(&folder), KEPT);
        let refused = cases.list(CaseAccess::All, None, 1).await;
        assert!(matches!(
            refused,
            Err(StoreError::AssistantCasesUnavailable)
        ));
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    fallen(tmp.path(), Way::GoodVote).await;
    let before = std::fs::read(AssistantCases::path(tmp.path())).unwrap();
    // No file of that process may pass 4 KiB, so a write past it fails.
    let full = child(tmp.path(), Some("trap '' XFSZ; ulimit -f 8")).status();
    assert!(full.unwrap().success());
    let path = AssistantCases::path(tmp.path());
    assert_eq!(std::fs::read(&path).unwrap().len(), before.len());
    assert!(has(&path, "STAYS"));

    let cases = open(tmp.path(), KEPT);
    assert!(stays(&cases).await);
    assert!(!folder_text(tmp.path()).contains(ERASED));
}

/// These wait as long as the thread does for a file that is held.
mod slow {
    use super::*;

    /// Somebody reads the file while the server starts, so that nothing can be written
    /// to it. It is unavailable until a later sweep, which writes it again, and no case
    /// is lost.
    #[tokio::test]
    async fn a_start_that_cannot_write_the_file_again_tries_later() {
        let tmp = tempfile::tempdir().unwrap();
        fallen(tmp.path(), Way::Analyzed).await;
        let store = Store::open(tmp.path()).unwrap();
        let reader = Connection::open(AssistantCases::path(tmp.path())).unwrap();
        reader.execute_batch("BEGIN").unwrap();
        let count: i64 = reader
            .query_row("SELECT COUNT(*) FROM cases", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 2);
        let cases = open(tmp.path(), KEPT);
        cases.settle().await;
        let refused = cases.list(CaseAccess::All, None, 1).await;
        assert!(matches!(
            refused,
            Err(StoreError::AssistantCasesUnavailable)
        ));
        reader.execute_batch("COMMIT").unwrap();
        cases.sweep(&store.reader).await.unwrap();
        assert_eq!(all(&cases).await.cases.len(), 2);
        assert!(stays(&cases).await);
        assert!(!folder_text(tmp.path()).contains(ERASED));
    }

    /// The file is held for longer than the thread waits, so the server leaves the
    /// turn out. A bad vote after it makes the case, and one before it made it.
    #[tokio::test]
    async fn a_turn_that_could_not_be_written_has_one_place() {
        for vote_first in [true, false] {
            let tmp = tempfile::tempdir().unwrap();
            let cases = open(tmp.path(), KEPT);
            let (turn, rateable) = kept_turn(&cases);
            if vote_first {
                rate(&cases, "alice", &rateable, Rating::Bad).await;
            }
            cases.settle().await;
            let holder = hold(tmp.path());
            cases.submit_rateable(turn, &rateable);
            cases.settle().await;
            drop(holder);
            let left_out = if vote_first { (1, 0) } else { (0, 1) };
            assert_eq!(places(&cases).await, left_out);
            rate(&cases, "alice", &rateable, Rating::Bad).await;
            assert_eq!(places(&cases).await, (1, 0));
            assert_eq!(all(&cases).await.cases.len(), 1);
        }
    }
}
