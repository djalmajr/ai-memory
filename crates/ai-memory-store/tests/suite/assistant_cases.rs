//! The file of the assistant's cases under several threads. What a case has and
//! who reads it is tested through the routes, in the web crate.

use std::sync::Arc;

use ai_memory_core::Sanitizer;
use ai_memory_store::Store;
use ai_memory_store::assistant_cases::{
    AssistantCases, CaseAccess, CaseDay, CaseDraft, CaseMessage, CaseOutcome, CaseReason,
    CaseSettings,
};
use jiff::{SignedDuration, Timestamp};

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
    }
}

/// Turns that end together while the sweep runs: the day keeps exactly its limit,
/// every other is counted, what expired leaves and nothing else does.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn turns_that_end_together_and_a_sweep_keep_the_count_of_the_day() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let settings = CaseSettings {
        enabled: true,
        max_per_day: 11,
        ..CaseSettings::default()
    };
    let cases = AssistantCases::open(tmp.path(), settings, Sanitizer::builtin());
    let cases = Arc::new(cases.unwrap().unwrap());
    let long_ago = Timestamp::now() - SignedDuration::from_hours(24 * 31);
    cases.record(draft(long_ago)).unwrap();

    let sweeping = {
        let (cases, users) = (Arc::clone(&cases), store.reader.clone());
        tokio::spawn(async move {
            for _ in 0..20 {
                cases.sweep(&users).await.unwrap();
            }
        })
    };
    let turns: Vec<_> = (0..20)
        .map(|_| {
            let cases = Arc::clone(&cases);
            tokio::task::spawn_blocking(move || cases.record(draft(Timestamp::now())).unwrap())
        })
        .collect();
    let mut kept = 0;
    for turn in turns {
        kept += usize::from(turn.await.unwrap() == CaseOutcome::Recorded);
    }
    sweeping.await.unwrap();
    cases.sweep(&store.reader).await.unwrap();
    assert_eq!(kept, 10);
    let page = cases.list(CaseAccess::All, None, 50).await.unwrap();
    assert_eq!(page.cases.len(), 10);
    let day = CaseDay {
        recorded: 11,
        discarded: 10,
    };
    assert_eq!(page.today, day);
}

/// A file that a newer version wrote is left as it is.
#[test]
fn a_file_of_a_newer_version_is_refused_and_left_alone() {
    let tmp = tempfile::tempdir().unwrap();
    let settings = CaseSettings {
        enabled: true,
        ..CaseSettings::default()
    };
    let open = || AssistantCases::open(tmp.path(), settings, Sanitizer::builtin());
    drop(open().unwrap());
    // Opened again as it is.
    drop(open().unwrap());
    let db = rusqlite::Connection::open(AssistantCases::path(tmp.path())).unwrap();
    db.pragma_update(None, "user_version", 2).unwrap();
    let error = open().unwrap_err().to_string();
    assert!(error.contains("version 2"), "{error}");
    let version: i64 = db
        .query_row("PRAGMA user_version", [], |row| row.get(0))
        .unwrap();
    assert_eq!(version, 2);
}
