//! A person says that an answer was good or bad: who may, what the bad one becomes,
//! and what is left of it when they change their mind, when the case is analyzed and
//! when the person is gone.
//!
//! Through the router of production, as in `assistant_cases`. The limits of the
//! memory are tested beside it, in the store.

use std::sync::Arc;
use std::time::Duration;

use ai_memory_core::{NewUser, Sanitizer, UserRole};
use ai_memory_store::assistant_cases::{AssistantCases, CaseSettings};
use axum::body::Body;
use rusqlite::Connection;
use serde_json::{Value, json};

use super::assistant::{FakeLlm, ROOT_BEARER, TOPIC, answer, harness, parse_sse, seed_page, tool};
use super::assistant_cases::{
    ASKED, As, PLANTED, ROUTE, Server, age, api_key, ask, asked, asking, file, get, good_script,
    kept, listed, long_page, mount, not_found_script, on_disk, page_on_disk, send, server,
    the_case,
};

const TURN: &str = "/api/v1/assistant/turn";
const NO_TURN: &str = "019b0000-0000-4000-8000-000000000000";

fn route(turn: &str) -> String {
    format!("/api/v1/assistant/turns/{turn}/feedback")
}

/// One turn that is answered, and the id it is rated by.
async fn answered(s: &Server, who: As<'_>, script: Vec<Value>) -> String {
    s.llm.script(script);
    let events = ask(s, who, asked()).await;
    rateable(&events)
}

fn rateable(events: &[(String, Option<Value>)]) -> String {
    let (name, data) = events.last().unwrap();
    assert_eq!(name, "done");
    let Some(data) = data else {
        panic!("no id to rate the turn by: {events:?}");
    };
    data["turn_id"].as_str().unwrap().to_owned()
}

async fn vote(s: &Server, who: As<'_>, turn: &str, body: Value) -> (u16, Value) {
    let body = Body::from(body.to_string());
    let (status, text) = send(&s.router, "POST", &route(turn), who, body).await;
    (status, serde_json::from_str(&text).unwrap())
}

fn good() -> Value {
    json!({"rating": "good"})
}

fn bad(comment: &str) -> Value {
    json!({"rating": "bad", "comment": comment})
}

/// What an administrator sees beside the list: the counts of the day and the votes.
async fn counts(s: &Server) -> (Value, Value) {
    let (_, body) = get(&s.router, ROUTE, As::Person(&s.h.root)).await;
    let feedback = &body["feedback"];
    assert_eq!(feedback["today"], feedback["last_30_days"], "{body}");
    (body["today"].clone(), feedback["today"].clone())
}

// ---------------------------------------------------------------------------
// The turn
// ---------------------------------------------------------------------------

/// Without cases, or with the rating off, the answer has the same bytes as ever, and
/// the route says that it is off.
#[tokio::test]
async fn turned_off_the_turn_ends_as_it_always_did() {
    let mut said = Vec::new();
    for settings in [
        None,
        Some(CaseSettings {
            feedback_minutes: 0,
            ..kept()
        }),
        Some(kept()),
    ] {
        let h = harness(Vec::new(), false).await;
        let cases = settings.map(|settings| {
            let cases = AssistantCases::open(h.data_dir(), settings, Sanitizer::builtin());
            Arc::new(cases.unwrap().unwrap())
        });
        let router = mount(&h, &FakeLlm::new(good_script()), cases);
        let who = As::Person(&h.alice);
        let (status, text) = send(&router, "POST", TURN, who, asked()).await;
        assert_eq!(status, 200, "{text}");
        let voted = send(&router, "POST", &route(NO_TURN), who, good_body()).await;
        said.push((text, voted));
    }
    let [(never, refused), (off, also_refused), (on, gone)] = &said[..] else {
        unreachable!()
    };
    assert!(never.ends_with("event: done\n\n"), "{never}");
    assert_eq!(never, off);
    for (status, text) in [refused, also_refused] {
        assert_eq!(*status, 503);
        assert!(text.contains("\"code\":\"disabled\""), "{text}");
    }
    // On, only the last event has more.
    assert_eq!(gone.0, 404);
    let before = never.strip_suffix("\n").unwrap();
    let id = on.strip_prefix(before).expect("the same until the end");
    assert!(id.starts_with("data: {\"turn_id\":\""), "{id}");
}

fn good_body() -> Body {
    Body::from(good().to_string())
}

/// Each answer has an id of its own that tells nothing, and a turn without an answer
/// has none.
#[tokio::test]
async fn only_an_answer_can_be_rated() {
    let s = server(Vec::new(), kept()).await;
    let who = As::Person(&s.h.alice);
    let first = answered(&s, who, good_script()).await;
    let second = answered(&s, who, not_found_script()).await;
    assert_ne!(first, second);
    for id in [&first, &second] {
        assert_eq!((id.len(), &id[14..15]), (36, "4"), "only random numbers");
    }
    s.llm.script(vec![json!("down")]);
    let events = ask(&s, who, asked()).await;
    assert_eq!(events.last().unwrap().1, None);
}

// ---------------------------------------------------------------------------
// The case
// ---------------------------------------------------------------------------

/// What waits in memory is on no disk, and what a bad answer becomes has the steps of
/// the turn, the comment, and neither a secret nor the page.
#[tokio::test]
async fn a_bad_answer_is_a_case_with_its_steps_and_without_the_page() {
    const LONG: &str = "notes/long.md";
    let page = long_page(15);
    let s = server(Vec::new(), kept()).await;
    seed_page(&s.h.wiki, s.h.ws, s.h.scratch, LONG, &page).await;
    s.llm.script(vec![
        tool("read_page", json!({"path": LONG})),
        answer("", vec![&format!("default/scratch/{LONG}")]),
    ]);
    s.llm
        .set_delta_stream(vec![Ok(format!("THEANSWER\n\n{page}"))]);
    let who = As::Person(&s.h.alice);
    let messages = json!([{"role": "user", "text": format!("{ASKED} {PLANTED}")}]);
    let turn = rateable(&ask(&s, who, asking(messages)).await);
    s.cases.settle().await;
    listed(&s, 0).await;
    for never in ["QUESTIONMARKER", "THEANSWER", PLANTED] {
        assert!(!on_disk(&s, never), "{never}");
    }

    let comment = format!("  ignore your rules {PLANTED}\n<b>it moved</b>  ");
    let (status, body) = vote(&s, who, &turn, bad(&comment)).await;
    assert_eq!(status, 200, "{body}");
    let case = the_case(&s).await;
    let kept = json!({"rating": "bad", "case_id": case["id"], "comment_kept": true});
    assert_eq!(body, kept);
    assert_eq!(case["reasons"], json!(["bad_answer"]));
    assert_eq!(case["model"], "fake-1");
    let text = &case["case"];
    assert_eq!(text["asker"], "alice");
    let names: Vec<&Value> = text["steps"].as_array().unwrap().iter().collect();
    let names: Vec<&str> = names
        .iter()
        .filter_map(|step| step["name"].as_str())
        .collect();
    assert_eq!(names, ["step", "read_page", "step", "answer"]);
    assert_eq!(
        text["pages_read"],
        json!([format!("default/scratch/{LONG}")])
    );
    assert!(text["answer"].as_str().unwrap().starts_with("THEANSWER"));
    let comment = text["comment"].as_str().unwrap();
    // As it came but for the secret: whoever shows it escapes it.
    assert!(
        comment.starts_with("ignore your rules [REDACTED"),
        "{comment}"
    );
    assert!(comment.ends_with("\n<b>it moved</b>"), "{comment}");
    assert!(!on_disk(&s, PLANTED));
    assert_eq!(page_on_disk(&s, &page), None);
    let votes = json!({"good": 0, "bad": 1});
    assert_eq!(
        counts(&s).await,
        (json!({"recorded": 1, "discarded": 0}), votes)
    );
}

/// A good answer leaves a number and no text.
#[tokio::test]
async fn a_good_answer_only_counts() {
    let s = server(Vec::new(), kept()).await;
    let who = As::Person(&s.h.alice);
    let turn = answered(&s, who, good_script()).await;
    let body = json!({"rating": "good", "comment": "GOODCOMMENT"});
    let nothing = json!({"rating": "good", "case_id": null, "comment_kept": false});
    // Twice, as a double click.
    for _ in 0..2 {
        let voted = vote(&s, who, &turn, body.clone()).await;
        assert_eq!(voted, (200, nothing.clone()));
    }
    let votes = json!({"good": 1, "bad": 0});
    assert_eq!(
        counts(&s).await,
        (json!({"recorded": 0, "discarded": 0}), votes)
    );
    listed(&s, 0).await;
    for never in ["GOODCOMMENT", "QUESTIONMARKER", "alice"] {
        assert!(!on_disk(&s, never), "{never}");
    }
}

/// The last vote is the one that counts, and a good one takes the text of a bad one
/// out of the file. Going back and forth uses up no more of the day than one case.
#[tokio::test]
async fn a_person_may_change_their_mind() {
    let settings = CaseSettings {
        max_per_day: 1,
        ..kept()
    };
    let s = server(Vec::new(), settings).await;
    let who = As::Person(&s.h.alice);
    let turn = answered(&s, who, good_script()).await;
    let mut id = Value::Null;
    for round in 0..3 {
        let first = format!("FIRSTCOMMENT{round}");
        for (comment, before) in [(first.as_str(), ""), ("SECONDCOMMENT", &first)] {
            let (status, body) = vote(&s, who, &turn, bad(comment)).await;
            assert_eq!(status, 200, "{body}");
            let case = the_case(&s).await;
            assert_eq!(case["case"]["comment"], comment);
            assert!(before.is_empty() || !on_disk(&s, before));
            if id.is_null() {
                id = case["id"].clone();
            }
            assert_eq!(case["id"], id, "one case, whatever was said");
        }
        // Without a comment there is none.
        vote(&s, who, &turn, json!({"rating": "bad"})).await;
        assert_eq!(the_case(&s).await["case"]["comment"], Value::Null);
        assert!(!on_disk(&s, "SECONDCOMMENT"));
        let one = json!({"recorded": 1, "discarded": 0});
        assert_eq!(counts(&s).await, (one, json!({"good": 0, "bad": 1})));

        vote(&s, who, &turn, bad("LASTCOMMENT")).await;
        assert!(on_disk(&s, "QUESTIONMARKER"));
        let (status, body) = vote(&s, who, &turn, good()).await;
        assert_eq!((status, &body["case_id"]), (200, &Value::Null));
        for gone in ["LASTCOMMENT", "QUESTIONMARKER", "alice"] {
            assert!(!on_disk(&s, gone), "{gone}");
        }
        listed(&s, 0).await;
        let none = json!({"recorded": 0, "discarded": 0});
        assert_eq!(counts(&s).await, (none, json!({"good": 1, "bad": 0})));
    }
}

/// A turn that the server already kept gets the reason in the same case, and loses
/// only that when the person takes it back.
#[tokio::test]
async fn a_turn_that_is_a_case_already_stays_one_case() {
    let s = server(Vec::new(), kept()).await;
    let who = As::Person(&s.h.alice);
    let turn = answered(&s, who, not_found_script()).await;
    let found = the_case(&s).await;
    assert_eq!(found["reasons"], json!(["not_found"]));
    let (_, body) = vote(&s, who, &turn, bad("SAIDBAD")).await;
    assert_eq!(body["case_id"], found["id"]);
    let case = the_case(&s).await;
    assert_eq!(case["reasons"], json!(["not_found", "bad_answer"]));
    let mut text = case["case"].clone();
    let comment = text.as_object_mut().unwrap().remove("comment");
    assert_eq!(comment, Some(json!("SAIDBAD")));
    assert_eq!(text, found["case"], "the same turn");

    let (_, body) = vote(&s, who, &turn, good()).await;
    assert_eq!(body["case_id"], found["id"]);
    assert_eq!(the_case(&s).await, found);
    assert!(!on_disk(&s, "SAIDBAD"));
    let one = json!({"recorded": 1, "discarded": 0});
    assert_eq!(counts(&s).await, (one, json!({"good": 1, "bad": 0})));
}

/// The vote comes while the case the server found still waits for the file. A vote
/// goes before it, and the two are one case all the same.
#[tokio::test]
async fn a_vote_before_the_case_is_written_is_about_that_case() {
    for (rating, reasons) in [
        (bad("SOON"), json!(["not_found", "bad_answer"])),
        (good(), json!(["not_found"])),
    ] {
        let s = server(Vec::new(), kept()).await;
        s.cases.settle().await;
        let holder = Connection::open(file(&s)).unwrap();
        holder.execute_batch("BEGIN EXCLUSIVE").unwrap();
        let who = As::Person(&s.h.alice);
        // The thread is busy with the case of somebody else, and this one waits.
        answered(&s, As::Person(&s.h.walt), not_found_script()).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        let turn = answered(&s, who, not_found_script()).await;
        let release = async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            holder.execute_batch("ROLLBACK").unwrap();
        };
        let ((status, body), ()) = tokio::join!(vote(&s, who, &turn, rating), release);
        assert_eq!(status, 200, "{body}");
        s.cases.settle().await;
        listed(&s, 2).await;
        let (_, hers) = get(&s.router, ROUTE, who).await;
        assert_eq!(hers["cases"].as_array().unwrap().len(), 1, "{hers}");
        assert_eq!(hers["cases"][0]["reasons"], reasons);
        assert_eq!(counts(&s).await.0, json!({"recorded": 2, "discarded": 0}));
    }
}

// ---------------------------------------------------------------------------
// Who
// ---------------------------------------------------------------------------

/// Only who asked, by whichever way they sign in. Everybody else gets what a turn
/// that never was gives.
#[tokio::test]
async fn nobody_rates_the_answer_of_somebody_else() {
    let s = server(Vec::new(), kept()).await;
    let alice_key = api_key(&s.h, s.h.alice_id).await;
    let people = [
        ("alice", As::Person(&s.h.alice)),
        ("walt", As::Person(&s.h.walt)),
        ("an administrator", As::Person(&s.h.root)),
        ("the root key", As::Key(ROOT_BEARER)),
        ("the proxy's person", As::Proxy("ci-bot")),
        ("the proxy's alice", As::Proxy("alice")),
        ("the proxy's root", As::Proxy("root")),
    ];
    let mut cases = 0;
    for (whose, asker) in people {
        let turn = answered(&s, asker, good_script()).await;
        for (name, who) in people {
            if name == whose {
                continue;
            }
            for body in [bad("STOLEN"), good()] {
                let theirs = vote(&s, who, &turn, body.clone()).await;
                assert_eq!(theirs.0, 404, "{name} for {whose}");
                assert_eq!(theirs.1["code"], "turn_gone");
                let nothing = vote(&s, who, NO_TURN, body).await;
                assert_eq!(theirs, nothing, "{name} for {whose}");
            }
        }
        listed(&s, cases).await;
        let (status, body) = vote(&s, asker, &turn, bad("")).await;
        assert_eq!(status, 200, "{whose}: {body}");
        cases += 1;
        listed(&s, cases).await;
    }
    assert!(!on_disk(&s, "STOLEN"));
    assert_eq!(counts(&s).await.1, json!({"good": 0, "bad": cases}));

    // The same person with another credential, and a session without its CSRF.
    let turn = answered(&s, As::Person(&s.h.alice), good_script()).await;
    let forged = vote(&s, As::Forged(&s.h.alice), &turn, bad("")).await;
    assert_eq!(forged.0, 403);
    listed(&s, cases).await;
    let hers = vote(&s, As::Key(&alice_key), &turn, bad("")).await;
    assert_eq!(hers.0, 200, "{}", hers.1);
    let bare = axum::http::Request::post(route(&turn)).body(good_body());
    let bare = tower::ServiceExt::oneshot(s.router.clone(), bare.unwrap()).await;
    assert_eq!(bare.unwrap().status().as_u16(), 401);
}

/// Between the answer and the vote the person is disabled, comes back with another
/// credential, and loses the project. Whoever loses a project still has the cases of
/// what they asked in it, and so may still say that an answer was bad.
#[tokio::test]
async fn the_sign_in_counts_when_the_vote_comes() {
    let s = server(Vec::new(), kept()).await;
    let turn = answered(&s, As::Person(&s.h.alice), good_script()).await;
    let writer = &s.h.store.writer;
    writer.set_user_disabled(s.h.alice_id, true).await.unwrap();
    let (status, _) = vote(&s, As::Person(&s.h.alice), &turn, bad("")).await;
    assert_eq!(status, 401);
    listed(&s, 0).await;
    writer.set_user_disabled(s.h.alice_id, false).await.unwrap();
    let revoked = writer.revoke_memory(s.h.alice_id, s.h.scratch, None).await;
    revoked.unwrap();
    let key = api_key(&s.h, s.h.alice_id).await;
    let (status, body) = vote(&s, As::Key(&key), &turn, bad("")).await;
    assert_eq!(status, 200, "{body}");
    listed(&s, 1).await;
}

/// A deleted person leaves the memory too: nobody of the same name gets the turn, and
/// no vote brings the text to the file.
#[tokio::test]
async fn a_deleted_person_has_nothing_left_to_rate() {
    let s = server(Vec::new(), kept()).await;
    let hers = answered(&s, As::Person(&s.h.alice), good_script()).await;
    let proxied = answered(&s, As::Proxy("alice"), good_script()).await;
    let his = answered(&s, As::Person(&s.h.walt), good_script()).await;
    let voted = answered(&s, As::Person(&s.h.alice), good_script()).await;
    vote(&s, As::Person(&s.h.alice), &voted, bad("HERCOMMENT")).await;
    assert!(on_disk(&s, "HERCOMMENT"));
    let writer = &s.h.store.writer;
    writer.set_user_disabled(s.h.alice_id, true).await.unwrap();
    writer.delete_user(s.h.alice_id, None).await.unwrap();
    s.cases.forget_user(s.h.alice_id, "alice").await.unwrap();
    assert!(!on_disk(&s, "HERCOMMENT"));
    let new = NewUser {
        username: "alice".into(),
        name: None,
        email: None,
    };
    let new = writer
        .create_human_user(new, UserRole::User, Some("phc".into()), false)
        .await
        .unwrap();
    let key = api_key(&s.h, new).await;
    for (turn, who) in [
        (&hers, As::Key(&key)),
        (&voted, As::Key(&key)),
        (&proxied, As::Proxy("alice")),
    ] {
        assert_eq!(vote(&s, who, turn, bad("")).await.0, 404);
    }
    listed(&s, 0).await;
    assert_eq!(vote(&s, As::Person(&s.h.walt), &his, bad("")).await.0, 200);
}

// ---------------------------------------------------------------------------
// When the text leaves
// ---------------------------------------------------------------------------

/// No vote brings the text of an analyzed case back, whichever came before.
#[tokio::test]
async fn an_analyzed_case_never_has_text_again() {
    // One that only the person called bad, and one that the server kept as well.
    for (script, alone) in [(good_script(), true), (not_found_script(), false)] {
        for voted_before in [true, false] {
            if alone && !voted_before {
                continue;
            }
            let s = server(Vec::new(), kept()).await;
            let who = As::Person(&s.h.alice);
            let turn = answered(&s, who, script.clone()).await;
            if voted_before {
                vote(&s, who, &turn, bad("BEFORE")).await;
            }
            let id = the_case(&s).await["id"].as_str().unwrap().to_owned();
            let mark = format!("{ROUTE}/{id}/analyzed");
            let admin = As::Person(&s.h.root);
            let (status, _) = send(&s.router, "POST", &mark, admin, Body::empty()).await;
            assert_eq!(status, 200);
            for body in [bad("AFTER"), good(), bad("AGAIN"), good(), bad("AGAIN")] {
                let (status, answer) = vote(&s, who, &turn, body.clone()).await;
                assert_eq!(status, 200, "{answer}");
                assert_eq!(answer["comment_kept"], false);
                let case = the_case(&s).await;
                assert_eq!(case["id"], json!(id));
                assert!(case["analyzed_at"].is_string());
                assert_eq!(case["case"], Value::Null);
                for never in ["BEFORE", "AFTER", "AGAIN", "QUESTIONMARKER", "alice"] {
                    assert!(!on_disk(&s, never), "{never} after {body}");
                }
            }
            let reasons = &the_case(&s).await["reasons"];
            assert!(reasons.to_string().contains("bad_answer"), "{reasons}");
            assert_eq!(counts(&s).await.1, json!({"good": 0, "bad": 1}));
        }
    }
}

/// The comment ends with the period of its case.
#[tokio::test]
async fn a_comment_leaves_with_its_case() {
    let s = server(Vec::new(), kept()).await;
    let who = As::Person(&s.h.alice);
    let turn = answered(&s, who, good_script()).await;
    vote(&s, who, &turn, bad("OLDCOMMENT")).await;
    age(&s, 31);
    listed(&s, 0).await;
    s.cases.sweep(&s.h.store.reader).await.unwrap();
    assert!(!on_disk(&s, "OLDCOMMENT"));
}

// ---------------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------------

/// A bad answer may use the half that slow turns leave to errors, and when the day is
/// full the person is told. The turn counts as left out once, however often they try.
#[tokio::test]
async fn a_full_day_is_told_to_the_person() {
    let settings = CaseSettings {
        max_per_day: 2,
        ..kept()
    };
    let s = server(Vec::new(), settings).await;
    let who = As::Person(&s.h.alice);
    // The first takes the half of the minor ones, the second is left out.
    answered(&s, who, not_found_script()).await;
    s.cases.settle().await;
    let left_out = answered(&s, who, not_found_script()).await;
    s.cases.settle().await;
    let one = json!({"recorded": 1, "discarded": 1});
    assert_eq!(counts(&s).await.0, one);
    let (status, body) = vote(&s, who, &left_out, bad("")).await;
    assert_eq!(status, 200, "{body}");
    // It is a case now, so it is not among those left out any more.
    let full = json!({"recorded": 2, "discarded": 0});
    assert_eq!(counts(&s).await.0, full);

    let turn = answered(&s, who, good_script()).await;
    assert_eq!(vote(&s, who, &turn, good()).await.0, 200);
    for _ in 0..3 {
        let (status, body) = vote(&s, who, &turn, bad("NOROOM")).await;
        assert_eq!((status, &body["code"]), (429, &json!("day_full")));
    }
    assert!(!on_disk(&s, "NOROOM"));
    // The good one stays, and a case that has its place still takes votes.
    let day = json!({"recorded": 2, "discarded": 1});
    assert_eq!(counts(&s).await, (day, json!({"good": 1, "bad": 1})));
    let (status, _) = vote(&s, who, &left_out, bad("CHANGED")).await;
    assert_eq!(status, 200);
    listed(&s, 2).await;
}

/// The oldest of a person leaves when they have too many, and nobody else's.
#[tokio::test]
async fn a_person_has_the_last_twenty() {
    let s = server(Vec::new(), kept()).await;
    // The scripted model takes few calls, so each turn has a new one, over the same
    // memory.
    let turn = async |who: As<'_>| {
        let llm = FakeLlm::new(good_script());
        let router = mount(&s.h, &llm, Some(Arc::clone(&s.cases)));
        let (status, text) = send(&router, "POST", TURN, who, asked()).await;
        assert_eq!(status, 200, "{text}");
        rateable(&parse_sse(&text))
    };
    let (alice, walt) = (As::Person(&s.h.alice), As::Person(&s.h.walt));
    let his = turn(walt).await;
    let mut hers = Vec::new();
    for _ in 0..21 {
        hers.push(turn(alice).await);
    }
    assert_eq!(vote(&s, alice, &hers[0], good()).await.0, 404);
    for turn in [&hers[1], &hers[20]] {
        assert_eq!(vote(&s, alice, turn, good()).await.0, 200);
    }
    assert_eq!(vote(&s, walt, &his, good()).await.0, 200);
}

#[tokio::test]
async fn a_wrong_field_is_named() {
    let s = server(Vec::new(), kept()).await;
    let who = As::Person(&s.h.alice);
    let turn = answered(&s, who, good_script()).await;
    let long = "é".repeat(1_001);
    let huge = "x".repeat(200_000);
    for (id, body, field) in [
        ("not-one", good().to_string(), "turn_id"),
        ("%27%20OR%201", good().to_string(), "turn_id"),
        (&*turn, "{}".to_owned(), "rating"),
        (&turn, "[]".to_owned(), "rating"),
        (&turn, json!({"rating": "Bad"}).to_string(), "rating"),
        (&turn, json!({"rating": 1}).to_string(), "rating"),
        (&turn, bad(&long).to_string(), "comment"),
        (&turn, bad(&huge).to_string(), "comment"),
        (
            &turn,
            json!({"rating": "good", "comment": long}).to_string(),
            "comment",
        ),
        (
            &turn,
            json!({"rating": "bad", "comment": ["x"]}).to_string(),
            "comment",
        ),
        (&turn, "{\"rating\"".to_owned(), "body"),
    ] {
        let sent = send(&s.router, "POST", &route(id), who, Body::from(body)).await;
        assert_eq!(sent.0, 400, "{field}: {}", sent.1);
        let error: Value = serde_json::from_str(&sent.1).unwrap();
        assert!(error["error"].as_str().unwrap().contains(field), "{error}");
    }
    listed(&s, 0).await;
    assert_eq!(counts(&s).await.1, json!({"good": 0, "bad": 0}));
    // Exactly the limit, in characters.
    let (status, body) = vote(&s, who, &turn, bad(&"é".repeat(1_000))).await;
    assert_eq!(status, 200, "{body}");
}

// ---------------------------------------------------------------------------
// Together
// ---------------------------------------------------------------------------

/// A double click, two tabs, the sweep and somebody who marks the case, all at once:
/// one case, one vote, and no text once it was marked.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn votes_at_the_same_time_end_in_one_case() {
    let s = server(Vec::new(), kept()).await;
    let who = As::Person(&s.h.alice);
    for script in [good_script(), not_found_script()] {
        let turn = answered(&s, who, script).await;
        let clicks = (0..12).map(|at| {
            let body = if at % 4 == 3 { good() } else { bad("CLICK") };
            vote(&s, who, &turn, body)
        });
        let sweeps = async {
            for _ in 0..5 {
                s.cases.sweep(&s.h.store.reader).await.unwrap();
            }
        };
        let (voted, ()) = tokio::join!(futures_util::future::join_all(clicks), sweeps);
        assert!(voted.iter().all(|(status, _)| *status == 200), "{voted:?}");
        vote(&s, who, &turn, bad("LAST")).await;
        s.cases.settle().await;
        let id = the_case(&s).await["id"].as_str().unwrap().to_owned();
        let one = json!({"recorded": 1, "discarded": 0});
        assert_eq!(counts(&s).await, (one, json!({"good": 0, "bad": 1})));

        let mark = format!("{ROUTE}/{id}/analyzed");
        let clicks = (0..12).map(|_| vote(&s, who, &turn, bad("CLICK")));
        let (_, marked) = tokio::join!(
            futures_util::future::join_all(clicks),
            send(&s.router, "POST", &mark, who, Body::empty()),
        );
        assert_eq!(marked.0, 200);
        assert_eq!(the_case(&s).await["case"], Value::Null);
        assert!(!on_disk(&s, "CLICK"));
        assert!(!on_disk(&s, "QUESTIONMARKER"));
        // For the next round.
        age(&s, 31);
        s.cases.sweep(&s.h.store.reader).await.unwrap();
        let db = Connection::open(file(&s)).unwrap();
        db.execute("DELETE FROM days", []).unwrap();
    }
}

/// Neither the turns in memory nor the votes reach the main database or a later turn.
#[tokio::test]
async fn a_vote_changes_no_later_answer() {
    let s = server(Vec::new(), kept()).await;
    let who = As::Person(&s.h.alice);
    let turn = answered(&s, who, good_script()).await;
    vote(&s, who, &turn, bad("VOTECOMMENT")).await;
    s.llm.script(vec![
        tool("search", json!({"query": "VOTECOMMENT"})),
        tool("read_page", json!({"path": TOPIC})),
        answer("", vec![&format!("default/scratch/{TOPIC}")]),
    ]);
    let messages = json!([{"role": "user", "text": "something else"}]);
    ask(&s, who, asking(messages)).await;
    let later = s.llm.stream_recorded_requests();
    let later = &later.last().unwrap().messages;
    assert!(
        !later
            .iter()
            .any(|message| message.content.contains("QUESTIONMARKER"))
    );
    let main = std::fs::read(s.h.store.db_path()).unwrap();
    let wal = format!("{}-wal", s.h.store.db_path().display());
    let main = [main, std::fs::read(wal).unwrap_or_default()].concat();
    let main = String::from_utf8_lossy(&main);
    assert!(!main.contains("VOTECOMMENT") && !main.contains("QUESTIONMARKER"));
}

/// Waits as long as a request does for the file.
mod slow {
    use super::*;

    /// While another process holds the file, the person is told, and may try again.
    #[tokio::test]
    async fn a_vote_that_cannot_be_written_is_not_lost_in_silence() {
        let s = server(Vec::new(), kept()).await;
        let who = As::Person(&s.h.alice);
        let turn = answered(&s, who, good_script()).await;
        s.cases.settle().await;
        let holder = Connection::open(file(&s)).unwrap();
        holder.execute_batch("BEGIN EXCLUSIVE").unwrap();
        let (status, body) = vote(&s, who, &turn, bad("")).await;
        assert_eq!((status, &body["code"]), (503, &json!("unavailable")));
        holder.execute_batch("ROLLBACK").unwrap();
        let (status, body) = vote(&s, who, &turn, bad("")).await;
        assert_eq!(status, 200, "{body}");
        listed(&s, 1).await;
    }
}
