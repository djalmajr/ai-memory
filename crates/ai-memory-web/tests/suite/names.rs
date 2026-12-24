//! `GET /api/v1/names`: the answer's shape, its limits, and who may read what,
//! on the production authentication stack of the assistant's harness.
//!
//! The matching and ordering rules are covered next to the store.

use std::sync::Arc;

use ai_memory_mcp::auth::AuthState;
use axum::Router;
use axum::body::Body;
use axum::http::StatusCode;
use serde_json::{Value, json};

use super::assistant::{
    Harness, Outcome, ROOT_BEARER, Session, call, harness, mount_router, search_as_proxy, seed_page,
};

async fn get(router: &Router, uri: &str, session: Option<&Session>) -> Outcome {
    call(router, "GET", uri, session, None, None, Body::empty()).await
}

async fn found(router: &Router, uri: &str, session: Option<&Session>) -> Value {
    let outcome = get(router, uri, session).await;
    assert_eq!(outcome.status, StatusCode::OK, "{uri}: {}", outcome.text);
    serde_json::from_str(&outcome.text).unwrap()
}

fn paths(found: &Value) -> Vec<&str> {
    let pages = found["pages"].as_array().unwrap();
    pages.iter().map(|p| p["path"].as_str().unwrap()).collect()
}

fn projects(found: &Value) -> Vec<&str> {
    let projects = found["projects"].as_array().unwrap();
    projects
        .iter()
        .map(|p| p["project"].as_str().unwrap())
        .collect()
}

/// `scratch`, which Alice may read, and the restricted `secret`, which she may
/// not, both with a `notes/` page.
async fn fixture() -> Harness {
    harness(vec![], false).await
}

#[tokio::test]
async fn names_answers_projects_and_pages_and_is_never_cached() {
    let h = fixture().await;
    let body = "# Página semeada do E2E\n\ntexto";
    seed_page(&h.wiki, h.ws, h.scratch, "notes/x.md", body).await;
    let uri = "/api/v1/names?q=scr%20p%C3%A1gina";
    let outcome = get(&h.router, uri, Some(&h.alice)).await;
    assert_eq!(outcome.status, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&outcome.text).unwrap(),
        json!({
            "projects": [],
            "pages": [{
                "workspace": "default",
                "project": "scratch",
                "path": "notes/x.md",
                "title": "Página semeada do E2E",
            }],
        })
    );
    assert_eq!(
        outcome.cache_control.as_deref(),
        Some("private, no-store"),
        "what is found depends on who asks"
    );
    assert_eq!(
        found(&h.router, "/api/v1/names?q=scr", Some(&h.alice)).await["projects"],
        json!([{"workspace": "default", "project": "scratch"}])
    );
    // `+` is a space in a query string, and an encoded one is a plus sign.
    for q in ["semeada+do+e2e", "%22semeada%22%2Bdo%3A%2A"] {
        let uri = format!("/api/v1/names?q={q}");
        assert_eq!(
            paths(&found(&h.router, &uri, Some(&h.alice)).await),
            ["notes/x.md"],
            "{q}"
        );
    }
}

#[tokio::test]
async fn names_refuses_text_without_words_and_a_limit_that_is_no_number() {
    let h = fixture().await;
    for query in [
        "",
        "?q=",
        "?limit=3",
        "?q=%20",
        "?q=%22%28%29%3A*",
        "?q=a&limit=x",
        "?q=a&limit=-1",
        "?q=%ff",
    ] {
        let uri = format!("/api/v1/names{query}");
        let outcome = get(&h.router, &uri, Some(&h.alice)).await;
        assert_eq!(outcome.status, StatusCode::BAD_REQUEST, "{uri}");
        let body: Value = serde_json::from_str(&outcome.text).unwrap();
        assert!(body["error"].is_string(), "{uri}: {body}");
    }
}

#[tokio::test]
async fn names_limit_is_for_each_list_from_1_to_50() {
    let h = fixture().await;
    for n in 0..60 {
        let path = format!("many/{n}.md");
        seed_page(&h.wiki, h.ws, h.scratch, &path, "# Muitas\n\ntexto").await;
        h.store
            .writer
            .get_or_create_project(h.ws, format!("muitas-{n}"), None)
            .await
            .unwrap();
    }
    for (limit, expected) in [
        ("", 8),
        ("&limit=0", 1),
        ("&limit=1", 1),
        ("&limit=50", 50),
        ("&limit=51", 50),
        ("&limit=9999", 50),
    ] {
        let uri = format!("/api/v1/names?q=muitas{limit}");
        let found = found(&h.router, &uri, Some(&h.alice)).await;
        assert_eq!(paths(&found).len(), expected, "{uri}");
        assert_eq!(projects(&found).len(), expected, "{uri}");
    }
}

/// The same people, and the same answers, as a search over every project.
#[tokio::test]
async fn names_shows_only_what_the_caller_may_read() {
    let h = fixture().await;
    // A user: nothing of the restricted project, by page, by name, or by the
    // place it would take in a list of one.
    for q in ["notes", "secret", "s", "default"] {
        for limit in [1, 50] {
            let uri = format!("/api/v1/names?q={q}&limit={limit}");
            let outcome = get(&h.router, &uri, Some(&h.alice)).await;
            assert_eq!(outcome.status, StatusCode::OK, "{uri}");
            assert!(!outcome.text.contains("secret"), "{uri}: {}", outcome.text);
        }
    }
    let alice = found(&h.router, "/api/v1/names?q=s&limit=1", Some(&h.alice)).await;
    assert_eq!(projects(&alice), ["scratch"]);
    let alice = found(&h.router, "/api/v1/names?q=notes", Some(&h.alice)).await;
    assert_eq!(paths(&alice), ["notes/draft.md", "notes/topic.md"]);

    // Root, signed in or with the server's token.
    let uri = "/api/v1/names?q=secret";
    let root = found(&h.router, uri, Some(&h.root)).await;
    assert_eq!(projects(&root), ["secret"]);
    assert_eq!(paths(&root), ["notes/secret.md"]);
    let bearer = call(
        &h.router,
        "GET",
        uri,
        None,
        None,
        Some(ROOT_BEARER),
        Body::empty(),
    )
    .await;
    assert_eq!(serde_json::from_str::<Value>(&bearer.text).unwrap(), root);

    // A trusted proxy's caller has no grants to filter by, and is refused as
    // in a search over every project.
    let (status, body) = search_as_proxy(&h, uri).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert_eq!(
        (status, body),
        search_as_proxy(&h, "/api/v1/search?q=secret").await
    );

    // Nobody.
    let nobody = get(&h.router, uri, None).await;
    assert_eq!(nobody.status, StatusCode::UNAUTHORIZED);
    assert!(!nobody.text.contains("notes/"), "{}", nobody.text);

    // A server without a login has no one to tell apart.
    let open = mount_router(&h.store, &h.wiki, &Arc::new(AuthState::new(None)), None);
    assert_eq!(found(&open, uri, None).await, root);
}
