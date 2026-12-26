//! Reader for the append-only `audit_log` table.

use ai_memory_core::{NewPage, NewUser, PagePath, ProjectId, Tier, UserId, UserRole, WorkspaceId};
use ai_memory_store::{AuditEvent, AuditLogFilter, Compaction, MergeProjectPage, PurgeMode, Store};

async fn seed_page(
    store: &Store,
    ws: WorkspaceId,
    proj: ProjectId,
    path: &str,
    body: &str,
    author_id: Option<UserId>,
) {
    store
        .writer
        .upsert_page(NewPage {
            workspace_id: ws,
            project_id: proj,
            path: PagePath::new(path).unwrap(),
            title: path.to_string(),
            body: body.to_string(),
            tier: Tier::Semantic,
            frontmatter_json: serde_json::json!({}),
            pinned: false,
            links: Vec::new(),
            author_id,
            expires_at: None,
            entities: Vec::new(),
            evidence: Vec::new(),
            trust_class: None,
        })
        .await
        .unwrap();
}

#[tokio::test]
async fn list_audit_events_resolves_names_pages_and_clamps_limit() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();

    let alice = store
        .writer
        .create_human_user(
            NewUser {
                username: "alice".to_string(),
                name: None,
                email: None,
            },
            UserRole::User,
            None,
            false,
        )
        .await
        .unwrap();

    let default_ws = store
        .writer
        .get_or_create_workspace("default".to_string())
        .await
        .unwrap();
    let scratch = store
        .writer
        .get_or_create_project(default_ws, "scratch".to_string(), None)
        .await
        .unwrap();
    let other_ws = store
        .writer
        .get_or_create_workspace("other".to_string())
        .await
        .unwrap();
    let other_proj = store
        .writer
        .get_or_create_project(other_ws, "labs".to_string(), None)
        .await
        .unwrap();

    seed_page(
        &store,
        default_ws,
        scratch,
        "notes/alice.md",
        "attributed",
        Some(alice),
    )
    .await;
    seed_page(
        &store,
        default_ws,
        scratch,
        "notes/anon.md",
        "anonymous",
        None,
    )
    .await;
    seed_page(
        &store,
        other_ws,
        other_proj,
        "notes/elsewhere.md",
        "other scope",
        Some(alice),
    )
    .await;
    // Second write of the same path produces `supersede_page`.
    seed_page(
        &store,
        default_ws,
        scratch,
        "notes/alice.md",
        "attributed v2",
        Some(alice),
    )
    .await;

    let all = store
        .reader
        .list_audit_events(AuditLogFilter::default())
        .await
        .unwrap();
    assert!(all.len() >= 4, "create ×3 + supersede, got {}", all.len());
    assert!(
        all.windows(2).all(|w| w[0].id > w[1].id),
        "newest-first by id"
    );

    let alice_write = all
        .iter()
        .find(|e| e.page_path.as_deref() == Some("notes/alice.md") && e.op == "create_page")
        .expect("attributed create_page");
    assert_eq!(alice_write.workspace.as_deref(), Some("default"));
    assert_eq!(alice_write.project.as_deref(), Some("scratch"));
    assert_eq!(alice_write.author_username.as_deref(), Some("alice"));
    assert_eq!(alice_write.detail, "{}");
    assert!(alice_write.at > 0);

    let anon = all
        .iter()
        .find(|e| e.page_path.as_deref() == Some("notes/anon.md"))
        .expect("anonymous write");
    assert_eq!(anon.author_username, None, "anonymous write yields None");

    let scoped = store
        .reader
        .list_audit_events(AuditLogFilter {
            workspace: Some("default".to_string()),
            project: Some("scratch".to_string()),
            ..AuditLogFilter::default()
        })
        .await
        .unwrap();
    assert!(!scoped.is_empty());
    assert!(scoped.iter().all(|e| {
        e.workspace.as_deref() == Some("default") && e.project.as_deref() == Some("scratch")
    }));
    assert!(
        scoped
            .iter()
            .all(|e| e.page_path.as_deref() != Some("notes/elsewhere.md")),
        "scope filter must not leak the other workspace"
    );

    let supersedes = store
        .reader
        .list_audit_events(AuditLogFilter {
            op: Some("supersede_page".to_string()),
            ..AuditLogFilter::default()
        })
        .await
        .unwrap();
    assert_eq!(supersedes.len(), 1);
    assert_eq!(supersedes[0].op, "supersede_page");

    let first = store
        .reader
        .list_audit_events(AuditLogFilter {
            limit: 2,
            ..AuditLogFilter::default()
        })
        .await
        .unwrap();
    assert_eq!(first.len(), 2);
    let next = store
        .reader
        .list_audit_events(AuditLogFilter {
            before_id: Some(first[1].id),
            limit: 200,
            ..AuditLogFilter::default()
        })
        .await
        .unwrap();
    assert!(!next.is_empty());
    let first_ids: Vec<i64> = first.iter().map(|e| e.id).collect();
    assert!(
        next.iter()
            .all(|e| e.id < first[1].id && !first_ids.contains(&e.id)),
        "keyset must not skip or duplicate the first page"
    );

    let clamped_low = store
        .reader
        .list_audit_events(AuditLogFilter {
            limit: 0,
            ..AuditLogFilter::default()
        })
        .await
        .unwrap();
    assert_eq!(clamped_low.len(), 1, "limit 0 clamps to 1");

    let clamped_high = store
        .reader
        .list_audit_events(AuditLogFilter {
            limit: 10_000,
            ..AuditLogFilter::default()
        })
        .await
        .unwrap();
    assert_eq!(
        clamped_high.len(),
        all.len(),
        "limit 10000 clamps to 200 but we have fewer rows"
    );
    assert!(clamped_high.len() <= 200);
}

/// Who `pages.author_id` says wrote the latest version at `path`.
fn page_author(store: &Store, project: ProjectId, path: &str) -> Option<String> {
    rusqlite::Connection::open(store.db_path())
        .unwrap()
        .query_row(
            "SELECT u.username FROM pages p LEFT JOIN users u ON u.id = p.author_id \
             WHERE p.project_id = ?1 AND p.path = ?2 AND p.is_latest = 1",
            rusqlite::params![project.as_bytes(), path],
            |row| row.get(0),
        )
        .unwrap()
}

async fn create_user(store: &Store, username: &str) -> UserId {
    store
        .writer
        .create_human_user(
            NewUser {
                username: username.to_string(),
                name: None,
                email: None,
            },
            UserRole::User,
            None,
            false,
        )
        .await
        .unwrap()
}

async fn workspace(store: &Store, name: &str) -> WorkspaceId {
    store
        .writer
        .get_or_create_workspace(name.to_string())
        .await
        .unwrap()
}

async fn project(store: &Store, ws: WorkspaceId, name: &str) -> ProjectId {
    store
        .writer
        .get_or_create_project(ws, name.to_string(), None)
        .await
        .unwrap()
}

async fn events(store: &Store, op: &str) -> Vec<AuditEvent> {
    store
        .reader
        .list_audit_events(AuditLogFilter {
            op: Some(op.to_string()),
            ..AuditLogFilter::default()
        })
        .await
        .unwrap()
}

fn detail(event: &AuditEvent) -> serde_json::Value {
    serde_json::from_str(&event.detail).unwrap()
}

/// Two projects with a page at the same path, and the plan that combines them.
/// The plan says `planned_author` wrote the combined page.
async fn colliding_projects(
    store: &Store,
    planned_author: Option<UserId>,
) -> (WorkspaceId, ProjectId, ProjectId, Vec<MergeProjectPage>) {
    let ws = workspace(store, "default").await;
    let source = project(store, ws, "old-name").await;
    let target = project(store, ws, "kept").await;
    let path = PagePath::new("notes/a.md").unwrap();
    let new_page = |project_id, body: &str, author_id| NewPage {
        workspace_id: ws,
        project_id,
        path: path.clone(),
        title: "a".into(),
        body: body.into(),
        tier: Tier::Semantic,
        frontmatter_json: serde_json::json!({}),
        pinned: false,
        links: Vec::new(),
        author_id,
        expires_at: None,
        entities: Vec::new(),
        evidence: Vec::new(),
        trust_class: None,
    };
    let source_page_id = store
        .writer
        .upsert_page(new_page(source, "from source", None))
        .await
        .unwrap();
    let target_page_id = store
        .writer
        .upsert_page(new_page(target, "from target", None))
        .await
        .unwrap();
    let plan = vec![MergeProjectPage {
        path: path.clone(),
        source_page_id,
        target_page_id: Some(target_page_id),
        merged_page: Some(new_page(target, "both", planned_author)),
    }];
    (ws, source, target, plan)
}

/// A merge says who joined the projects, on its own row and on the row of the
/// page it combined, and keeps the name that no longer exists anywhere else.
#[tokio::test]
async fn a_merge_records_who_did_it_and_the_project_that_is_gone() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let alice = create_user(&store, "alice").await;
    let bob = create_user(&store, "bob").await;
    let (ws, source, target, plan) = colliding_projects(&store, Some(bob)).await;

    store
        .writer
        .merge_project_attributed(ws, source, target, plan.clone(), Some(alice), false)
        .await
        .unwrap();
    assert!(
        events(&store, "merge_project").await.is_empty(),
        "a preview records nothing"
    );
    assert!(events(&store, "supersede_page").await.is_empty());

    store
        .writer
        .merge_project_attributed(ws, source, target, plan, Some(alice), true)
        .await
        .unwrap();

    let merges = events(&store, "merge_project").await;
    assert_eq!(merges.len(), 1);
    assert_eq!(merges[0].author_username.as_deref(), Some("alice"));
    assert_eq!(merges[0].project.as_deref(), Some("kept"));
    assert_eq!(
        detail(&merges[0]),
        serde_json::json!({
            "source_project_id": source.to_string(),
            "source_project": "old-name",
        })
    );
    let combined = events(&store, "supersede_page").await;
    assert_eq!(combined.len(), 1);
    assert_eq!(
        combined[0].author_username.as_deref(),
        Some("alice"),
        "the row says who merged, not who wrote"
    );
    assert_eq!(
        page_author(&store, target, "notes/a.md").as_deref(),
        Some("bob"),
        "merging a page does not make its author"
    );
}

#[tokio::test]
async fn a_merge_without_a_user_records_no_author() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let bob = create_user(&store, "bob").await;
    let (ws, source, target, plan) = colliding_projects(&store, Some(bob)).await;

    store
        .writer
        .merge_project(ws, source, target, plan, true)
        .await
        .unwrap();

    for op in ["merge_project", "supersede_page"] {
        let rows = events(&store, op).await;
        assert_eq!(rows.len(), 1, "{op}");
        assert_eq!(rows[0].author_username, None, "{op}");
    }
    assert_eq!(
        page_author(&store, target, "notes/a.md").as_deref(),
        Some("bob")
    );
    assert_eq!(
        detail(&events(&store, "merge_project").await[0])["source_project"],
        "old-name"
    );
}

/// Projects of one name in two workspaces: the ids in the row tell which one
/// moved, and a refused move leaves no row.
#[tokio::test]
async fn a_move_records_who_did_it_and_both_workspaces() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let alice = create_user(&store, "alice").await;
    let (from, twin_ws, to) = (
        workspace(&store, "from").await,
        workspace(&store, "twin").await,
        workspace(&store, "to").await,
    );
    let app = project(&store, from, "app").await;
    let twin = project(&store, twin_ws, "app").await;
    let bob = create_user(&store, "bob").await;
    seed_page(&store, from, app, "notes/a.md", "a", Some(bob)).await;

    let moved = store
        .writer
        .move_project_workspace_attributed(app, from, to, Some(alice))
        .await
        .unwrap();
    assert_eq!(
        moved.audit_log_moved, 1,
        "the move's own row is not history that moved"
    );
    store
        .writer
        .move_project_workspace_attributed(twin, twin_ws, to, Some(alice))
        .await
        .expect_err("the destination already holds an `app`");

    let rows = events(&store, "move_project").await;
    assert_eq!(rows.len(), 1, "a refused move records nothing");
    assert_eq!(
        page_author(&store, app, "notes/a.md").as_deref(),
        Some("bob")
    );
    assert_eq!(rows[0].author_username.as_deref(), Some("alice"));
    assert_eq!(rows[0].workspace.as_deref(), Some("to"));
    assert_eq!(rows[0].project.as_deref(), Some("app"));
    assert_eq!(
        detail(&rows[0]),
        serde_json::json!({
            "source_project_id": app.to_string(),
            "source_project": "app",
            "from_workspace_id": from.to_string(),
            "from_workspace": "from",
            "to_workspace_id": to.to_string(),
            "to_workspace": "to",
            "moved_via": "true-move",
        })
    );
}

/// The purge that ends a copy-purge move records the move as well; a plain
/// purge does not, and neither invents an author.
#[tokio::test]
async fn only_the_purge_that_ends_a_move_records_a_move() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let alice = create_user(&store, "alice").await;
    let (from, to) = (
        workspace(&store, "from").await,
        workspace(&store, "to").await,
    );
    let source = project(&store, from, "app").await;
    let target = project(&store, to, "app").await;
    let plain = project(&store, from, "plain").await;
    let anonymous = project(&store, from, "anonymous").await;

    store
        .writer
        .purge_project(
            from,
            plain,
            "from/plain",
            Some(alice),
            false,
            Compaction::Skip,
            PurgeMode::Commit,
        )
        .await
        .unwrap();
    assert!(
        events(&store, "move_project").await.is_empty(),
        "a plain purge is not a move"
    );

    store
        .writer
        .purge_moved_project((from, source), (to, target), "from/app", Some(alice))
        .await
        .unwrap();
    let rows = events(&store, "move_project").await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].author_username.as_deref(), Some("alice"));
    assert_eq!(rows[0].workspace.as_deref(), Some("to"));
    let recorded = detail(&rows[0]);
    assert_eq!(recorded["source_project_id"], source.to_string());
    assert_eq!(recorded["source_project"], "app");
    assert_eq!(recorded["from_workspace"], "from");
    assert_eq!(recorded["to_workspace"], "to");
    assert_eq!(recorded["moved_via"], "copy-purge");
    assert_eq!(
        events(&store, "purge_project").await[0]
            .author_username
            .as_deref(),
        Some("alice")
    );

    store
        .writer
        .purge_moved_project((from, anonymous), (to, target), "from/anonymous", None)
        .await
        .unwrap();
    for op in ["move_project", "purge_project"] {
        assert_eq!(events(&store, op).await[0].author_username, None, "{op}");
    }
}

#[tokio::test]
async fn a_move_without_a_user_records_no_author() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let (from, to) = (
        workspace(&store, "from").await,
        workspace(&store, "to").await,
    );
    let app = project(&store, from, "app").await;
    let bob = create_user(&store, "bob").await;
    seed_page(&store, from, app, "notes/a.md", "a", Some(bob)).await;
    store
        .writer
        .move_project_workspace(app, from, to)
        .await
        .unwrap();
    let rows = events(&store, "move_project").await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].author_username, None);
    assert_eq!(
        page_author(&store, app, "notes/a.md").as_deref(),
        Some("bob")
    );
}

/// Writing a page for an operation keeps the two people apart on a new page and
/// on a new version, whether or not the operator is a registered user.
#[tokio::test]
async fn an_operator_is_on_the_row_and_never_on_the_page() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let alice = create_user(&store, "alice").await;
    let bob = create_user(&store, "bob").await;
    let ws = workspace(&store, "default").await;
    let app = project(&store, ws, "app").await;
    for (body, author, operator, op) in [
        ("one", None, Some(alice), "create_page"),
        ("two", Some(bob), Some(alice), "supersede_page"),
        ("three", Some(bob), None, "supersede_page"),
    ] {
        store
            .writer
            .upsert_page_as_operator(
                NewPage {
                    workspace_id: ws,
                    project_id: app,
                    path: PagePath::new("notes/a.md").unwrap(),
                    title: "a".into(),
                    body: body.into(),
                    tier: Tier::Semantic,
                    frontmatter_json: serde_json::json!({}),
                    pinned: false,
                    links: Vec::new(),
                    author_id: author,
                    expires_at: None,
                    entities: Vec::new(),
                    evidence: Vec::new(),
                    trust_class: None,
                },
                operator,
            )
            .await
            .unwrap();
        assert_eq!(
            events(&store, op).await[0].author_username.as_deref(),
            operator.map(|_| "alice"),
            "{body}"
        );
        assert_eq!(
            page_author(&store, app, "notes/a.md").as_deref(),
            author.map(|_| "bob"),
            "{body}"
        );
    }
}
