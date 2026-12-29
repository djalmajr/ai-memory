//! A request's writes re-check its project grant as they run
//! (GHSA-4574-3j4v-5v5f).
//!
//! The up-front check (`authorize_scope_for_caller`) and the write it guards
//! are two writer commands, and a revocation is a writer command too. These
//! tests revoke between the two, the order the writer's FIFO queue would give
//! a revocation that arrives mid-request, and send the write through
//! [`WriterHandle::for_caller`]: it must be refused, and every later command of
//! the same request with it. The controls pin what must not change: a grant
//! that still holds, an open project, and an unrestricted caller.

use ai_memory_core::{
    FeedbackKind, NewPage, NewUser, PagePath, ProjectId, Tier, UserId, WorkspaceId,
};
use ai_memory_store::{
    AccessMode, DecayParams, GrantLevel, ProjectAccess, ResolvedScope, ScopeCaller, Store,
    StoreError, WriterHandle, authorize_scope_for_caller,
};

struct Fixture {
    _tmp: tempfile::TempDir,
    store: Store,
    ws: WorkspaceId,
    restricted: ProjectId,
    open: ProjectId,
    alice: UserId,
}

const PATH: &str = "notes/queue.md";

async fn fixture() -> Fixture {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let ws = store
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let restricted = store
        .writer
        .get_or_create_project(ws, "restricted", None)
        .await
        .unwrap();
    let open = store
        .writer
        .get_or_create_project(ws, "open", None)
        .await
        .unwrap();
    store
        .writer
        .set_access_mode(restricted, AccessMode::Restricted)
        .await
        .unwrap();
    let alice = store
        .writer
        .create_human_user(
            NewUser {
                username: "alice".into(),
                name: None,
                email: None,
            },
            ai_memory_core::UserRole::User,
            None,
            false,
        )
        .await
        .unwrap();
    store
        .writer
        .grant_memory(alice, restricted, GrantLevel::Write, None)
        .await
        .unwrap();
    for project in [restricted, open] {
        store
            .writer
            .upsert_page(NewPage {
                workspace_id: ws,
                project_id: project,
                path: PagePath::new(PATH).unwrap(),
                title: "Queue".into(),
                body: "The queue is bounded.".into(),
                tier: Tier::Semantic,
                frontmatter_json: serde_json::json!({}),
                pinned: false,
                links: Vec::new(),
                author_id: None,
                expires_at: None,
                entities: Vec::new(),
                evidence: Vec::new(),
                trust_class: None,
            })
            .await
            .unwrap();
    }
    Fixture {
        _tmp: tmp,
        store,
        ws,
        restricted,
        open,
        alice,
    }
}

/// The up-front check a write path makes, then the handle it writes through.
async fn checked_writer(f: &Fixture, caller: ScopeCaller, project: ProjectId) -> WriterHandle {
    authorize_scope_for_caller(
        &f.store.reader,
        Some(&f.store.writer),
        ResolvedScope {
            workspace_id: f.ws,
            project_id: project,
        },
        caller,
        ProjectAccess::Write,
    )
    .await
    .expect("the up-front check admits the caller");
    f.store
        .writer
        .for_caller(caller, &[(f.ws, project, ProjectAccess::Write)])
}

async fn flag_stale(
    writer: &WriterHandle,
    ws: WorkspaceId,
    project: ProjectId,
) -> Result<(), StoreError> {
    writer
        .record_page_feedback(
            ws,
            project,
            PagePath::new(PATH).unwrap(),
            FeedbackKind::Stale,
            None,
            None,
            DecayParams::default(),
        )
        .await
        .map(|recorded| assert!(recorded.is_some(), "the page exists"))
}

async fn findings(f: &Fixture, project: ProjectId) -> usize {
    f.store
        .reader
        .open_feedback_findings(f.ws, project)
        .await
        .unwrap()
        .len()
}

#[tokio::test]
async fn a_write_is_refused_when_the_grant_is_revoked_after_the_check() {
    let f = fixture().await;
    let writer = checked_writer(&f, ScopeCaller::User(f.alice), f.restricted).await;

    // The revocation lands between the check and the write.
    assert!(
        f.store
            .writer
            .revoke_memory(f.alice, f.restricted, None)
            .await
            .unwrap()
    );

    let refused = flag_stale(&writer, f.ws, f.restricted).await;
    assert!(
        matches!(refused, Err(StoreError::Forbidden(_))),
        "the write must be refused as forbidden: {refused:?}"
    );
    assert_eq!(findings(&f, f.restricted).await, 0, "nothing was recorded");

    // The refusal is sticky for the rest of the request, even once the grant
    // is back: the request was authorized for access it then lost.
    f.store
        .writer
        .grant_memory(f.alice, f.restricted, GrantLevel::Write, None)
        .await
        .unwrap();
    assert!(matches!(
        writer.recheck_access().await,
        Err(StoreError::Forbidden(_))
    ));
}

#[tokio::test]
async fn a_downgrade_to_read_after_the_check_refuses_the_write() {
    let f = fixture().await;
    let writer = checked_writer(&f, ScopeCaller::User(f.alice), f.restricted).await;
    f.store
        .writer
        .grant_memory(f.alice, f.restricted, GrantLevel::Read, None)
        .await
        .unwrap();

    assert!(matches!(
        writer.recheck_access().await,
        Err(StoreError::Forbidden(_))
    ));
    assert!(matches!(
        flag_stale(&writer, f.ws, f.restricted).await,
        Err(StoreError::Forbidden(_))
    ));
    assert_eq!(findings(&f, f.restricted).await, 0);
}

#[tokio::test]
async fn a_write_lands_when_the_grant_holds() {
    let f = fixture().await;
    let writer = checked_writer(&f, ScopeCaller::User(f.alice), f.restricted).await;

    writer.recheck_access().await.expect("still granted");
    flag_stale(&writer, f.ws, f.restricted)
        .await
        .expect("a granted write lands");
    assert_eq!(findings(&f, f.restricted).await, 1);
}

/// An open project admits any user without a grant, and keeps doing so.
#[tokio::test]
async fn an_open_project_is_unaffected() {
    let f = fixture().await;
    f.store
        .writer
        .revoke_memory(f.alice, f.restricted, None)
        .await
        .unwrap();
    let writer = checked_writer(&f, ScopeCaller::User(f.alice), f.open).await;

    flag_stale(&writer, f.ws, f.open)
        .await
        .expect("an open project needs no grant");
    assert_eq!(findings(&f, f.open).await, 1);
}

/// Root and single-user installs carry the server's own authority, which no
/// grant narrows: their handle is not gated at all.
#[tokio::test]
async fn an_unrestricted_caller_is_unaffected() {
    let f = fixture().await;
    let writer = checked_writer(&f, ScopeCaller::Unrestricted, f.restricted).await;
    f.store
        .writer
        .revoke_memory(f.alice, f.restricted, None)
        .await
        .unwrap();

    writer.recheck_access().await.expect("never gated");
    flag_stale(&writer, f.ws, f.restricted)
        .await
        .expect("an unrestricted write lands");
    assert_eq!(findings(&f, f.restricted).await, 1);
}

// --- Ported from the former authority test file: the same scenarios through `for_caller` ---

use ai_memory_core::{
    AgentKind, MessageBox, NewAgentMessage, NewHandoff, Sanitized, Sanitizer, TrustClass,
};
use ai_memory_store::{ConditionalBatchUpsert, ConditionalUpsert, PagePrecondition, StoreResult};

struct PortedFixture {
    _tmp: tempfile::TempDir,
    store: Store,
    ws: WorkspaceId,
    closed: ProjectId,
    open: ProjectId,
    reader: UserId,
    revoked: UserId,
    writer: UserId,
}

async fn ported_fixture() -> PortedFixture {
    let tmp = tempfile::TempDir::new().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let ws = store
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let closed = store
        .writer
        .get_or_create_project(ws, "closed", None)
        .await
        .unwrap();
    let open = store
        .writer
        .get_or_create_project(ws, "open", None)
        .await
        .unwrap();
    let mut users = Vec::new();
    for (name, level) in [
        ("ray", GrantLevel::Read),
        ("rita", GrantLevel::Write),
        ("wren", GrantLevel::Write),
    ] {
        let user = store
            .writer
            .create_human_user(
                NewUser {
                    username: name.into(),
                    name: None,
                    email: None,
                },
                ai_memory_core::UserRole::User,
                None,
                false,
            )
            .await
            .unwrap();
        store
            .writer
            .grant_memory(user, closed, level, None)
            .await
            .unwrap();
        users.push(user);
    }
    store
        .writer
        .set_access_mode(closed, AccessMode::Restricted)
        .await
        .unwrap();
    store
        .writer
        .revoke_memory(users[1], closed, None)
        .await
        .unwrap();
    PortedFixture {
        _tmp: tmp,
        store,
        ws,
        closed,
        open,
        reader: users[0],
        revoked: users[1],
        writer: users[2],
    }
}

impl PortedFixture {
    fn page(&self, path: &str) -> NewPage {
        NewPage {
            workspace_id: self.ws,
            project_id: self.closed,
            path: PagePath::new(path).unwrap(),
            title: path.into(),
            body: "body".into(),
            tier: Tier::Semantic,
            frontmatter_json: serde_json::json!({ "title": path }),
            pinned: false,
            links: Vec::new(),
            author_id: None,
            expires_at: None,
            entities: Vec::new(),
            evidence: Vec::new(),
            trust_class: Some(TrustClass::ToolResult),
        }
    }
    fn message(&self, from: ProjectId, to: ProjectId) -> NewAgentMessage {
        NewAgentMessage {
            from_workspace_id: self.ws,
            from_project_id: from,
            from_agent: AgentKind::Codex,
            from_session_id: None,
            from_owner_user: None,
            to_workspace_id: self.ws,
            to_project_id: to,
            to_agent: None,
            to_session: None,
            to_environment: None,
            broadcast: false,
            subject: None,
            body: "hello".into(),
            nature: ai_memory_core::MessageNature::Unknown,
            evidence: None,
            intent: None,
            expires_at: None,
        }
    }
    fn count(&self, table: &str) -> i64 {
        rusqlite::Connection::open(self.store.db_path())
            .unwrap()
            .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |row| {
                row.get(0)
            })
            .unwrap()
    }
    fn gated(&self, caller: ScopeCaller, projects: &[ProjectId]) -> WriterHandle {
        let checks: Vec<(WorkspaceId, ProjectId, ProjectAccess)> = projects
            .iter()
            .map(|p| (self.ws, *p, ProjectAccess::Write))
            .collect();
        self.store.writer.for_caller(caller, &checks)
    }
    fn refused_callers(&self) -> [(&'static str, ScopeCaller); 2] {
        [
            ("reader", ScopeCaller::User(self.reader)),
            ("revoked", ScopeCaller::User(self.revoked)),
        ]
    }
}

fn assert_forbidden<T: std::fmt::Debug>(result: StoreResult<T>, case: &str) {
    assert!(
        matches!(result, Err(StoreError::Forbidden(_))),
        "{case}: {result:?}"
    );
}

#[tokio::test]
async fn ported_capped_page_write_rechecks_access() {
    let f = ported_fixture().await;
    for (who, caller) in f.refused_callers() {
        let result = f
            .gated(caller, &[f.closed])
            .upsert_page_non_escalating(f.page("notes/a.md"))
            .await;
        assert_forbidden(result, who);
        assert_eq!(f.count("pages"), 0, "{who}");
    }
    let id = f
        .gated(ScopeCaller::User(f.writer), &[f.closed])
        .upsert_page_non_escalating(f.page("notes/a.md"))
        .await
        .unwrap();
    let mut escalated = f.page("notes/a.md");
    escalated.body = "changed".into();
    escalated.trust_class = Some(TrustClass::OperatorAuthored);
    let capped = f
        .gated(ScopeCaller::User(f.writer), &[f.closed])
        .upsert_page_non_escalating(escalated)
        .await
        .unwrap();
    assert_ne!(capped, id);
    assert_eq!(
        f.store.reader.page_trust_class(capped).await.unwrap(),
        Some(TrustClass::ToolResult)
    );
}

#[tokio::test]
async fn ported_capped_conditional_page_write_rechecks_access() {
    let f = ported_fixture().await;
    for (who, caller) in f.refused_callers() {
        let result = f
            .gated(caller, &[f.closed])
            .upsert_page_if_non_escalating(f.page("notes/a.md"), PagePrecondition::Absent)
            .await;
        assert_forbidden(result, who);
        assert_eq!(f.count("pages"), 0, "{who}");
    }
    let written = f
        .gated(ScopeCaller::User(f.writer), &[f.closed])
        .upsert_page_if_non_escalating(f.page("notes/a.md"), PagePrecondition::Absent)
        .await
        .unwrap();
    assert!(matches!(written, ConditionalUpsert::Upserted(_)));
}

#[tokio::test]
async fn ported_capped_conditional_batch_rechecks_every_page() {
    let f = ported_fixture().await;
    let batch = || {
        let mut allowed = f.page("notes/allowed.md");
        allowed.project_id = f.open;
        vec![
            (allowed, PagePrecondition::Absent),
            (f.page("notes/a.md"), PagePrecondition::Absent),
        ]
    };
    for (who, caller) in f.refused_callers() {
        let result = f
            .gated(caller, &[f.open, f.closed])
            .upsert_pages_batch_if_non_escalating(batch())
            .await;
        assert_forbidden(result, who);
        assert_eq!(f.count("pages"), 0, "{who}");
    }
    let written = f
        .gated(ScopeCaller::User(f.writer), &[f.open, f.closed])
        .upsert_pages_batch_if_non_escalating(batch())
        .await
        .unwrap();
    assert!(matches!(written, ConditionalBatchUpsert::Upserted(ids) if ids.len() == 2));
}

#[tokio::test]
async fn ported_explicit_handoff_rechecks_access_and_records_origin() {
    let f = ported_fixture().await;
    let handoff = || NewHandoff {
        workspace_id: f.ws,
        project_id: f.closed,
        from_session_id: None,
        from_agent: AgentKind::Codex,
        to_agent: None,
        cwd: None,
        summary: "where we stopped".into(),
        open_questions: Vec::new(),
        next_steps: Vec::new(),
        files_touched: Vec::new(),
        owner_user: None,
    };
    for (who, caller) in f.refused_callers() {
        let result = f
            .gated(caller, &[f.closed])
            .insert_manual_handoff(Sanitized::new(handoff(), &Sanitizer::builtin()), true)
            .await;
        assert_forbidden(result, who);
        assert_eq!(f.count("handoffs"), 0, "{who}");
    }
    for inferred in [true, false] {
        f.gated(ScopeCaller::User(f.writer), &[f.closed])
            .insert_manual_handoff(Sanitized::new(handoff(), &Sanitizer::builtin()), inferred)
            .await
            .unwrap();
    }
    assert_eq!(f.count("handoffs WHERE scope_inferred = 1"), 1);
    assert_eq!(f.count("handoffs WHERE scope_inferred = 0"), 1);
}

#[tokio::test]
async fn ported_message_rechecks_source_and_recipient_and_capacity() {
    let mut f = ported_fixture().await;
    f.store.writer.set_inbox_capacity(1);
    for (who, caller) in f.refused_callers() {
        // Recipient-only wording: gate covers the recipient (closed).
        let result = f
            .gated(caller, &[f.closed])
            .insert_message(Sanitized::new(
                f.message(f.open, f.closed),
                &Sanitizer::builtin(),
            ))
            .await;
        assert_forbidden(result, who);
        // Source and recipient: the gate must cover both coordinates.
        let result = f
            .gated(caller, &[f.closed, f.open])
            .insert_message(Sanitized::new(
                f.message(f.closed, f.open),
                &Sanitizer::builtin(),
            ))
            .await;
        assert_forbidden(result, who);
        assert_eq!(f.count("agent_messages"), 0, "{who}");
    }
    let send = async || {
        f.gated(ScopeCaller::User(f.writer), &[f.closed])
            .insert_message(Sanitized::new(
                f.message(f.open, f.closed),
                &Sanitizer::builtin(),
            ))
            .await
    };
    send().await.unwrap();
    let error = send().await.unwrap_err().to_string();
    assert!(error.contains("capacity 1"), "{error}");
}

/// The proxy's batches show what the plain listing shows: no expired mail, in
/// the first batch or after a cursor. (Ported unchanged from the former authority test file.)
#[tokio::test]
async fn ported_cursor_inbox_leaves_expired_mail_out() {
    let f = ported_fixture().await;
    let mut ids = Vec::new();
    for _ in 0..4 {
        ids.push(
            f.store
                .writer
                .insert_message(Sanitized::new(
                    f.message(f.open, f.open),
                    &Sanitizer::builtin(),
                ))
                .await
                .unwrap(),
        );
    }
    let db = rusqlite::Connection::open(f.store.db_path()).unwrap();
    for (at, id) in ids.iter().enumerate() {
        let expires_at = (at % 2 == 1).then_some(1);
        db.execute(
            "UPDATE agent_messages SET created_at = ?1, expires_at = ?2 WHERE id = ?3",
            rusqlite::params![at as i64 + 10, expires_at, id.as_bytes()],
        )
        .unwrap();
    }
    let batch = async |after| -> Vec<_> {
        f.store
            .reader
            .list_inbox_with_senders_after(f.ws, f.open, None, 50, after)
            .await
            .unwrap()
            .into_iter()
            .map(|entry| entry.message.id)
            .collect()
    };
    assert_eq!(batch(None).await, [ids[0], ids[2]]);
    assert_eq!(batch(Some((10, ids[0]))).await, [ids[2]]);
    assert!(batch(Some((12, ids[2]))).await.is_empty());
    let plain = f
        .store
        .reader
        .list_messages(f.ws, f.open, MessageBox::Inbox, 50)
        .await
        .unwrap();
    assert_eq!(plain.len(), 2, "control");
}

/// A trusted-proxy caller without a database user is not an unrestricted one:
/// the searches the assistant uses never show it another person's profile.
/// (Ported unchanged from the former authority test file.)
#[tokio::test]
async fn ported_proxy_user_reads_no_private_profile_in_assistant_searches() {
    let f = ported_fixture().await;
    let profile = f
        .store
        .writer
        .get_or_create_project(f.ws, "_profile.00000000000000000000000000000001", None)
        .await
        .unwrap();
    for (project, path) in [(f.open, "notes/public.md"), (profile, "notes/secret.md")] {
        let mut page = f.page(path);
        page.project_id = project;
        f.store.writer.upsert_page(page).await.unwrap();
    }
    for (caller, expected) in [
        (ScopeCaller::ProxyUser, 1),
        (ScopeCaller::Unrestricted, 2),
        (ScopeCaller::User(f.reader), 1),
    ] {
        let reader = &f.store.reader;
        for queries in [&["body"] as &[&str], &["body", "notes"]] {
            let found = reader
                .search_everywhere(queries, &[], 10, caller, None)
                .await
                .unwrap();
            assert_eq!(found.len(), expected, "search {queries:?}, {caller:?}");
        }
        let names = ai_memory_store::NameQuery::parse("notes").unwrap();
        let names = reader.find_names(names, 10, caller).await.unwrap();
        assert_eq!(names.pages.len(), expected, "names, {caller:?}");
    }
}

#[tokio::test]
async fn a_proposal_approval_is_refused_when_the_grant_is_revoked_after_the_check() {
    let f = fixture().await;
    let writer = checked_writer(&f, ScopeCaller::User(f.alice), f.restricted).await;
    f.store
        .writer
        .revoke_memory(f.alice, f.restricted, None)
        .await
        .unwrap();
    let input = ai_memory_store::ApproveAutoImproveProposal {
        workspace_id: f.ws,
        project_id: f.restricted,
        proposal_id: ai_memory_core::AutoImproveProposalId::new(),
        page: NewPage {
            workspace_id: f.ws,
            project_id: f.restricted,
            path: PagePath::new(PATH).unwrap(),
            title: "Queue".into(),
            body: "body".into(),
            tier: Tier::Semantic,
            frontmatter_json: serde_json::json!({}),
            pinned: false,
            links: Vec::new(),
            author_id: None,
            expires_at: None,
            entities: Vec::new(),
            evidence: Vec::new(),
            trust_class: None,
        },
        actor: ai_memory_core::ActorContext::default(),
        author_id: None,
        checkpoint: None,
    };
    // The gate refuses before the proposal lookup: no InvalidState, no write.
    assert!(matches!(
        writer.approve_auto_improve_proposal(input.clone()).await,
        Err(StoreError::Forbidden(_))
    ));
    // Control: the ungated handle reaches the lookup and reports the
    // (absent) proposal instead of a refusal.
    assert!(!matches!(
        f.store.writer.approve_auto_improve_proposal(input).await,
        Err(StoreError::Forbidden(_))
    ));
}
