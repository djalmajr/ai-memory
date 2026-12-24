//! The writer re-checks the caller's write access in the transaction that
//! writes. Every writer command that takes a `WriteAuthority` refuses a caller
//! whose access is read-only, or was revoked after the preflight, and leaves
//! nothing behind; a caller that can write is the control.

use ai_memory_core::{
    AgentKind, MessageBox, NewAgentMessage, NewHandoff, NewPage, NewUser, PagePath, ProjectId,
    Tier, TrustClass, UserId, WorkspaceId,
};
use ai_memory_store::{
    AccessMode, ConditionalBatchUpsert, ConditionalUpsert, GrantLevel, PagePrecondition,
    ScopeCaller, Store, StoreError, StoreResult,
};

struct Fixture {
    _tmp: tempfile::TempDir,
    store: Store,
    ws: WorkspaceId,
    /// Restricted: only a grant opens it.
    closed: ProjectId,
    open: ProjectId,
    reader: UserId,
    revoked: UserId,
    writer: UserId,
}

async fn fixture() -> Fixture {
    let tmp = tempfile::TempDir::new().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let ws = store
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    let mut projects = Vec::new();
    for name in ["closed", "open"] {
        let project = store.writer.get_or_create_project(ws, name, None).await;
        projects.push(project.unwrap());
    }
    let (closed, open) = (projects[0], projects[1]);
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
    // The grant the preflight saw is gone by the time the command runs.
    store
        .writer
        .revoke_memory(users[1], closed, None)
        .await
        .unwrap();
    Fixture {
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

impl Fixture {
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

    fn refused_callers(&self) -> [(&'static str, ScopeCaller); 2] {
        [
            ("reader", ScopeCaller::User(self.reader)),
            ("revoked", ScopeCaller::User(self.revoked)),
        ]
    }
}

fn assert_refused<T: std::fmt::Debug>(result: StoreResult<T>, case: &str) {
    assert!(
        matches!(result, Err(StoreError::PageWriteForbidden { .. })),
        "{case}: {result:?}"
    );
}

#[tokio::test]
async fn a_capped_page_write_rechecks_the_authority() {
    let f = fixture().await;
    for (who, caller) in f.refused_callers() {
        let result = f
            .store
            .writer
            .upsert_page_non_escalating_with_authority(f.page("notes/a.md"), Some(caller))
            .await;
        assert_refused(result, who);
        assert_eq!(f.count("pages"), 0, "{who}");
    }
    let id = f
        .store
        .writer
        .upsert_page_non_escalating_with_authority(
            f.page("notes/a.md"),
            Some(ScopeCaller::User(f.writer)),
        )
        .await
        .unwrap();

    // The cap still applies to a caller that may write.
    let mut escalated = f.page("notes/a.md");
    escalated.body = "changed".into();
    escalated.trust_class = Some(TrustClass::OperatorAuthored);
    let capped = f
        .store
        .writer
        .upsert_page_non_escalating_with_authority(escalated, Some(ScopeCaller::User(f.writer)))
        .await
        .unwrap();
    assert_ne!(capped, id);
    assert_eq!(
        f.store.reader.page_trust_class(capped).await.unwrap(),
        Some(TrustClass::ToolResult)
    );
}

#[tokio::test]
async fn a_capped_conditional_page_write_rechecks_the_authority() {
    let f = fixture().await;
    for (who, caller) in f.refused_callers() {
        let result = f
            .store
            .writer
            .upsert_page_if_non_escalating_with_authority(
                f.page("notes/a.md"),
                PagePrecondition::Absent,
                Some(caller),
            )
            .await;
        assert_refused(result, who);
        assert_eq!(f.count("pages"), 0, "{who}");
    }
    let written = f
        .store
        .writer
        .upsert_page_if_non_escalating_with_authority(
            f.page("notes/a.md"),
            PagePrecondition::Absent,
            Some(ScopeCaller::User(f.writer)),
        )
        .await
        .unwrap();
    assert!(matches!(written, ConditionalUpsert::Upserted(_)));
}

/// One page the caller may not write refuses the whole batch, the pages it may
/// write included.
#[tokio::test]
async fn a_capped_conditional_batch_rechecks_the_authority_of_every_page() {
    let f = fixture().await;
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
            .store
            .writer
            .upsert_pages_batch_if_non_escalating_with_authority(batch(), Some(caller))
            .await;
        assert_refused(result, who);
        assert_eq!(f.count("pages"), 0, "{who}");
    }
    let written = f
        .store
        .writer
        .upsert_pages_batch_if_non_escalating_with_authority(
            batch(),
            Some(ScopeCaller::User(f.writer)),
        )
        .await
        .unwrap();
    assert!(matches!(written, ConditionalBatchUpsert::Upserted(ids) if ids.len() == 2));
}

#[tokio::test]
async fn an_explicit_handoff_rechecks_the_authority_and_records_its_origin() {
    let f = fixture().await;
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
        for create_refusal in [true, false] {
            let result = f
                .store
                .writer
                .insert_manual_handoff_with_refusal(handoff(), true, Some(caller), create_refusal)
                .await;
            assert_refused(result, who);
        }
        assert_eq!(f.count("handoffs"), 0, "{who}");
    }
    for inferred in [true, false] {
        f.store
            .writer
            .insert_manual_handoff_with_authority(
                handoff(),
                inferred,
                Some(ScopeCaller::User(f.writer)),
            )
            .await
            .unwrap();
    }
    assert_eq!(f.count("handoffs WHERE scope_inferred = 1"), 1);
    assert_eq!(f.count("handoffs WHERE scope_inferred = 0"), 1);
}

#[tokio::test]
async fn a_message_rechecks_the_authority_and_the_configured_capacity() {
    let mut f = fixture().await;
    f.store.writer.set_inbox_capacity(1);
    for (who, caller) in f.refused_callers() {
        let result = f
            .store
            .writer
            .insert_message_with_authority(f.message(f.open, f.closed), Some(caller))
            .await;
        assert_refused(result, who);
        let result = f
            .store
            .writer
            .insert_message_with_source_and_recipient_authority(
                f.message(f.closed, f.open),
                Some(caller),
            )
            .await;
        assert_refused(result, who);
        assert_eq!(f.count("agent_messages"), 0, "{who}");
    }
    let send = || {
        f.store.writer.insert_message_with_authority(
            f.message(f.open, f.closed),
            Some(ScopeCaller::User(f.writer)),
        )
    };
    send().await.unwrap();
    let error = send().await.unwrap_err().to_string();
    assert!(error.contains("capacity 1"), "{error}");
}

/// The proxy's batches show what the plain listing shows: no expired mail, in
/// the first batch or after a cursor.
#[tokio::test]
async fn the_cursor_inbox_leaves_expired_mail_out() {
    let f = fixture().await;
    let mut ids = Vec::new();
    for _ in 0..4 {
        let message = f.message(f.open, f.open);
        ids.push(f.store.writer.insert_message(message).await.unwrap());
    }
    let db = rusqlite::Connection::open(f.store.db_path()).unwrap();
    for (at, id) in ids.iter().enumerate() {
        // The second and the last are past their expiry.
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
#[tokio::test]
async fn a_proxy_user_reads_no_private_profile_in_the_assistant_searches() {
    let f = fixture().await;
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
