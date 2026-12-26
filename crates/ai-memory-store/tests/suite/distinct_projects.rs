//! The file of the projects said to be different: what it keeps, what it
//! refuses, and that it is never lost or written over.

use std::path::PathBuf;

use ai_memory_core::{NewUser, ProjectId, UserId, UserRole, WorkspaceId};
use ai_memory_store::distinct_projects::{
    Decider, DistinctAction, DistinctChange, DistinctOutcome, DistinctProjects,
};
use ai_memory_store::{
    AccessMode, AuditEvent, AuditLogFilter, ScopeCaller, Store, StoreError, StoreResult,
};
use rusqlite::Connection;
use serde_json::{Value, json};
use tempfile::TempDir;

use DistinctAction::{Mark, Unmark};
use DistinctOutcome::{Changed, OtherWorkspace, ProjectNotFound, TooMany};

struct Kit {
    tmp: TempDir,
    store: Store,
    distinct: DistinctProjects,
    ws: WorkspaceId,
}

impl Kit {
    async fn new() -> Self {
        let tmp = TempDir::new().unwrap();
        let store = Store::open(tmp.path()).unwrap();
        let ws = store.writer.get_or_create_workspace("w").await.unwrap();
        let distinct = DistinctProjects::new(tmp.path(), store.writer.clone());
        Self {
            tmp,
            store,
            distinct,
            ws,
        }
    }

    async fn project(&self, name: &str) -> ProjectId {
        let writer = &self.store.writer;
        let made = writer.get_or_create_project(self.ws, name, None).await;
        made.unwrap()
    }

    /// Someone who reads what is open to everybody and nothing else.
    async fn person(&self) -> UserId {
        let person = NewUser {
            username: "alice".into(),
            name: None,
            email: None,
        };
        let writer = &self.store.writer;
        let made = writer.create_human_user(person, UserRole::User, None, false);
        made.await.unwrap()
    }

    async fn projects<const N: usize>(&self) -> [ProjectId; N] {
        let mut made = Vec::new();
        for n in 0..N {
            made.push(self.project(&format!("p{n}")).await);
        }
        made.try_into().unwrap()
    }

    async fn ask(
        &self,
        action: DistinctAction,
        projects: &[ProjectId],
    ) -> StoreResult<DistinctOutcome> {
        let change = DistinctChange {
            action,
            workspace_id: self.ws,
            projects: projects.to_vec(),
            caller: ScopeCaller::Unrestricted,
            by: Decider {
                user: None,
                name: Some("root".into()),
            },
        };
        self.distinct.change(change).await
    }

    async fn done(&self, action: DistinctAction, projects: &[ProjectId]) -> DistinctOutcome {
        self.ask(action, projects).await.unwrap()
    }

    async fn all_distinct(&self, projects: &[ProjectId]) -> bool {
        self.distinct.pairs().await.all_distinct(self.ws, projects)
    }

    async fn listed(&self) -> usize {
        let caller = ScopeCaller::Unrestricted;
        let listed = self.distinct.list(&self.store.reader, caller).await;
        listed.unwrap().len()
    }

    async fn audit(&self) -> Vec<AuditEvent> {
        let filter = AuditLogFilter::default();
        let rows = self.store.reader.list_audit_events(filter).await.unwrap();
        let ours = rows.into_iter();
        ours.filter(|row| row.op.ends_with("distinct_projects"))
            .collect()
    }

    fn folder(&self) -> PathBuf {
        self.tmp.path().join("decisions")
    }

    fn file(&self) -> PathBuf {
        self.folder().join("distinct-projects.json")
    }

    /// The pairs in the file, as anybody reads them.
    fn on_disk(&self) -> Vec<Value> {
        let bytes = std::fs::read(self.file()).unwrap();
        let document: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(document["version"], 1);
        document["pairs"].as_array().unwrap().clone()
    }

    fn plant(&self, bytes: impl AsRef<[u8]>) {
        std::fs::create_dir_all(self.folder()).unwrap();
        std::fs::write(self.file(), bytes).unwrap();
    }

    fn sql(&self, statements: &str) {
        let db = Connection::open(self.store.db_path()).unwrap();
        db.busy_timeout(std::time::Duration::from_secs(5)).unwrap();
        db.execute_batch(statements).unwrap();
    }
}

fn is_unavailable<T>(result: &StoreResult<T>) -> bool {
    matches!(result, Err(StoreError::DistinctProjectsUnavailable(_)))
}

#[tokio::test]
async fn every_pair_is_kept_through_a_new_start_and_taken_back() {
    let kit = Kit::new().await;
    let [a, b, c] = kit.projects().await;
    assert!(!kit.all_distinct(&[a, b]).await);
    assert!(!kit.folder().exists(), "asking makes nothing");

    assert_eq!(kit.done(Mark, &[c, a, b]).await, Changed(3));
    assert_eq!(kit.on_disk().len(), 3);
    // Another server over the same folder, and in any order.
    let again = DistinctProjects::new(kit.tmp.path(), kit.store.writer.clone());
    assert!(again.pairs().await.all_distinct(kit.ws, &[b, c, a]));

    assert_eq!(kit.done(Unmark, &[b, a]).await, Changed(1));
    assert!(!kit.all_distinct(&[a, b]).await);
    assert!(kit.all_distinct(&[a, c]).await);
    // One pair of the three is missing.
    assert!(!kit.all_distinct(&[a, b, c]).await);
}

#[tokio::test]
async fn doing_it_again_changes_neither_the_decision_nor_the_audit() {
    let kit = Kit::new().await;
    let [a, b, c] = kit.projects().await;
    kit.done(Mark, &[a, b]).await;
    let before = kit.on_disk();
    assert_eq!(kit.done(Mark, &[b, a]).await, Changed(0));
    assert_eq!(kit.on_disk(), before);
    assert_eq!(kit.done(Mark, &[a, b, c]).await, Changed(2));
    assert!(kit.on_disk().contains(&before[0]), "who and when stay");
    assert_eq!(kit.audit().await.len(), 2);

    assert_eq!(kit.done(Unmark, &[a, b, c]).await, Changed(3));
    assert_eq!(kit.done(Unmark, &[a, b, c]).await, Changed(0));
    let audit = kit.audit().await;
    assert_eq!(audit.len(), 3);
    assert_eq!(audit[0].op, "unmark_distinct_projects");
    assert_eq!(audit[0].workspace.as_deref(), Some("w"));
    let detail: Value = serde_json::from_str(&audit[0].detail).unwrap();
    assert_eq!(detail, json!({"project_ids": [a, b, c], "pairs": 3}));
}

#[tokio::test]
async fn a_project_that_is_gone_or_moved_takes_its_pairs_at_the_next_write() {
    let kit = Kit::new().await;
    let [a, b, c, d] = kit.projects().await;
    kit.done(Mark, &[a, b, c, d]).await;
    let writer = &kit.store.writer;
    writer
        .merge_project(kit.ws, b, a, Vec::new(), true)
        .await
        .unwrap();
    let other = writer.get_or_create_workspace("other").await.unwrap();
    writer
        .move_project_workspace(c, kit.ws, other)
        .await
        .unwrap();
    // Only `a` and `d` are left, and the file still has the six.
    assert_eq!((kit.listed().await, kit.on_disk().len()), (1, 6));
    let e = kit.project("e").await;
    assert_eq!(kit.done(Mark, &[a, e]).await, Changed(1));
    assert_eq!(kit.on_disk().len(), 2);
    assert!(kit.all_distinct(&[a, d]).await);
    assert_eq!(kit.done(Mark, &[a, b]).await, ProjectNotFound);
    assert_eq!(kit.done(Mark, &[a, c]).await, OtherWorkspace);
}

#[tokio::test]
async fn decisions_made_at_the_same_time_are_all_kept() {
    let kit = Kit::new().await;
    let projects: [ProjectId; 9] = kit.projects().await;
    let mut asked = tokio::task::JoinSet::new();
    for other in &projects[1..] {
        let (distinct, ws, pair) = (kit.distinct.clone(), kit.ws, vec![projects[0], *other]);
        asked.spawn(async move {
            let change = DistinctChange {
                action: Mark,
                workspace_id: ws,
                projects: pair,
                caller: ScopeCaller::Unrestricted,
                by: Decider::default(),
            };
            distinct.change(change).await.unwrap()
        });
    }
    assert_eq!(asked.join_all().await, [Changed(1); 8]);
    assert_eq!(kit.on_disk().len(), 8);
}

#[tokio::test]
async fn a_decision_beside_the_merge_of_the_same_projects_leaves_nothing_in_effect() {
    for decide_first in [true, false] {
        let kit = Kit::new().await;
        let [a, b, c] = kit.projects().await;
        let merge = kit
            .store
            .writer
            .merge_project(kit.ws, b, a, Vec::new(), true);
        let pair = [a, b];
        let decide = kit.ask(Mark, &pair);
        let outcome = if decide_first {
            let (decided, merged) = tokio::join!(biased; decide, merge);
            merged.unwrap();
            decided.unwrap()
        } else {
            let (merged, decided) = tokio::join!(biased; merge, decide);
            merged.unwrap();
            decided.unwrap()
        };
        let wanted = if decide_first {
            Changed(1)
        } else {
            ProjectNotFound
        };
        assert_eq!(outcome, wanted);
        assert_eq!(kit.listed().await, 0);
        kit.done(Mark, &[a, c]).await;
        assert_eq!(kit.on_disk().len(), 1);
    }
}

#[tokio::test]
async fn a_file_that_cannot_be_read_counts_for_nothing_and_is_never_written_over() {
    let kit = Kit::new().await;
    let [a, b, c] = kit.projects().await;
    kit.done(Mark, &[a, b]).await;
    let good = std::fs::read(kit.file()).unwrap();
    let mut document: Value = serde_json::from_slice(&good).unwrap();
    let mut with = |version: Value| {
        document["version"] = version;
        document.to_string().into_bytes()
    };
    let (newer, unknown) = (with(json!(2)), with(json!("1")));
    let pair = |one: ProjectId, other: ProjectId| {
        json!({
            "workspace_id": kit.ws, "project_ids": [one, other],
            "decided_at": "2026-01-01T00:00:00Z",
        })
    };
    let mut pairs = vec![pair(a, b)];
    pairs.resize_with(1_001, || pair(ProjectId::new(), ProjectId::new()));
    let too_many = json!({"version": 1, "pairs": pairs});
    let bad = [
        b"".to_vec(),
        good[..good.len() / 2].to_vec(),
        b"\xff\xfe".to_vec(),
        b"[]".to_vec(),
        newer,
        unknown,
        json!({"version": 1, "pairs": [pair(a, a)]})
            .to_string()
            .into(),
        too_many.to_string().into(),
        // Valid, and enormous.
        [&good[..], &vec![b' '; 3 * 1024 * 1024]].concat(),
    ];
    for bytes in bad {
        let start = String::from_utf8_lossy(&bytes[..bytes.len().min(60)]).into_owned();
        kit.plant(&bytes);
        assert!(!kit.all_distinct(&[a, b]).await, "{start}");
        for action in [Mark, Unmark] {
            assert!(is_unavailable(&kit.ask(action, &[a, c]).await), "{start}");
        }
        let caller = ScopeCaller::Unrestricted;
        let listed = kit.distinct.list(&kit.store.reader, caller).await;
        assert!(is_unavailable(&listed), "{start}");
        assert!(std::fs::read(kit.file()).unwrap() == bytes, "{start}");
    }
    assert_eq!(kit.audit().await.len(), 1);
    kit.plant(good);
    assert!(kit.all_distinct(&[a, b]).await);
    assert_eq!(kit.done(Mark, &[a, c]).await, Changed(1));
}

#[tokio::test]
async fn a_write_that_stopped_half_way_leaves_the_file_whole() {
    let kit = Kit::new().await;
    let [a, b, c] = kit.projects().await;
    kit.done(Mark, &[a, b]).await;
    let unfinished = kit.folder().join("distinct-projects.json.tmp");
    std::fs::write(&unfinished, b"{\"version\": 1, \"pai").unwrap();
    assert!(kit.all_distinct(&[a, b]).await);
    assert_eq!(kit.done(Mark, &[a, c]).await, Changed(1));
    assert_eq!(kit.on_disk().len(), 2);
    assert!(!unfinished.exists());
}

/// The file and the audit row are one change: without the row, whether it could
/// not be written or not be committed, the file is what it was.
#[tokio::test]
async fn a_change_that_is_not_audited_is_not_in_the_file() {
    let refused = "CREATE TRIGGER no_row BEFORE INSERT ON audit_log \
                   BEGIN SELECT RAISE(ABORT, 'no'); END;";
    let not_committed = "CREATE TABLE late (id INTEGER REFERENCES none_such(id) \
                             DEFERRABLE INITIALLY DEFERRED); \
                         CREATE TABLE none_such (id INTEGER PRIMARY KEY); \
                         CREATE TRIGGER no_commit AFTER INSERT ON audit_log \
                         BEGIN INSERT INTO late VALUES (7); END;";
    for fault in [refused, not_committed] {
        let kit = Kit::new().await;
        let [a, b, c] = kit.projects().await;
        kit.sql(fault);
        kit.ask(Mark, &[a, b]).await.unwrap_err();
        assert!(!kit.file().exists());
        kit.sql("DROP TRIGGER IF EXISTS no_row; DROP TRIGGER IF EXISTS no_commit;");
        kit.done(Mark, &[a, b]).await;
        let before = std::fs::read(kit.file()).unwrap();
        kit.sql(&fault.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS"));
        kit.ask(Mark, &[a, c]).await.unwrap_err();
        assert_eq!(std::fs::read(kit.file()).unwrap(), before);
    }
}

#[tokio::test]
async fn at_most_a_thousand_pairs_that_still_hold_are_kept() {
    let kit = Kit::new().await;
    // 45 projects make 990 pairs.
    let projects: [ProjectId; 50] = kit.projects().await;
    let pair = |one: ProjectId, other: ProjectId| {
        json!({
            "workspace_id": kit.ws, "project_ids": [one, other],
            "decided_at": "2026-01-01T00:00:00Z",
        })
    };
    let mut pairs = Vec::new();
    for (at, one) in projects[..45].iter().enumerate() {
        pairs.extend(projects[at + 1..45].iter().map(|other| pair(*one, *other)));
    }
    let planted = json!({"version": 1, "pairs": pairs}).to_string();
    kit.plant(&planted);
    // Ten more fill it, and the next one does not fit.
    assert_eq!(kit.done(Mark, &projects[45..50]).await, Changed(10));
    let full = std::fs::read(kit.file()).unwrap();
    let one_more = [projects[0], projects[45]];
    assert_eq!(kit.done(Mark, &one_more).await, TooMany);
    assert_eq!(std::fs::read(kit.file()).unwrap(), full);
    // One of a project that is gone does not take a place.
    let writer = &kit.store.writer;
    let merged = writer.merge_project(kit.ws, projects[49], projects[48], Vec::new(), true);
    merged.await.unwrap();
    assert_eq!(kit.done(Mark, &one_more).await, Changed(1));
    assert_eq!(kit.on_disk().len(), 997);
}

#[tokio::test]
async fn reserved_scopes_and_private_profiles_are_like_no_project() {
    let kit = Kit::new().await;
    let [a, b] = kit.projects().await;
    let nobody = ProjectId::new();
    for name in ["_global", "_profile", "_profile.someone"] {
        let reserved = kit.project(name).await;
        assert_eq!(kit.done(Mark, &[a, reserved]).await, ProjectNotFound);
        // Also when the file was written by hand.
        let pair = json!({
            "workspace_id": kit.ws, "project_ids": [a, reserved],
            "decided_at": "2026-01-01T00:00:00Z",
        });
        kit.plant(json!({"version": 1, "pairs": [pair]}).to_string());
        assert_eq!(kit.listed().await, 0);
        std::fs::remove_file(kit.file()).unwrap();
    }
    assert_eq!(kit.done(Mark, &[a, nobody]).await, ProjectNotFound);
    assert_eq!(kit.done(Mark, &[a, b]).await, Changed(1));
}

/// Whoever the caller is, the store itself never tells of a project they may not
/// read, nor lets them decide about it.
#[tokio::test]
async fn a_project_the_caller_may_not_read_is_like_no_project() {
    let kit = Kit::new().await;
    let [a, b, hidden] = kit.projects().await;
    let alice = kit.person().await;
    let writer = &kit.store.writer;
    let restricted = AccessMode::Restricted;
    writer.set_access_mode(hidden, restricted).await.unwrap();
    kit.done(Mark, &[a, b, hidden]).await;

    let caller = ScopeCaller::User(alice);
    let listed = kit.distinct.list(&kit.store.reader, caller).await.unwrap();
    assert_eq!(listed.len(), 1);
    assert!(!listed[0].project_ids.contains(&hidden));
    let undo = |projects: Vec<ProjectId>| {
        let change = DistinctChange {
            action: Unmark,
            workspace_id: kit.ws,
            projects,
            caller,
            by: Decider {
                user: Some(alice),
                name: Some("not kept".into()),
            },
        };
        kit.distinct.change(change)
    };
    assert_eq!(undo(vec![a, hidden]).await.unwrap(), ProjectNotFound);
    assert_eq!(kit.on_disk().len(), 3);
    assert_eq!(undo(vec![a, b]).await.unwrap(), Changed(1));
    let author = kit.audit().await.remove(0).author_username;
    assert_eq!(author.as_deref(), Some("alice"));
}

/// Told that the other project is elsewhere, the person would learn that the
/// hidden one exists.
#[tokio::test]
async fn a_hidden_project_beside_one_of_another_workspace_is_not_found() {
    let kit = Kit::new().await;
    let [hidden] = kit.projects().await;
    let alice = kit.person().await;
    let writer = &kit.store.writer;
    let other = writer.get_or_create_workspace("other").await.unwrap();
    let elsewhere = writer.get_or_create_project(other, "e", None).await;
    let elsewhere = elsewhere.unwrap();
    let restricted = AccessMode::Restricted;
    writer.set_access_mode(hidden, restricted).await.unwrap();
    let ask = |projects: [ProjectId; 2]| {
        kit.distinct.change(DistinctChange {
            action: Mark,
            workspace_id: kit.ws,
            projects: projects.to_vec(),
            caller: ScopeCaller::User(alice),
            by: Decider::default(),
        })
    };
    for pair in [[elsewhere, hidden], [hidden, elsewhere]] {
        assert_eq!(ask(pair).await.unwrap(), ProjectNotFound);
    }
    // The control: the same two places, with nothing hidden.
    let open = kit.project("open").await;
    assert_eq!(ask([elsewhere, open]).await.unwrap(), OtherWorkspace);
}

#[tokio::test]
async fn the_newest_decision_is_listed_first() {
    let kit = Kit::new().await;
    let [a, b, c, d] = kit.projects().await;
    let pair = |other: ProjectId, day: u8| {
        json!({
            "workspace_id": kit.ws, "project_ids": [a, other],
            "decided_at": format!("2026-01-0{day}T00:00:00Z"),
        })
    };
    // Neither the order of the file nor the one of the ids.
    let pairs = [pair(b, 2), pair(c, 3), pair(d, 1)];
    kit.plant(json!({"version": 1, "pairs": pairs}).to_string());
    let caller = ScopeCaller::Unrestricted;
    let listed = kit.distinct.list(&kit.store.reader, caller).await.unwrap();
    let days: Vec<&str> = listed.iter().map(|one| &one.decided_at[..10]).collect();
    assert_eq!(days, ["2026-01-03", "2026-01-02", "2026-01-01"]);
}

#[tokio::test]
async fn a_name_without_a_user_id_is_cut_at_a_hundred_characters() {
    let kit = Kit::new().await;
    let [a, b, c] = kit.projects().await;
    for (other, length, kept) in [(b, 100, 100), (c, 101, 100)] {
        let change = DistinctChange {
            action: Mark,
            workspace_id: kit.ws,
            projects: vec![a, other],
            caller: ScopeCaller::Unrestricted,
            by: Decider {
                user: None,
                name: Some("é".repeat(length)),
            },
        };
        kit.distinct.change(change).await.unwrap();
        let caller = ScopeCaller::Unrestricted;
        let listed = kit.distinct.list(&kit.store.reader, caller).await.unwrap();
        let one = listed.iter().find(|one| one.project_ids.contains(&other));
        let name = one.unwrap().decided_by.clone();
        assert_eq!(name, Some("é".repeat(kept)), "{length}");
    }
}

#[cfg(unix)]
mod unix {
    use std::os::unix::fs::{PermissionsExt as _, symlink};
    use std::path::Path;

    use super::*;

    fn mode(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[tokio::test]
    async fn only_the_owner_reads_the_folder_and_the_file() {
        let kit = Kit::new().await;
        let [a, b] = kit.projects().await;
        // As `reset` leaves it.
        std::fs::create_dir(kit.folder()).unwrap();
        std::fs::set_permissions(kit.folder(), std::fs::Permissions::from_mode(0o755)).unwrap();
        kit.done(Mark, &[a, b]).await;
        assert_eq!((mode(&kit.folder()), mode(&kit.file())), (0o700, 0o600));
    }

    #[tokio::test]
    async fn a_file_opened_to_everybody_counts_and_is_closed_by_the_next_write() {
        let kit = Kit::new().await;
        let [a, b, c] = kit.projects().await;
        kit.done(Mark, &[a, b]).await;
        std::fs::set_permissions(kit.file(), std::fs::Permissions::from_mode(0o666)).unwrap();
        assert!(kit.all_distinct(&[a, b]).await);
        assert_eq!(mode(&kit.file()), 0o666, "reading changes nothing");
        kit.done(Mark, &[a, c]).await;
        assert_eq!(mode(&kit.file()), 0o600);
        assert!(kit.all_distinct(&[a, b]).await);
    }

    #[tokio::test]
    async fn a_link_is_neither_followed_nor_replaced() {
        let kit = Kit::new().await;
        let [a, b, c] = kit.projects().await;
        kit.done(Mark, &[a, b]).await;
        let good = std::fs::read(kit.file()).unwrap();
        let outside = TempDir::new().unwrap();
        let target = outside.path().join("distinct-projects.json");
        std::fs::write(&target, &good).unwrap();
        let refused = async || {
            assert!(!kit.all_distinct(&[a, b]).await);
            assert!(is_unavailable(&kit.ask(Mark, &[a, c]).await));
            assert_eq!(std::fs::read(&target).unwrap(), good);
        };

        std::fs::remove_file(kit.file()).unwrap();
        symlink(&target, kit.file()).unwrap();
        refused().await;
        assert!(kit.file().is_symlink());

        std::fs::remove_file(kit.file()).unwrap();
        std::fs::remove_dir(kit.folder()).unwrap();
        symlink(outside.path(), kit.folder()).unwrap();
        refused().await;
        assert!(kit.folder().is_symlink());

        // A link in the place of the unfinished write goes, and not its target.
        std::fs::remove_file(kit.folder()).unwrap();
        std::fs::create_dir(kit.folder()).unwrap();
        symlink(&target, kit.folder().join("distinct-projects.json.tmp")).unwrap();
        kit.done(Mark, &[a, c]).await;
        assert_eq!(std::fs::read(&target).unwrap(), good);
        assert!(!kit.file().is_symlink());
    }

    #[tokio::test]
    async fn a_write_that_fails_changes_neither_the_file_nor_the_audit() {
        let kit = Kit::new().await;
        let [a, b, c] = kit.projects().await;
        kit.done(Mark, &[a, b]).await;
        let before = std::fs::read(kit.file()).unwrap();
        // A folder in the place of the unfinished write, which is not removed.
        let unfinished = kit.folder().join("distinct-projects.json.tmp");
        std::fs::create_dir(&unfinished).unwrap();
        assert!(is_unavailable(&kit.ask(Mark, &[a, c]).await));
        assert_eq!(std::fs::read(kit.file()).unwrap(), before);
        assert_eq!(kit.audit().await.len(), 1);
    }
}
