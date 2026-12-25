//! Which projects answer to a name, with what tells them apart, for a person
//! who may read only some of them.

use ai_memory_core::repository_identity::{IdentitySource, IdentityStyle, RepositoryIdentity};
use ai_memory_core::{NewUser, UserRole};
use ai_memory_store::{AccessMode, GrantLevel, ProjectCandidate, ScopeCaller, Store};

fn names(found: &[ProjectCandidate]) -> Vec<(&str, &str)> {
    found
        .iter()
        .map(|one| (one.workspace.as_str(), one.project.as_str()))
        .collect()
}

#[tokio::test]
async fn a_name_finds_what_answers_to_it_and_the_person_may_read() {
    let tmp = tempfile::tempdir().unwrap();
    let store = Store::open(tmp.path()).unwrap();
    let writer = &store.writer;
    let ws = writer.get_or_create_workspace("default").await.unwrap();
    let other = writer.get_or_create_workspace("other").await.unwrap();
    let mut ids = Vec::new();
    for owner in ["acme", "beta"] {
        let identity = RepositoryIdentity {
            identity: format!("github.com/{owner}/api"),
            source: IdentitySource::GitRemote,
        };
        let found = writer
            .resolve_project_by_identity(ws, identity, IdentityStyle::Path, "api", None, None, None)
            .await
            .unwrap();
        ids.push(found.0);
    }
    for (workspace, name) in [
        (other, "API"),
        (ws, "api-docs"),
        (ws, "_global"),
        (ws, "_profile"),
        (ws, "_profile.x"),
    ] {
        writer
            .get_or_create_project(workspace, name, None)
            .await
            .unwrap();
    }
    let hide = |project| writer.set_access_mode(project, AccessMode::Restricted);
    hide(ids[1]).await.unwrap();
    let user = NewUser {
        username: "ana".into(),
        name: None,
        email: None,
    };
    let ana = writer
        .create_human_user(user, UserRole::User, None, false)
        .await
        .unwrap();

    let reader = &store.reader;
    let all = ScopeCaller::Unrestricted;
    let found = reader
        .projects_answering_to(all, None, "api", 20)
        .await
        .unwrap();
    let (acme, beta, away) = (
        ("default", "acme-api"),
        ("default", "beta-api"),
        ("other", "API"),
    );
    assert_eq!(names(&found), [acme, beta, away]);
    assert_eq!(found[0].project_id, ids[0]);
    assert_eq!(found[0].identity.as_deref(), Some("github.com/acme/api"));
    assert_eq!(found[2].identity, None);
    assert_eq!((found[0].pages, found[0].sessions), (0, 0));
    let found = reader
        .projects_answering_to(all, Some(ws), "api", 20)
        .await
        .unwrap();
    assert_eq!(names(&found), [acme, beta]);
    // The grant is applied before the limit, so a hidden one takes no place.
    let hers = ScopeCaller::User(ana);
    let found = reader
        .projects_answering_to(hers, None, "api", 2)
        .await
        .unwrap();
    assert_eq!(names(&found), [acme, away]);
    // The one with that very name is never the one that the limit leaves out.
    let zeta = writer.get_or_create_workspace("zeta").await.unwrap();
    writer
        .get_or_create_project(zeta, "api", None)
        .await
        .unwrap();
    let found = reader
        .projects_answering_to(all, None, "api", 2)
        .await
        .unwrap();
    assert_eq!(names(&found), [("zeta", "api"), acme]);
    for name in ["", "_global", "_profile", "_profile.x", "ap"] {
        let found = reader.projects_answering_to(all, None, name, 20).await;
        assert_eq!(found.unwrap(), [], "{name}");
    }

    let by_id = async |caller, id| reader.readable_project_by_id(caller, id).await.unwrap();
    assert_eq!(by_id(hers, ids[1]).await, None);
    assert!(by_id(all, ids[1]).await.is_some());
    writer
        .grant_memory(ana, ids[1], GrantLevel::Read, None)
        .await
        .unwrap();
    assert_eq!(by_id(hers, ids[1]).await.unwrap().project, "beta-api");
}
