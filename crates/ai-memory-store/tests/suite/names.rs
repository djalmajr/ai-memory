//! Finding projects and pages by name (`ReaderPool::find_names`).
//!
//! Every word typed must start a word of the title, the path, the project or
//! the workspace; a page's text never counts, and neither does the name of
//! anything the viewer may not read.

use ai_memory_core::{NewPage, NewUser, PagePath, ProjectId, Tier, UserId, UserRole};
use ai_memory_store::{AccessMode, GrantLevel, NameMatches, NameQuery, Store};
use tempfile::TempDir;

struct Fixture {
    tmp: TempDir,
    store: Store,
}

impl Fixture {
    fn new() -> Self {
        let tmp = TempDir::new().unwrap();
        let store = Store::open(tmp.path()).unwrap();
        Self { tmp, store }
    }

    async fn project(&self, workspace: &str, project: &str) -> ProjectId {
        let writer = &self.store.writer;
        let ws = writer.get_or_create_workspace(workspace).await.unwrap();
        writer
            .get_or_create_project(ws, project, None)
            .await
            .unwrap()
    }

    /// Write a page last updated at `updated_at`.
    async fn page(&self, scope: (&str, &str), path: &str, title: &str, updated_at: i64) {
        self.write(scope, path, title, "texto qualquer", None).await;
        self.execute(
            "UPDATE pages SET updated_at = ?1 WHERE path = ?2 AND is_latest = 1",
            (updated_at, path),
        );
    }

    async fn write(
        &self,
        (workspace, project): (&str, &str),
        path: &str,
        title: &str,
        body: &str,
        expires_at: Option<jiff::Timestamp>,
    ) {
        let project_id = self.project(workspace, project).await;
        let writer = &self.store.writer;
        let workspace_id = writer.get_or_create_workspace(workspace).await.unwrap();
        writer
            .upsert_page(NewPage {
                workspace_id,
                project_id,
                path: PagePath::new(path).unwrap(),
                title: title.to_owned(),
                body: body.to_owned(),
                tier: Tier::Semantic,
                frontmatter_json: serde_json::json!({}),
                pinned: false,
                links: Vec::new(),
                author_id: None,
                expires_at,
                entities: Vec::new(),
                evidence: Vec::new(),
                trust_class: None,
            })
            .await
            .unwrap();
    }

    fn execute(&self, sql: &str, params: impl rusqlite::Params) {
        rusqlite::Connection::open(self.tmp.path().join("db/memory.sqlite"))
            .unwrap()
            .execute(sql, params)
            .unwrap();
    }

    async fn find(&self, text: &str, limit: usize, viewer: Option<UserId>) -> NameMatches {
        let query = NameQuery::parse(text).unwrap_or_else(|| panic!("{text:?} has no word"));
        self.store
            .reader
            .find_names(query, limit, viewer)
            .await
            .unwrap()
    }

    async fn page_paths(&self, text: &str) -> Vec<String> {
        paths(&self.find(text, 50, None).await)
    }

    async fn project_names(&self, text: &str) -> Vec<String> {
        projects(&self.find(text, 50, None).await)
    }

    async fn user(&self, username: &str) -> UserId {
        self.store
            .writer
            .create_human_user(
                NewUser {
                    username: username.into(),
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
}

fn paths(found: &NameMatches) -> Vec<String> {
    found.pages.iter().map(|page| page.path.clone()).collect()
}

fn projects(found: &NameMatches) -> Vec<String> {
    found
        .projects
        .iter()
        .map(|found| format!("{}/{}", found.workspace, found.project))
        .collect()
}

/// The pages the contract's examples are about.
async fn examples() -> Fixture {
    let f = Fixture::new();
    let e2e = ("e2e-ws", "e2e-proj");
    f.page(e2e, "notes/x.md", "Página semeada do E2E", 1).await;
    f.page(e2e, "notes/linha.md", "Linha do tempo histórica", 2)
        .await;
    f.page(
        e2e,
        "decisions/trocar-fornecedor.md",
        "Mudança de compras",
        3,
    )
    .await;
    f.page(
        ("e2e-ws", "estoque"),
        "runbooks/contagem.md",
        "Contagem-mensal do depósito",
        4,
    )
    .await;
    f
}

#[tokio::test]
async fn each_word_is_the_start_of_a_word_of_the_names() {
    let f = examples().await;
    for (text, expected) in [
        ("seme", "notes/x.md"),
        ("SEME", "notes/x.md"),
        ("pagina", "notes/x.md"),
        ("página", "notes/x.md"),
        // The accent typed as a mark of its own, as macOS file names have it.
        ("pa\u{301}gina", "notes/x.md"),
        ("historic", "notes/linha.md"),
        ("HISTÓRICA", "notes/linha.md"),
        // Both halves of a hyphenated title, and any order.
        ("contagem-men", "runbooks/contagem.md"),
        ("men contagem", "runbooks/contagem.md"),
        ("runbooks/cont", "runbooks/contagem.md"),
        ("trocar-fornecedor.md", "decisions/trocar-fornecedor.md"),
        // One word in the project's name, the other in the title.
        ("estoque cont", "runbooks/contagem.md"),
        ("e2e-ws estoque deposito", "runbooks/contagem.md"),
    ] {
        assert_eq!(f.page_paths(text).await, [expected], "{text}");
    }
    for text in [
        // Inside a word, not at its start.
        "emeada",
        "ontagem",
        "stoque",
        // One word that is nowhere drops the page the others find.
        "contagem inexistente",
        "estoque contx",
        // The words of two different pages.
        "seme contagem",
    ] {
        assert_eq!(
            f.find(text, 50, None).await,
            NameMatches::default(),
            "{text}"
        );
    }
}

#[tokio::test]
async fn a_title_with_separate_accent_marks_is_found_without_them() {
    let f = Fixture::new();
    f.page(("w", "p"), "notes/a.md", "Histo\u{301}rico de vendas", 1)
        .await;
    for text in ["historico", "histórico", "hist"] {
        assert_eq!(f.page_paths(text).await, ["notes/a.md"], "{text}");
    }
    assert!(f.page_paths("rico").await.is_empty());
}

/// Nothing typed is search syntax: operators are words, and signs only
/// separate them.
#[tokio::test]
async fn search_syntax_is_ordinary_text() {
    let f = Fixture::new();
    let scope = ("ws", "proj");
    f.page(scope, "a/1.md", "Orçamento", 1).await;
    f.page(scope, "a/2.md", "Notas fiscais", 2).await;
    f.page(scope, "a/3.md", "Nearshore", 3).await;
    f.page(scope, "a/4.md", "Plano title", 4).await;
    for (text, expected) in [
        ("or", "a/1.md"),
        ("OR", "a/1.md"),
        ("not", "a/2.md"),
        ("NOT", "a/2.md"),
        ("near", "a/3.md"),
        ("NEAR(", "a/3.md"),
        ("\"notas", "a/2.md"),
        ("\"notas fiscais\"", "a/2.md"),
        ("(orca)", "a/1.md"),
        (")orca(", "a/1.md"),
        ("title:plano", "a/4.md"),
        ("orca*", "a/1.md"),
        ("*orca", "a/1.md"),
        ("^orca'; --", "a/1.md"),
    ] {
        assert_eq!(f.page_paths(text).await, [expected], "{text}");
    }
    // `OR` does not join two searches, nor `NOT` exclude, nor `*` match all.
    for text in ["orca OR fiscais", "orca NOT fiscais", "body:orca", "%", "_"] {
        let found = match NameQuery::parse(text) {
            Some(_) => f.page_paths(text).await,
            None => Vec::new(),
        };
        assert!(found.is_empty(), "{text}: {found:?}");
    }
}

#[test]
fn text_without_a_letter_or_a_number_is_no_query() {
    for text in [
        "", "   ", "\"", "()", ":", "*", "-_/.", "\0", "\u{301}", "🙂",
    ] {
        assert!(NameQuery::parse(text).is_none(), "{text:?}");
    }
    for text in ["a", "7", "*a*", "日", "ع"] {
        assert!(NameQuery::parse(text).is_some(), "{text:?}");
    }
}

/// The full-text search reads the first 4096 bytes and drops the rest.
#[tokio::test]
async fn text_past_the_search_limit_is_dropped() {
    let f = examples().await;
    let filler = |spaces: usize| format!("seme{}inexistente", " ".repeat(spaces));
    assert_eq!(f.page_paths(&filler(4092)).await, ["notes/x.md"]);
    assert!(f.page_paths(&filler(4091)).await.is_empty());
    // Cut in the middle of a character, the last word is still a word.
    assert_eq!(
        f.page_paths(&format!("{}é", "seme ".repeat(819))).await,
        ["notes/x.md"]
    );
}

#[tokio::test]
async fn the_text_of_a_page_is_never_searched() {
    let f = Fixture::new();
    f.write(("w", "p"), "notes/a.md", "Título", "segredo no corpo", None)
        .await;
    assert!(f.page_paths("segredo").await.is_empty());
    assert!(f.page_paths("titulo corpo").await.is_empty());
    assert_eq!(f.page_paths("titulo").await, ["notes/a.md"]);
}

#[tokio::test]
async fn only_the_current_unexpired_version_is_found() {
    let f = Fixture::new();
    let scope = ("w", "p");
    f.write(scope, "notes/a.md", "Nome antigo", "um", None)
        .await;
    f.write(scope, "notes/a.md", "Nome novo", "dois", None)
        .await;
    let hour = jiff::SignedDuration::from_hours(1);
    let now = jiff::Timestamp::now();
    f.write(scope, "notes/past.md", "Vencida", "x", Some(now - hour))
        .await;
    f.write(
        scope,
        "notes/next.md",
        "Vence depois",
        "x",
        Some(now + hour),
    )
    .await;
    assert!(f.page_paths("antigo").await.is_empty());
    let found = f.find("nome", 50, None).await;
    assert_eq!(found.pages.len(), 1);
    assert_eq!(found.pages[0].title, "Nome novo");
    assert_eq!(f.page_paths("venc").await, ["notes/next.md"]);

    // An expired page is not activity of its project either.
    f.page(("w", "older"), "a.md", "A", 1).await;
    f.write(("w", "gone"), "b.md", "B", "x", Some(now - hour))
        .await;
    f.page(("w", "newer"), "c.md", "C", 2).await;
    assert_eq!(
        f.project_names("w").await[1..],
        ["w/newer", "w/older", "w/gone"]
    );
}

#[tokio::test]
async fn pages_come_by_group_then_sessions_last_then_the_newest() {
    let f = Fixture::new();
    let (cont, other) = (("w", "contabil"), ("w", "p"));
    // The best groups are the oldest, so that recency alone gives another order.
    f.page(other, "a/start.md", "Contagem mensal", 1).await;
    f.page(other, "a/start-new.md", "Contagem mensal", 2).await;
    f.page(other, "sessions/start.md", "Contagem mensal", 90)
        .await;
    f.page(other, "a/title.md", "Mensal: contagem", 11).await;
    f.page(other, "a/title-new.md", "Mensal: contagem", 12)
        .await;
    f.page(other, "sessions/title.md", "Mensal: contagem", 91)
        .await;
    f.page(other, "contagem/path.md", "Fecho mensal", 21).await;
    f.page(other, "contagem/path-new.md", "Fecho mensal", 22)
        .await;
    f.page(other, "sessions/contagem.md", "Fecho mensal", 92)
        .await;
    f.page(cont, "a/scope.md", "Mensal", 31).await;
    f.page(cont, "a/scope-new.md", "Mensal", 32).await;
    f.page(cont, "sessions/scope.md", "Mensal", 93).await;

    let expected = [
        "a/start-new.md",
        "a/start.md",
        "sessions/start.md",
        "a/title-new.md",
        "a/title.md",
        "sessions/title.md",
        "contagem/path-new.md",
        "contagem/path.md",
        "sessions/contagem.md",
        "a/scope-new.md",
        "a/scope.md",
        "sessions/scope.md",
    ];
    // "contagem mens" is the start of the first titles only as typed.
    let mut found = f.page_paths("contagem mens").await;
    assert_eq!(found, expected[..9], "the project has no word \"contagem\"");
    found = f.page_paths("cont mens").await;
    // Not the start of any title, so the first two groups become one.
    assert_eq!(
        found,
        [
            "a/title-new.md",
            "a/title.md",
            "a/start-new.md",
            "a/start.md",
            "sessions/title.md",
            "sessions/start.md",
            "contagem/path-new.md",
            "contagem/path.md",
            "sessions/contagem.md",
            "a/scope-new.md",
            "a/scope.md",
            "sessions/scope.md",
        ]
    );
    // Any cut keeps the best ones, in the same order.
    for limit in 1..=found.len() {
        let cut = f.find("cont mens", limit, None).await;
        assert_eq!(paths(&cut), found[..limit], "limit {limit}");
    }
}

#[tokio::test]
async fn projects_match_by_their_own_name_and_the_workspace() {
    let f = Fixture::new();
    f.page(("casa", "loja-estoque"), "a.md", "A", 40).await;
    f.page(("casa", "estoque"), "b.md", "B", 10).await;
    f.page(("casa", "estoque-antigo"), "c.md", "C", 20).await;
    f.page(("estoque", "outro"), "d.md", "D", 30).await;
    f.project("casa", "vazio").await;

    // The name starts with the text, then the others; the most active first.
    assert_eq!(
        f.project_names("estoque").await,
        [
            "casa/estoque-antigo",
            "casa/estoque",
            "casa/loja-estoque",
            "estoque/outro",
        ]
    );
    assert_eq!(f.project_names("casa est").await.len(), 3);
    assert_eq!(f.project_names("vaz").await, ["casa/vazio"]);
    // A page of the project does not make it match.
    assert!(f.project_names("casa b md").await.is_empty());
    assert_eq!(projects(&f.find("estoque", 2, None).await).len(), 2);

    // Activity is also a session, not only a page.
    let ws = f
        .store
        .writer
        .get_or_create_workspace("casa")
        .await
        .unwrap();
    let project = f.project("casa", "estoque").await;
    f.store
        .writer
        .begin_session(ai_memory_core::NewSession {
            occurred_at: None,
            id: ai_memory_core::SessionId::new(),
            workspace_id: ws,
            project_id: project,
            agent_kind: ai_memory_core::AgentKind::Codex,
            actor_user: None,
            cwd: None,
            origin: Default::default(),
            lineage: None,
        })
        .await
        .unwrap();
    assert_eq!(f.project_names("estoque").await[0], "casa/estoque");
}

/// A project the viewer may not read leaves no trace: not its name, not a
/// page, not a place taken in the limit.
#[tokio::test]
async fn only_what_the_viewer_may_read_is_found() {
    let f = Fixture::new();
    f.store
        .writer
        .set_new_project_mode(AccessMode::Restricted)
        .await
        .unwrap();
    let hidden = f.project("default", "cliente-oculto").await;
    let granted = f.project("default", "cliente-meu").await;
    let (alice, bob) = (f.user("alice").await, f.user("bob").await);
    f.store
        .writer
        .grant_memory(alice, granted, GrantLevel::Read, None)
        .await
        .unwrap();
    ai_memory_store::create_global_scope(&f.store.writer)
        .await
        .unwrap();
    let private = ai_memory_core::profile::user_profile_project(bob);
    let ws = f
        .store
        .writer
        .get_or_create_workspace("default")
        .await
        .unwrap();
    ai_memory_store::create_profile_scope(
        &f.store.reader,
        &f.store.writer,
        ai_memory_core::profile::EffectiveProfileShare::User,
        ws,
        Some(bob),
    )
    .await
    .unwrap();

    // The hidden pages are the best and the newest: filtered after the cut,
    // they would push out the readable ones.
    for n in 0..10 {
        let path = format!("tarifa/{n}.md");
        f.page(("default", "cliente-oculto"), &path, "Tarifa", 100 + n)
            .await;
    }
    f.page(("default", "cliente-meu"), "notes/minha.md", "A tarifa", 1)
        .await;
    f.page(("default", "_global"), "prefs/geral.md", "A tarifa", 2)
        .await;
    f.page(("default", &private), "profile/bob.md", "Tarifa", 3)
        .await;

    let seen = |viewer| {
        let f = &f;
        async move {
            let pages = f.find("tarifa", 2, viewer).await;
            // The project's own name finds neither it nor its pages.
            let by_name = f.find("cliente", 50, viewer).await;
            (paths(&pages), projects(&by_name), by_name.pages.len())
        }
    };
    let own = |names: &[&str]| names.iter().map(|n| (*n).to_owned()).collect::<Vec<_>>();
    assert_eq!(
        seen(Some(alice)).await,
        (
            own(&["prefs/geral.md", "notes/minha.md"]),
            own(&["default/cliente-meu"]),
            1
        )
    );
    assert_eq!(
        seen(Some(bob)).await,
        (own(&["profile/bob.md", "prefs/geral.md"]), own(&[]), 0)
    );
    assert_eq!(
        seen(None).await,
        (
            own(&["tarifa/9.md", "tarifa/8.md"]),
            own(&["default/cliente-oculto", "default/cliente-meu"]),
            11
        )
    );
    assert!(
        projects(&f.find("profile", 50, Some(alice)).await).is_empty(),
        "another person's profile is private"
    );

    // Access follows the grant.
    let writer = &f.store.writer;
    writer
        .grant_memory(bob, hidden, GrantLevel::Read, None)
        .await
        .unwrap();
    assert_eq!(seen(Some(bob)).await.0, ["tarifa/9.md", "tarifa/8.md"]);
    writer.revoke_memory(alice, granted, None).await.unwrap();
    assert_eq!(
        seen(Some(alice)).await,
        (own(&["prefs/geral.md"]), own(&[]), 0)
    );
}

/// Words typed with no space between them are found after everything found
/// word by word, by the title, the path, the project or the workspace.
#[tokio::test]
async fn words_typed_together_are_found_after_the_rest() {
    let f = Fixture::new();
    let scope = ("casa", "loja-estoque");
    f.page(scope, "a.md", "Ligação entre projetos", 9).await;
    f.page(scope, "b.md", "O antigo ligaproje", 1).await;
    f.page(scope, "liga/projeto.md", "Outro nome", 8).await;
    f.page(scope, "c.md", "Alvo da ligação", 7).await;
    assert_eq!(
        f.page_paths("ligaproje").await,
        ["b.md", "a.md", "liga/projeto.md"]
    );
    // Beside a word that is found by itself.
    assert_eq!(f.page_paths("ligaproje entre").await, ["a.md"]);
    assert!(f.page_paths("ligaproje nada").await.is_empty());

    // A project is found too, after the ones found word by word.
    f.page(("casa", "nova-lojaest"), "d.md", "D", 1).await;
    assert_eq!(
        f.project_names("lojaest").await,
        ["casa/nova-lojaest", "casa/loja-estoque"]
    );
    // So are the pages of those projects, even an older one.
    assert_eq!(
        f.page_paths("lojaest").await,
        ["d.md", "a.md", "liga/projeto.md", "c.md", "b.md"]
    );
    // The workspace alone is enough to find a project.
    f.project("central-tecnologia", "painel").await;
    assert_eq!(
        f.project_names("centraltec").await,
        ["central-tecnologia/painel"]
    );
    assert_eq!(f.page_paths("lojaestoq alvo").await, ["c.md"]);
    // Not across the names of the project and the page.
    assert!(f.page_paths("lojaligacao").await.is_empty());
}

/// Only what is under `sessions/` is a session page.
#[tokio::test]
async fn a_folder_called_sessions_elsewhere_is_not_a_session() {
    let f = Fixture::new();
    f.page(("w", "p"), "notes/sessions/a.md", "Plano", 1).await;
    f.page(("w", "p"), "sessions/b.md", "Plano", 2).await;
    assert_eq!(
        f.page_paths("plano").await,
        ["notes/sessions/a.md", "sessions/b.md"]
    );
}

/// Text without spaces between words is one word, found by its start.
#[tokio::test]
async fn other_scripts_are_found_by_the_start_of_a_run() {
    let f = Fixture::new();
    f.page(("w", "p"), "a/ja.md", "東京タワーの記録 がく", 1)
        .await;
    f.page(("w", "p"), "a/ar.md", "سجل المبيعات", 2).await;
    f.page(("w", "p"), "a/el.md", "Οδος", 3).await;
    for (text, expected) in [
        ("東京", "a/ja.md"),
        ("がく", "a/ja.md"),
        ("سجل", "a/ar.md"),
        ("المبي", "a/ar.md"),
        // The Greek sigma of a word's end is the same letter.
        ("οδοσ", "a/el.md"),
        ("ΟΔΟΣ", "a/el.md"),
    ] {
        assert_eq!(f.page_paths(text).await, [expected], "{text}");
    }
    // In the middle of a run; another voicing; without the Arabic article.
    for text in ["タワー", "かく", "مبيعات"] {
        assert!(f.page_paths(text).await.is_empty(), "{text}");
    }
}
