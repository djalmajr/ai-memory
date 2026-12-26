//! "They are different projects", through the shipped binary: the notice, the
//! decision, a new start of the server, and the way back.

/// Spawns servers: seconds, not milliseconds, so the slow tier.
mod slow {
    use std::path::Path;
    use std::process::Command;

    use ai_memory_core::repository_identity::{IdentitySource, IdentityStyle, RepositoryIdentity};
    use ai_memory_store::Store;
    use serde_json::{Value, json};

    use crate::e2e_support::{hermetic, start_serve_logging};

    const NOTICES: &str = "/api/v1/assistant/notices";
    const ROUTE: &str = "/api/v1/assistant/notices/distinct-projects";

    fn command(root: &Path) -> Command {
        let mut cmd = hermetic(env!("CARGO_BIN_EXE_ai-memory"));
        cmd.env("HOME", root)
            .env("USERPROFILE", root)
            .env("AI_MEMORY_HOME", root)
            .env("AI_MEMORY_DATA_DIR", root.join("data"))
            .env("AI_MEMORY_EMBEDDING_PROVIDER", "none")
            .env("AI_MEMORY_BACKFILL_ON_START", "false")
            .env("AI_MEMORY_AUTO_IMPROVE__SCHEDULER__ENABLED", "false")
            .current_dir(root);
        cmd
    }

    fn serve(root: &Path, port: u16) -> Command {
        let mut cmd = command(root);
        cmd.args(["serve", "--transport", "http", "--enable-web", "--bind"])
            .arg(format!("127.0.0.1:{port}"))
            .arg("--no-watcher");
        cmd
    }

    async fn send(
        client: &reqwest::Client,
        method: reqwest::Method,
        url: String,
        body: &Value,
    ) -> (u16, Value) {
        let sent = client.request(method, url).json(body).send().await.unwrap();
        (
            sent.status().as_u16(),
            sent.json().await.unwrap_or_default(),
        )
    }

    async fn shared_names(client: &reqwest::Client, base: &str) -> Vec<Value> {
        let sent = client.get(format!("{base}{NOTICES}")).send().await.unwrap();
        assert_eq!(sent.status().as_u16(), 200);
        let body: Value = sent.json().await.unwrap();
        let notices = body["notices"].as_array().unwrap().iter();
        let names = notices.filter(|one| one["kind"] == "shared_project_name");
        names.cloned().collect()
    }

    /// Two projects that answer to the name `api`. The workspace and their ids.
    async fn two_repositories(data: &Path) -> Value {
        let store = Store::open(data).unwrap();
        let writer = &store.writer;
        let ws = writer.get_or_create_workspace("default").await.unwrap();
        let mut ids = Vec::new();
        for owner in ["acme", "beta"] {
            let identity = RepositoryIdentity {
                identity: format!("github.com/{owner}/api"),
                source: IdentitySource::GitRemote,
            };
            let style = IdentityStyle::Path;
            let made = writer
                .resolve_project_by_identity(ws, identity, style, "api", None, None, None)
                .await;
            ids.push(made.unwrap().0);
        }
        json!({"workspace_id": ws, "project_ids": ids})
    }

    #[tokio::test]
    async fn the_decision_outlives_the_server_and_can_be_taken_back() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let data = root.join("data");
        two_repositories(&data).await;
        let client = reqwest::Client::new();
        let start = async |name: &str| {
            let log = root.join(name);
            let extra = "ai_memory_store=warn";
            start_serve_logging(&client, &log, extra, |port| serve(root, port)).await
        };

        let (server, base) = start("first.log").await;
        let told = shared_names(&client, &base).await;
        assert_eq!(told.len(), 1, "{told:?}");
        let projects = client.get(format!("{base}/api/v1/projects")).send().await;
        let projects: Value = projects.unwrap().json().await.unwrap();
        let workspace = &projects[0]["workspace_id"];
        assert!(workspace.is_string(), "{projects}");
        let body = json!({
            "workspace_id": workspace, "project_ids": told[0]["params"]["project_ids"],
        });
        let url = |base: &str| format!("{base}{ROUTE}");
        let post = reqwest::Method::POST;
        let decided = send(&client, post.clone(), url(&base), &body).await;
        assert_eq!(decided, (200, json!({"changed": 1})));
        assert_eq!(shared_names(&client, &base).await, [] as [Value; 0]);
        drop(server);

        let log = root.join("second.log");
        let (server, base) = start("second.log").await;
        assert_eq!(shared_names(&client, &base).await, [] as [Value; 0]);
        let get = reqwest::Method::GET;
        let (_, listed) = send(&client, get, url(&base), &Value::Null).await;
        assert_eq!(listed["decisions"].as_array().unwrap().len(), 1);

        // Broken by hand: said once in the log, refused, and left as it is.
        let file = data.join("decisions/distinct-projects.json");
        let good = std::fs::read(&file).unwrap();
        std::fs::write(&file, b"{broken").unwrap();
        for _ in 0..3 {
            assert_eq!(shared_names(&client, &base).await.len(), 1);
        }
        let said = std::fs::read_to_string(&log).unwrap();
        let warned = said.matches("no decision about projects that share a name");
        assert_eq!(warned.count(), 1, "{said}");
        let (status, said) = send(&client, post, url(&base), &body).await;
        assert_eq!((status, &said["code"]), (503, &json!("unavailable")));
        assert_eq!(std::fs::read(&file).unwrap(), b"{broken");
        std::fs::write(&file, good).unwrap();
        assert_eq!(shared_names(&client, &base).await, [] as [Value; 0]);

        // The backup leaves the file out.
        let backup = client.post(format!("{base}/admin/backup")).send().await;
        let bytes = backup.unwrap().bytes().await.unwrap();
        let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(&bytes[..]));
        let names: Vec<String> = archive
            .entries()
            .unwrap()
            .map(|entry| entry.unwrap().path().unwrap().display().to_string())
            .collect();
        assert!(names.iter().any(|name| name == "db/memory.sqlite"));
        assert!(
            !names.iter().any(|name| name.contains("decisions")),
            "{names:?}"
        );

        let delete = reqwest::Method::DELETE;
        let undone = send(&client, delete, url(&base), &body).await;
        assert_eq!(undone, (200, json!({"changed": 1})));
        assert_eq!(shared_names(&client, &base).await.len(), 1);
        drop(server);
    }

    const ALLOWED: &str = "https://app.example.com";

    /// The status and the text of an answer to a page of `origin`.
    async fn from_page(
        request: reqwest::RequestBuilder,
        origin: &str,
        site: Option<&str>,
    ) -> (u16, String) {
        let mut request = request.header("origin", origin);
        if let Some(site) = site {
            request = request
                .header("sec-fetch-site", site)
                .header("sec-fetch-dest", "empty");
        }
        let answer = request.send().await.unwrap();
        (answer.status().as_u16(), answer.text().await.unwrap())
    }

    #[tokio::test]
    async fn a_page_of_another_origin_is_refused_as_it_is_on_admin() {
        const TOKEN: &str = "cross-origin-root-token";
        for token in [None, Some(TOKEN)] {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path();
            let body = two_repositories(&root.join("data")).await;
            let client = reqwest::Client::new();
            let log = root.join("serve.log");
            let (_server, base) =
                start_serve_logging(&client, &log, "ai_memory_web=info", |port| {
                    let mut cmd = serve(root, port);
                    cmd.args(["--cors-allow-origin", ALLOWED]);
                    if let Some(token) = token {
                        cmd.env("AI_MEMORY_AUTH_TOKEN", token);
                    }
                    cmd
                })
                .await;
            let ask = |method: &str, path: &str, body: &Value| {
                let method: reqwest::Method = method.parse().unwrap();
                let request = client.request(method, format!("{base}{path}")).json(body);
                match token {
                    Some(token) => request.bearer_auth(token),
                    None => request,
                }
            };
            let refused = (403, "browser request refused\n".to_owned());
            let changed = (200, r#"{"changed":1}"#.to_owned());
            let own = (base.as_str(), Some("same-origin"));
            let foreign = [
                (ALLOWED, Some("cross-site")),
                (ALLOWED, None),
                ("https://other.example", Some("cross-site")),
                ("https://other.example", None),
            ];
            // What `/admin/merge-project` itself answers where it has this guard.
            if token.is_none() {
                let ids = body["project_ids"].as_array().unwrap();
                let merge = json!({
                    "workspace": "default", "from_project_id": ids[0], "into_project_id": ids[1],
                });
                for (origin, site) in foreign {
                    let request = ask("POST", "/admin/merge-project", &merge);
                    assert_eq!(from_page(request, origin, site).await, refused);
                }
            }
            for (origin, site) in foreign {
                let decide = from_page(ask("POST", ROUTE, &body), origin, site).await;
                assert_eq!(decide, refused, "{origin} {site:?} {token:?}");
                let (status, _) = from_page(ask("GET", ROUTE, &body), origin, site).await;
                let (beside, _) = from_page(ask("GET", NOTICES, &body), origin, site).await;
                assert_eq!((status, beside), (200, 200), "{origin} {site:?}");
            }
            let mark = from_page(ask("POST", ROUTE, &body), own.0, own.1).await;
            assert_eq!(mark, changed);
            for (origin, site) in foreign {
                let undo = from_page(ask("DELETE", ROUTE, &body), origin, site).await;
                assert_eq!(undo, refused, "{origin} {site:?} {token:?}");
            }
            let undo = from_page(ask("DELETE", ROUTE, &body), own.0, own.1).await;
            assert_eq!(undo, changed);
            // What is not a browser says nothing of an origin.
            let answer = ask("POST", ROUTE, &body).send().await.unwrap();
            assert_eq!(answer.status().as_u16(), 200);

            let preflight = client
                .request(reqwest::Method::OPTIONS, format!("{base}{ROUTE}"))
                .header("origin", ALLOWED)
                .header("access-control-request-method", "DELETE");
            let preflight = preflight.send().await.unwrap();
            let methods = &preflight.headers()["access-control-allow-methods"];
            assert!(!methods.to_str().unwrap().contains("DELETE"), "{methods:?}");
        }
    }
}
