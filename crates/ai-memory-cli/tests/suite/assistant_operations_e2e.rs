//! Two projects that answer to one name become one, through the shipped
//! binary: the model is told which they are, proposes the merge by id, and the
//! card runs on the route the catalog of the same server gives.

/// Spawns a server: seconds, not milliseconds, so the slow tier.
mod slow {
    use ai_memory_core::repository_identity::{IdentitySource, IdentityStyle, RepositoryIdentity};
    use ai_memory_store::Store;
    use axum::Router;
    use axum::body::Body;
    use axum::http::Request;
    use serde_json::{Value, json};

    use crate::e2e_support::{hermetic, start_serve};

    /// What the scripted model decides, from what it was sent and nothing else.
    fn decide(asked: &Value) -> Value {
        let step = |tool: &str, args: Value| {
            json!({
                "kind": "tool", "tool": tool, "args": args, "missing": [],
                "asks_for_change": true, "citations": [],
            })
        };
        let merge = |from: &str, into: &str| {
            let params = json!({"from": from, "into": into});
            let args = json!({"operation": "merge_project", "params": params, "summary": "one"});
            step("propose_operation", args)
        };
        let messages = asked["messages"].as_array().unwrap();
        let said = |mark: &str| {
            messages
                .iter()
                .filter_map(|message| message["content"].as_str())
                .rfind(|text| text.contains("tool=\"propose_operation\"") && text.contains(mark))
        };
        // Which one stays: the first of the two is the first made.
        let is = |text: &Value| {
            text.as_str()
                .is_some_and(|one| one.contains("tool=\"projects\""))
        };
        if messages.iter().any(|message| is(&message["content"])) {
            return json!({"stays": "first"});
        }
        if said("status=\"ok\"").is_some() {
            return json!({
                "kind": "answer", "missing": [], "asks_for_change": true, "citations": [],
            });
        }
        let Some(told) = said("status=\"ambiguous\"") else {
            return merge("api", "api");
        };
        let mut found: Vec<Value> = told
            .lines()
            .filter(|line| line.starts_with('{'))
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        found.sort_by_key(|one| one["name"].to_string());
        assert_eq!(found.len(), 2, "{told}");
        merge(
            found[1]["id"].as_str().unwrap(),
            found[0]["id"].as_str().unwrap(),
        )
    }

    #[tokio::test]
    async fn two_projects_with_one_name_become_one() {
        let router = Router::new().fallback(|req: Request<Body>| async move {
            let body = axum::body::to_bytes(req.into_body(), usize::MAX)
                .await
                .unwrap();
            let asked: Value = serde_json::from_slice(&body).unwrap();
            let content = decide(&asked).to_string();
            axum::Json(json!({
                "model": "m",
                "choices": [{"message": {"role": "assistant", "content": content}}],
            }))
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream = format!("http://{}/v1", listener.local_addr().unwrap());
        let model = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let data = root.join("data");
        {
            let store = Store::open(&data).unwrap();
            let writer = &store.writer;
            let ws = writer.get_or_create_workspace("default").await.unwrap();
            for owner in ["acme", "beta"] {
                let identity = RepositoryIdentity {
                    identity: format!("github.com/{owner}/api"),
                    source: IdentitySource::GitRemote,
                };
                let style = IdentityStyle::Path;
                writer
                    .resolve_project_by_identity(ws, identity, style, "api", None, None, None)
                    .await
                    .unwrap();
            }
        }
        let client = reqwest::Client::new();
        let (_server, base) = start_serve(&client, &root.join("serve.log"), |port| {
            let mut cmd = hermetic(env!("CARGO_BIN_EXE_ai-memory"));
            cmd.env("HOME", root)
                .env("USERPROFILE", root)
                .env("AI_MEMORY_HOME", root)
                .env("AI_MEMORY_DATA_DIR", &data)
                .env("AI_MEMORY_EMBEDDING_PROVIDER", "none")
                .env("AI_MEMORY_BACKFILL_ON_START", "false")
                .env("AI_MEMORY_AUTO_IMPROVE__SCHEDULER__ENABLED", "false")
                .env("AI_MEMORY_LLM_PROVIDER", "openai-compat")
                .env("AI_MEMORY_LLM_MODEL", "m")
                .env("AI_MEMORY_LLM_BASE_URL", &upstream)
                .current_dir(root)
                .args(["serve", "--transport", "http", "--enable-web", "--bind"])
                .arg(format!("127.0.0.1:{port}"))
                .arg("--no-watcher");
            cmd
        })
        .await;
        let post = async |path: &str, body: &Value| {
            let sent = client.post(format!("{base}{path}")).json(body).send();
            let answered = sent.await.unwrap();
            let status = answered.status().as_u16();
            (status, answered.text().await.unwrap())
        };
        let get = async |path: &str| -> Value {
            let sent = client.get(format!("{base}{path}")).send();
            sent.await.unwrap().json().await.unwrap()
        };
        let projects = async || -> Vec<String> {
            let listed = get("/admin/projects").await;
            let listed = listed["projects"].as_array().or(listed.as_array()).cloned();
            let names = listed.unwrap().into_iter();
            let mut names: Vec<String> = names
                .map(|one| one["project_name"].as_str().unwrap().to_owned())
                .filter(|name| name.ends_with("api"))
                .collect();
            names.sort();
            names
        };
        // A page for each, so the counts have something to count.
        for (project, path) in [("acme-api", "notes/a.md"), ("beta-api", "notes/b.md")] {
            let page = json!({
                "workspace": "default", "project": project, "path": path, "body": "text",
            });
            let (status, said) = post("/admin/write-page", &page).await;
            assert_eq!(status, 200, "{said}");
        }
        assert_eq!(projects().await, ["acme-api", "beta-api"]);

        let question =
            json!({"messages": [{"role": "user", "text": "why two projects api? join them"}]});
        let (status, events) = post("/api/v1/assistant/turn", &question).await;
        assert_eq!(status, 200, "{events}");
        let cards: Vec<Value> = events
            .split("\n\n")
            .filter(|event| event.contains("event: proposal"))
            .filter_map(|event| event.lines().find_map(|line| line.strip_prefix("data: ")))
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        assert_eq!(cards.len(), 1, "{events}");
        let card = &cards[0];
        assert_eq!(card["target"]["from"], "beta-api");
        assert_eq!(card["target"]["into"], "acme-api");
        assert_eq!(projects().await.len(), 2, "the turn runs nothing");

        let catalog = get("/api/v1/assistant/operations").await;
        let entry = catalog["operations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == card["operation"])
            .unwrap();
        assert_eq!(entry["method"], "POST");
        let path = entry["path"].as_str().unwrap();
        let mut preview = card["body"].clone();
        for (field, value) in entry["preview"].as_object().unwrap() {
            preview[field] = value.clone();
        }
        let (status, counted) = post(path, &preview).await;
        assert_eq!(status, 200, "{counted}");
        let counted: Value = serde_json::from_str(&counted).unwrap();
        assert_eq!(counted["dry_run"], true);
        assert_eq!(counted["page_versions"], 1);
        assert_eq!(counted["page_conflicts"], 0);
        assert_eq!(projects().await.len(), 2, "the preview merges nothing");

        let (status, merged) = post(path, &card["body"]).await;
        assert_eq!(status, 200, "{merged}");
        assert_eq!(projects().await, ["acme-api"]);
        model.abort();
    }
}
