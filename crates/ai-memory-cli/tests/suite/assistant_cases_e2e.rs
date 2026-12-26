//! `[assistant_cases]` through the shipped binary: off it leaves nothing, on it
//! keeps a turn that fails, and neither the log nor a backup has what was asked. An
//! agent reads that case over MCP with the key of its person, and nobody else's.

/// Spawns servers: seconds, not milliseconds, so the slow tier.
mod slow {
    use std::path::Path;
    use std::process::Command;
    use std::time::Duration;

    use axum::Router;
    use axum::http::StatusCode;
    use serde_json::{Value, json};

    use crate::e2e_support::{hermetic, start_serve, start_serve_logging};

    const ASKED: &str = "where is the QUESTIONMARKER kept";

    fn serve(root: &Path, port: u16, upstream: &str) -> Command {
        let mut cmd = hermetic(env!("CARGO_BIN_EXE_ai-memory"));
        cmd.env("HOME", root)
            .env("USERPROFILE", root)
            .env("AI_MEMORY_HOME", root)
            .env("AI_MEMORY_DATA_DIR", root.join("data"))
            .env("AI_MEMORY_EMBEDDING_PROVIDER", "none")
            .env("AI_MEMORY_BACKFILL_ON_START", "false")
            .env("AI_MEMORY_AUTO_IMPROVE__SCHEDULER__ENABLED", "false")
            .env("AI_MEMORY_LLM_PROVIDER", "openai-compat")
            .env("AI_MEMORY_LLM_MODEL", "m")
            .env("AI_MEMORY_LLM_BASE_URL", upstream)
            .current_dir(root)
            .args(["serve", "--transport", "http", "--enable-web", "--bind"])
            .arg(format!("127.0.0.1:{port}"))
            .arg("--no-watcher");
        cmd
    }

    async fn get(client: &reqwest::Client, url: &str) -> (u16, Value) {
        let response = client.get(url).send().await.unwrap();
        (
            response.status().as_u16(),
            response.json().await.unwrap_or_default(),
        )
    }

    async fn ask(client: &reqwest::Client, base: &str) {
        let response = client
            .post(format!("{base}/api/v1/assistant/turn"))
            .json(&json!({"messages": [{"role": "user", "text": ASKED}]}))
            .send()
            .await
            .unwrap();
        let text = response.text().await.unwrap();
        assert!(text.contains("provider_error"), "{text}");
    }

    #[tokio::test]
    async fn the_setting_keeps_a_failed_turn_out_of_the_log_and_the_backup() {
        // A refusal that no retry waits for.
        let router = Router::new().fallback(|| async { StatusCode::BAD_REQUEST });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream = format!("http://{}/v1", listener.local_addr().unwrap());
        let provider = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let folder = root.join("data/cases");
        let client = reqwest::Client::new();

        let log = root.join("off.log");
        let (server, base) = start_serve(&client, &log, |port| serve(root, port, &upstream)).await;
        ask(&client, &base).await;
        let (status, body) = get(&client, &format!("{base}/api/v1/assistant/cases")).await;
        assert_eq!((status, &body["code"]), (503, &json!("disabled")));
        drop(server);
        assert!(!folder.exists());

        let log = root.join("on.log");
        let (server, base) = start_serve_logging(
            &client,
            &log,
            "ai_memory_web=trace,ai_memory_store=trace",
            |port| {
                let mut cmd = serve(root, port, &upstream);
                cmd.env("AI_MEMORY_ASSISTANT_CASES__ENABLED", "true");
                cmd
            },
        )
        .await;
        ask(&client, &base).await;
        let route = format!("{base}/api/v1/assistant/cases");
        let mut cases = Value::Null;
        for _ in 0..100 {
            cases = get(&client, &route).await.1["cases"].take();
            if cases[0].is_object() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(cases[0]["reasons"], json!(["error"]), "{cases}");
        let id = cases[0]["id"].as_str().unwrap();
        let (_, case) = get(&client, &format!("{route}/{id}")).await;
        assert_eq!(case["case"]["question"]["text"], ASKED);

        // The file cannot be written: a warning, and nothing of what was said.
        let holder = rusqlite::Connection::open(folder.join("assistant-cases.sqlite")).unwrap();
        holder.execute_batch("BEGIN EXCLUSIVE").unwrap();
        ask(&client, &base).await;
        let mut said = String::new();
        for _ in 0..200 {
            said = std::fs::read_to_string(&log).unwrap();
            if said.contains("assistant case could not be recorded") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            said.contains("assistant case could not be recorded"),
            "{said}"
        );
        holder.execute_batch("ROLLBACK").unwrap();
        assert!(!said.contains("QUESTIONMARKER"), "{said}");

        let archive = client
            .post(format!("{base}/admin/backup"))
            .send()
            .await
            .unwrap();
        assert_eq!(archive.status().as_u16(), 200);
        let bytes = archive.bytes().await.unwrap();
        let mut archive = tar::Archive::new(flate2::read::GzDecoder::new(&bytes[..]));
        let names: Vec<String> = archive
            .entries()
            .unwrap()
            .map(|entry| entry.unwrap().path().unwrap().display().to_string())
            .collect();
        assert!(names.iter().any(|name| name == "db/memory.sqlite"));
        assert!(
            !names.iter().any(|name| name.contains("cases")),
            "{names:?}"
        );

        // A file that is no database stops neither the server nor says "disabled".
        drop(server);
        std::fs::write(folder.join("assistant-cases.sqlite"), [b'x'; 4096]).unwrap();
        let log = root.join("broken.log");
        let (_server, base) = start_serve(&client, &log, |port| {
            let mut cmd = serve(root, port, &upstream);
            cmd.env("AI_MEMORY_ASSISTANT_CASES__ENABLED", "true");
            cmd
        })
        .await;
        ask(&client, &base).await;
        let (status, body) = get(&client, &format!("{base}/api/v1/assistant/cases")).await;
        assert_eq!((status, &body["code"]), (503, &json!("unavailable")));
        provider.abort();
    }

    const ROOT_KEY: &str = "root-key-of-the-cases-e2e";

    /// One MCP request of an agent that has `key`. Its answer.
    async fn mcp(
        client: &reqwest::Client,
        base: &str,
        key: &str,
        method: &str,
        params: Value,
    ) -> Value {
        let request = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
        let response = client
            .post(format!("{base}/mcp"))
            .bearer_auth(key)
            .header("accept", "application/json, text/event-stream")
            .json(&request)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), 200);
        response.json().await.unwrap()
    }

    /// What the tool of the cases answers to `arguments`.
    async fn cases(client: &reqwest::Client, base: &str, key: &str, arguments: Value) -> Value {
        let call = json!({"name": "memory_assistant_cases", "arguments": arguments});
        let mut answer = mcp(client, base, key, "tools/call", call).await;
        match answer["result"]["content"][0]["text"].as_str() {
            Some(text) => serde_json::from_str(text).unwrap(),
            None => answer["error"].take(),
        }
    }

    async fn admin(client: &reqwest::Client, url: String, body: Value) -> Value {
        let request = client.post(url).bearer_auth(ROOT_KEY).json(&body);
        let response = request.send().await.unwrap();
        let status = response.status();
        let text = response.text().await.unwrap();
        assert!(status.is_success(), "{status} {text}");
        serde_json::from_str(&text).unwrap()
    }

    #[tokio::test]
    async fn an_agent_reads_over_mcp_the_case_of_its_person_and_of_nobody_else() {
        // A refusal that no retry waits for.
        let router = Router::new().fallback(|| async { StatusCode::BAD_REQUEST });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream = format!("http://{}/v1", listener.local_addr().unwrap());
        let provider = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let client = reqwest::Client::new();
        let start = |port, enabled: &str| {
            let mut cmd = serve(root, port, &upstream);
            cmd.env("AI_MEMORY_AUTH_TOKEN", ROOT_KEY)
                .env("AI_MEMORY_AUTH__TOKEN_PEPPER", "pepper-of-the-cases-e2e")
                .env("AI_MEMORY_ASSISTANT_CASES__ENABLED", enabled);
            cmd
        };

        let log = root.join("off.log");
        let (server, base) = start_serve(&client, &log, |port| start(port, "false")).await;
        let list = mcp(&client, &base, ROOT_KEY, "tools/list", json!({})).await;
        assert!(list["result"]["tools"].is_array(), "{list}");
        assert!(!list.to_string().contains("memory_assistant_cases"));
        let refused = cases(&client, &base, ROOT_KEY, json!({})).await;
        assert_eq!(refused["data"]["code"], "disabled", "{refused}");
        drop(server);

        let log = root.join("on.log");
        let (_server, base) = start_serve(&client, &log, |port| start(port, "true")).await;
        let mut keys = Vec::new();
        for name in ["alice", "walt"] {
            let person = json!({"username": name});
            admin(&client, format!("{base}/admin/human-users"), person).await;
            let key = json!({"username": name, "label": "agent"});
            let key = admin(&client, format!("{base}/admin/api-credentials"), key).await;
            keys.push(key["token"].as_str().unwrap().to_owned());
        }
        let list = mcp(&client, &base, &keys[0], "tools/list", json!({})).await;
        assert!(list.to_string().contains("memory_assistant_cases"));

        let turn = json!({"messages": [{"role": "user", "text": ASKED}]});
        let turn = client
            .post(format!("{base}/api/v1/assistant/turn"))
            .bearer_auth(&keys[0])
            .json(&turn);
        let said = turn.send().await.unwrap().text().await.unwrap();
        assert!(said.contains("provider_error"), "{said}");
        let mut hers = Value::Null;
        for _ in 0..200 {
            hers = cases(&client, &base, &keys[0], json!({})).await;
            if hers["cases"][0].is_object() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(hers["cases"][0]["reasons"], json!(["error"]), "{hers}");
        assert!(hers["security_notice"].is_string());
        let id = &hers["cases"][0]["id"];
        let case = cases(&client, &base, &keys[0], json!({"id": id})).await;
        assert_eq!(case["case"]["question"]["text"], ASKED);
        assert!(case["security_notice"].is_string());

        // Somebody else has nothing, and an administrator has it.
        let his = cases(&client, &base, &keys[1], json!({})).await;
        assert_eq!(his["cases"], json!([]), "{his}");
        let other = json!({"id": id});
        let other = cases(&client, &base, &keys[1], other).await;
        let missing = json!({"id": "019b0000-0000-7000-8000-000000000000"});
        let missing = cases(&client, &base, &keys[1], missing).await;
        assert_eq!(other["message"], "case not found");
        assert_eq!(other, missing);
        let all = cases(&client, &base, ROOT_KEY, json!({"id": id})).await;
        assert_eq!(all["case"]["question"]["text"], ASKED);
        assert_eq!(all["analyzed_at"], Value::Null, "reading marked it");
        provider.abort();
    }
}
