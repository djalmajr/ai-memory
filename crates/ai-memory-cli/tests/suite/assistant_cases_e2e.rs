//! `[assistant_cases]` through the shipped binary: off it leaves nothing, on it
//! keeps a turn that fails, and neither the log nor a backup has what was asked.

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
}
