//! An image in a question through the shipped binary: the setting arrives from
//! the environment, the body crosses the real HTTP layers, and the provider
//! gets the picture.

/// Spawns servers: seconds, not milliseconds, so the slow tier.
mod slow {
    use std::path::Path;
    use std::process::Command;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::body::{Body, Bytes};
    use axum::http::Request;
    use serde_json::{Value, json};

    use crate::e2e_support::{hermetic, start_serve};

    /// A white PNG of one pixel, in base64.
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==";

    fn serve(root: &Path, port: u16) -> Command {
        let mut cmd = hermetic(env!("CARGO_BIN_EXE_ai-memory"));
        cmd.env("HOME", root)
            .env("USERPROFILE", root)
            .env("AI_MEMORY_HOME", root)
            .env("AI_MEMORY_DATA_DIR", root.join("data"))
            .env("AI_MEMORY_EMBEDDING_PROVIDER", "none")
            .env("AI_MEMORY_BACKFILL_ON_START", "false")
            .env("AI_MEMORY_AUTO_IMPROVE__SCHEDULER__ENABLED", "false")
            .current_dir(root)
            .args(["serve", "--transport", "http", "--enable-web", "--bind"])
            .arg(format!("127.0.0.1:{port}"))
            .arg("--no-watcher");
        cmd
    }

    async fn status(client: &reqwest::Client, base: &str) -> Value {
        let url = format!("{base}/api/v1/assistant/status");
        client.get(url).send().await.unwrap().json().await.unwrap()
    }

    async fn ask(client: &reqwest::Client, base: &str) -> (u16, String) {
        let image = json!({"media_type": "image/png", "data": PNG});
        let message = json!({"role": "user", "text": "what is it?", "images": [image]});
        let response = client
            .post(format!("{base}/api/v1/assistant/turn"))
            .json(&json!({ "messages": [message] }))
            .send()
            .await
            .unwrap();
        (response.status().as_u16(), response.text().await.unwrap())
    }

    #[tokio::test]
    async fn the_setting_carries_an_image_to_the_provider() {
        let received: Arc<Mutex<Vec<Bytes>>> = Arc::default();
        let seen = Arc::clone(&received);
        let router = Router::new().fallback(move |req: Request<Body>| {
            let seen = Arc::clone(&seen);
            async move {
                let body = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap();
                seen.lock().unwrap().push(body);
                let step = json!({
                    "kind": "answer",
                    "missing": [],
                    "asks_for_change": false,
                    "only_about_images": true,
                    "citations": [],
                });
                axum::Json(json!({
                    "model": "m",
                    "choices": [{"message": {"role": "assistant", "content": step.to_string()}}],
                }))
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream = format!("http://{}/v1", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let client = reqwest::Client::new();
        for on in [true, false] {
            received.lock().unwrap().clear();
            let log = root.join(format!("serve-{on}.log"));
            let (_server, base) = start_serve(&client, &log, |port| {
                let mut cmd = serve(root, port);
                cmd.env("AI_MEMORY_LLM_PROVIDER", "openai-compat")
                    .env("AI_MEMORY_LLM_MODEL", "m")
                    .env("AI_MEMORY_LLM_BASE_URL", &upstream);
                if on {
                    cmd.env("AI_MEMORY_ASSISTANT_IMAGES", "true");
                }
                cmd
            })
            .await;
            let offered = status(&client, &base).await;
            assert_eq!(offered["available"], true, "{offered}");
            assert_eq!(offered.get("images").is_some(), on, "{offered}");
            let (code, text) = ask(&client, &base).await;
            let received = received.lock().unwrap().clone();
            if on {
                assert_eq!(code, 200, "{text}");
                let first: Value = serde_json::from_slice(&received[0]).unwrap();
                let sent = first["messages"].to_string();
                assert!(sent.contains(&format!("data:image/png;base64,{PNG}")));
            } else {
                assert_eq!(code, 400, "{text}");
                assert!(text.contains("images_unavailable"), "{text}");
                assert!(received.is_empty());
            }
            let log = std::fs::read_to_string(&log).unwrap();
            assert!(!log.contains(&PNG[40..60]), "{log}");
        }
        server.abort();
    }
}
