//! Speech to text through the shipped binary: the settings arrive from the
//! environment and the file, the recording crosses the real HTTP layers, and
//! a server without the settings keeps the feature off.

/// Spawns servers: seconds, not milliseconds, so the slow tier.
mod slow {
    use std::path::Path;
    use std::process::Command;
    use std::sync::{Arc, Mutex};

    use axum::Router;
    use axum::body::{Body, Bytes};
    use axum::http::{Request, header};
    use serde_json::{Value, json};

    use crate::e2e_support::{hermetic, start_serve};

    const BIN: &str = env!("CARGO_BIN_EXE_ai-memory");
    const KEY: &str = "speech-key-canary";
    const MIB: usize = 1024 * 1024;

    /// `Authorization` and body of each request the speech service got.
    type Received = Arc<Mutex<Vec<(Option<String>, Bytes)>>>;

    fn serve(root: &Path, port: u16) -> Command {
        let mut cmd = hermetic(BIN);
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
        client
            .get(format!("{base}/api/v1/assistant/status"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap()
    }

    async fn transcribe(client: &reqwest::Client, base: &str, audio: Vec<u8>) -> (u16, Value) {
        let response = client
            .post(format!("{base}/api/v1/assistant/transcribe"))
            .header("content-type", "audio/ogg")
            .body(audio)
            .send()
            .await
            .unwrap();
        (response.status().as_u16(), response.json().await.unwrap())
    }

    fn recording(bytes: usize) -> Vec<u8> {
        let mut audio = b"OggS".to_vec();
        audio.resize(bytes, 0);
        audio
    }

    #[tokio::test]
    async fn a_configured_server_turns_a_recording_into_text() {
        let received = Received::default();
        let seen = Arc::clone(&received);
        let router = Router::new().fallback(move |req: Request<Body>| {
            let seen = Arc::clone(&seen);
            async move {
                let key = req
                    .headers()
                    .get(header::AUTHORIZATION)
                    .map(|value| value.to_str().unwrap().to_owned());
                let body = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap();
                seen.lock().unwrap().push((key, body));
                axum::Json(json!({ "text": "olá" }))
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let speech = format!("http://{}/v1", listener.local_addr().unwrap());
        let speech_server = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        std::fs::create_dir_all(root.join("data")).unwrap();
        std::fs::write(
            root.join("data").join("config.toml"),
            "transcription_model = \"from-the-file\"\ntranscription_max_seconds = 30\n",
        )
        .unwrap();
        let client = reqwest::Client::new();
        let (_server, base) = start_serve(&client, &root.join("serve.log"), |port| {
            let mut cmd = serve(root, port);
            cmd.env("AI_MEMORY_TRANSCRIPTION_BASE_URL", &speech)
                .env("AI_MEMORY_TRANSCRIPTION_API_KEY", KEY)
                .env("AI_MEMORY_TRANSCRIPTION_LANGUAGE", "pt")
                .env("AI_MEMORY_TRANSCRIPTION_MAX_BYTES", (12 * MIB).to_string());
            cmd
        })
        .await;
        assert_eq!(
            status(&client, &base).await["transcription"],
            json!({"available": true, "max_bytes": 12 * MIB, "max_seconds": 30})
        );

        // Above the 10 MiB default body limit of the other routes.
        let outcome = transcribe(&client, &base, recording(11 * MIB)).await;
        assert_eq!(outcome, (200, json!({ "text": "olá" })));
        {
            let received = received.lock().unwrap();
            assert_eq!(received.len(), 1);
            assert_eq!(received[0].0.as_deref(), Some("Bearer speech-key-canary"));
            let head = String::from_utf8_lossy(&received[0].1[..1024]);
            assert!(head.contains("from-the-file") && head.contains("\r\npt\r\n"));
            assert!(received[0].1.len() > 11 * MIB);
        }
        let log = std::fs::read_to_string(root.join("serve.log")).unwrap();
        assert!(!log.contains(KEY), "{log}");
        speech_server.abort();
    }

    #[tokio::test]
    async fn a_server_without_the_settings_keeps_it_off() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let client = reqwest::Client::new();
        let (_server, base) =
            start_serve(&client, &root.join("serve.log"), |port| serve(root, port)).await;
        assert_eq!(
            status(&client, &base).await["transcription"],
            json!({"available": false, "max_bytes": 0, "max_seconds": 0})
        );
        let (code, body) = transcribe(&client, &base, recording(64)).await;
        assert_eq!((code, &body["code"]), (503, &json!("not_configured")));
    }

    #[test]
    fn a_base_url_without_a_model_stops_the_server() {
        let tmp = tempfile::tempdir().unwrap();
        // Port 0 is never reached: the configuration refuses first.
        let output = serve(tmp.path(), 0)
            .env("AI_MEMORY_TRANSCRIPTION_BASE_URL", "http://127.0.0.1:9/v1")
            .env("AI_MEMORY_TRANSCRIPTION_API_KEY", KEY)
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("transcription_base_url is set but transcription_model is not"),
            "{stderr}"
        );
        assert!(!stderr.contains(KEY));
    }
}
