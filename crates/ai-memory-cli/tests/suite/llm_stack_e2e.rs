//! The provider stack `serve` mounts, through the shipped binary: one question
//! with an image crosses the scheduler, health, admission and fallback layers
//! and comes back streamed, whichever provider answers it.
//!
//! The primary and the reserve are local gateways that echo the credential
//! they received in their refusals, as real ones do, so a refusal that reached
//! a log line, an event or a status body would show the key.

/// Spawns servers: seconds, not milliseconds, so the slow tier.
mod slow {
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, StatusCode, header};
    use axum::response::{IntoResponse as _, Response};
    use serde_json::{Value, json};
    use tokio::io::AsyncWriteExt as _;

    use crate::e2e_support::{hermetic, start_serve_logging};

    /// A white PNG of one pixel, in base64.
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8/5+hHgAHggJ/PchI7wAAAABJRU5ErkJggg==";

    /// The streamed answer, one paragraph per piece. The turn holds a short
    /// opening back until it cannot be a tool call, so each one is long.
    fn paragraphs() -> [String; 3] {
        ["first", "second", "third"].map(|name| {
            format!(
                "{}\n\n",
                format!("The {name} pixel is white. ").repeat(20).trim_end()
            )
        })
    }

    #[derive(Clone, Copy)]
    enum Behavior {
        Answers,
        Refuses(StatusCode),
    }

    struct Call {
        authorization: String,
        body: Value,
    }

    struct Gateway {
        url: String,
        calls: Arc<Mutex<Vec<Call>>>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for Gateway {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    fn answer(body: &Value) -> Response {
        if body["stream"] == true {
            let piece = |text: &str| {
                format!(
                    "data: {}\n\n",
                    json!({"choices": [{"delta": {"content": text}}]})
                )
            };
            let mut events = paragraphs().map(|text| piece(&text)).to_vec();
            events.push("data: [DONE]\n\n".to_owned());
            // Apart in time, or the pieces would arrive as one.
            let (mut wire, reader) = tokio::io::duplex(1024);
            tokio::spawn(async move {
                for event in events {
                    if wire.write_all(event.as_bytes()).await.is_err() {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(300)).await;
                }
            });
            let body = Body::from_stream(tokio_util::io::ReaderStream::new(reader));
            return ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response();
        }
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
        .into_response()
    }

    async fn gateway(behavior: Behavior) -> Gateway {
        let calls: Arc<Mutex<Vec<Call>>> = Arc::default();
        let seen = Arc::clone(&calls);
        let router = Router::new().fallback(move |req: Request<Body>| {
            let seen = Arc::clone(&seen);
            async move {
                let authorization = req
                    .headers()
                    .get(header::AUTHORIZATION)
                    .and_then(|value| value.to_str().ok())
                    .unwrap_or_default()
                    .to_owned();
                let bytes = axum::body::to_bytes(req.into_body(), usize::MAX)
                    .await
                    .unwrap();
                let body: Value = serde_json::from_slice(&bytes).unwrap();
                let response = match behavior {
                    Behavior::Answers => answer(&body),
                    Behavior::Refuses(status) => (
                        status,
                        [(header::RETRY_AFTER, "1")],
                        axum::Json(json!({"error": {
                            // Refused before the model: safe to ask another
                            // provider at once. A bare 503 is replayed after
                            // a minute instead.
                            "type": "llm_unavailable",
                            "message": format!("refused credential {authorization}"),
                        }})),
                    )
                        .into_response(),
                };
                seen.lock().unwrap().push(Call {
                    authorization,
                    body,
                });
                response
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Gateway { url, calls, task }
    }

    fn primary_key() -> String {
        format!("sk-{}", "primary0canary".repeat(3))
    }

    fn reserve_key() -> String {
        format!("sk-{}", "reserve0canary".repeat(3))
    }

    /// Every `(event, data)` of an SSE body.
    fn events(sse: &str) -> Vec<(String, Value)> {
        sse.split("\n\n")
            .filter_map(|block| {
                let field = |name: &str| {
                    block
                        .lines()
                        .find_map(|line| line.strip_prefix(name))
                        .map(str::trim)
                };
                let data = field("data:").unwrap_or_default();
                Some((
                    field("event:")?.to_owned(),
                    serde_json::from_str(data).unwrap_or_default(),
                ))
            })
            .collect()
    }

    fn named<'a>(events: &'a [(String, Value)], name: &str) -> Vec<&'a Value> {
        events
            .iter()
            .filter(|(event, _)| event == name)
            .map(|(_, data)| data)
            .collect()
    }

    /// Whether any file under `root` holds `needle`.
    fn tree_holds(root: &Path, needle: &str) -> bool {
        std::fs::read_dir(root).unwrap().flatten().any(|entry| {
            let path = entry.path();
            if path.is_dir() {
                return tree_holds(&path, needle);
            }
            std::fs::read(&path)
                .unwrap_or_default()
                .windows(needle.len())
                .any(|window| window == needle.as_bytes())
        })
    }

    /// Ask one question with an image to a server started with `--config`,
    /// whose primary is `primary` and whose `[[llm_fallbacks]]` holds
    /// `reserve`. Returns the events of the turn.
    async fn ask(primary: &Gateway, reserve: Option<&Gateway>) -> Vec<(String, Value)> {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let data = root.join("data");
        let config = root.join("etc").join("server.toml");
        std::fs::create_dir_all(config.parent().unwrap()).unwrap();
        let mut text = format!(
            "llm_provider = \"openai-compat\"\nllm_model = \"m\"\nllm_base_url = {:?}\n\
             llm_max_concurrent = 2\nllm_interactive_max_in_flight = 1\n",
            primary.url
        );
        if let Some(reserve) = reserve {
            text.push_str(&format!(
                "[[llm_fallbacks]]\nprovider = \"openai-compat\"\nmodel = \"m\"\n\
                 base_url = {:?}\napi_key_env = \"RESERVE_KEY\"\n",
                reserve.url
            ));
        }
        std::fs::write(&config, text).unwrap();

        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(60))
            .build()
            .unwrap();
        let log = root.join("serve.log");
        let (server, base) = start_serve_logging(
            &client,
            &log,
            "info,ai_memory_llm=debug,ai_memory_web=debug",
            |port| {
                let mut cmd = hermetic(env!("CARGO_BIN_EXE_ai-memory"));
                cmd.env("HOME", root)
                    .env("USERPROFILE", root)
                    .env("AI_MEMORY_HOME", root)
                    .env("AI_MEMORY_DATA_DIR", &data)
                    .env("AI_MEMORY_EMBEDDING_PROVIDER", "none")
                    .env("AI_MEMORY_BACKFILL_ON_START", "false")
                    .env("AI_MEMORY_AUTO_IMPROVE__SCHEDULER__ENABLED", "false")
                    .env("AI_MEMORY_ASSISTANT_IMAGES", "true")
                    .env("LLM_API_KEY", primary_key())
                    .env("RESERVE_KEY", reserve_key())
                    .current_dir(root)
                    .arg("--config")
                    .arg(&config)
                    .args(["serve", "--transport", "http", "--enable-web", "--bind"])
                    .arg(format!("127.0.0.1:{port}"))
                    .arg("--no-watcher");
                cmd
            },
        )
        .await;

        let get = async |path: &str| {
            let response = client.get(format!("{base}{path}")).send().await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{path}");
            response.text().await.unwrap()
        };
        let offered: Value = serde_json::from_str(&get("/api/v1/assistant/status").await).unwrap();
        assert!(offered.get("images").is_some(), "{offered}");

        let message = json!({
            "role": "user",
            "text": "what is it?",
            "images": [{"media_type": "image/png", "data": PNG}],
        });
        let response = client
            .post(format!("{base}/api/v1/assistant/turn"))
            .json(&json!({ "messages": [message] }))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let sse = response.text().await.unwrap();

        // The health the failures left behind is what `status` shows.
        let shown = [
            ("the events", sse.clone()),
            ("/admin/status", get("/admin/status").await),
            ("/admin/metrics", get("/admin/metrics").await),
            (
                "the assistant status",
                get("/api/v1/assistant/status").await,
            ),
        ];
        drop(server);
        for key in [primary_key(), reserve_key()] {
            for (what, text) in &shown {
                assert!(!text.contains(&key), "{what} shows a provider key");
            }
            let log = std::fs::read_to_string(&log).unwrap();
            assert!(!log.contains(&key), "the log shows a provider key");
            assert!(
                !tree_holds(&data, &key),
                "the data dir holds a provider key"
            );
        }
        events(&sse)
    }

    /// The image reached `gateway` in a planning call and in a streamed one,
    /// each with the key of that gateway and no other.
    fn assert_carried_the_question(gateway: &Gateway, key: &str) {
        let calls = gateway.calls.lock().unwrap();
        assert!(calls.iter().any(|call| call.body["stream"] == true));
        assert!(calls.iter().any(|call| call.body["stream"] != true));
        for call in calls.iter() {
            assert_eq!(call.authorization, format!("Bearer {key}"));
            let sent = call.body["messages"].to_string();
            assert!(sent.contains(&format!("data:image/png;base64,{PNG}")));
        }
    }

    fn assert_streamed_answer(events: &[(String, Value)]) {
        let deltas = named(events, "delta");
        assert!(deltas.len() >= 2, "it arrives in pieces: {events:?}");
        let answers = named(events, "answer");
        assert_eq!(answers.len(), 1, "{events:?}");
        assert_eq!(answers[0]["text"], paragraphs().concat(), "{events:?}");
        assert!(named(events, "error").is_empty(), "{events:?}");
    }

    fn assert_failed_turn(events: &[(String, Value)]) {
        let errors = named(events, "error");
        assert_eq!(errors.len(), 1, "{events:?}");
        assert_eq!(errors[0]["code"], "provider_error", "{events:?}");
        assert!(named(events, "answer").is_empty(), "{events:?}");
        assert!(named(events, "delta").is_empty(), "{events:?}");
    }

    #[tokio::test]
    async fn an_image_question_streams_from_the_reserve_while_the_primary_is_out() {
        let primary = gateway(Behavior::Refuses(StatusCode::SERVICE_UNAVAILABLE)).await;
        let reserve = gateway(Behavior::Answers).await;
        assert_streamed_answer(&ask(&primary, Some(&reserve)).await);
        assert_carried_the_question(&reserve, &reserve_key());
        let refused = primary.calls.lock().unwrap();
        assert!(!refused.is_empty(), "the primary is asked first");
        for call in refused.iter() {
            assert_eq!(call.authorization, format!("Bearer {}", primary_key()));
        }
    }

    /// Control: a primary that answers leaves the reserve alone.
    #[tokio::test]
    async fn an_image_question_streams_from_a_healthy_primary_alone() {
        let primary = gateway(Behavior::Answers).await;
        let reserve = gateway(Behavior::Answers).await;
        assert_streamed_answer(&ask(&primary, Some(&reserve)).await);
        assert_carried_the_question(&primary, &primary_key());
        assert!(reserve.calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_question_fails_cleanly_with_the_primary_out_and_no_reserve() {
        let primary = gateway(Behavior::Refuses(StatusCode::SERVICE_UNAVAILABLE)).await;
        assert_failed_turn(&ask(&primary, None).await);
        assert!(!primary.calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_question_fails_cleanly_when_the_reserve_refuses_too() {
        let primary = gateway(Behavior::Refuses(StatusCode::SERVICE_UNAVAILABLE)).await;
        let reserve = gateway(Behavior::Refuses(StatusCode::UNAUTHORIZED)).await;
        assert_failed_turn(&ask(&primary, Some(&reserve)).await);
        assert!(!primary.calls.lock().unwrap().is_empty());
        assert!(!reserve.calls.lock().unwrap().is_empty());
    }
}
