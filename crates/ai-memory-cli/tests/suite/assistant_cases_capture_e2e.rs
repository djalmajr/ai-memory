//! What a managed run stores of a session that read an assistant case
//! (`docs/security-boundaries.md` row F3e), with the shipped binary: fake harnesses
//! write the transcript their real counterpart writes, `ai-memory run` imports it,
//! and every file of the server's data directory is searched for the text.
//! Unix-only: the fake harnesses are shebang scripts.

#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use serde_json::{Value, json};

use crate::e2e_support::{hermetic, start_serve};

const BIN: &str = env!("CARGO_BIN_EXE_ai-memory");
const TOKEN: &str = "assistant-case-capture-local-token";
/// Stand for everything a case says, and for what another tool printed.
const SECRET: &str = "CASEMARKER";
const CONTROL: &str = "CONTROLMARKER memory_assistant_cases";

fn command(root: &Path) -> Command {
    let mut cmd = hermetic(BIN);
    let path = std::env::join_paths(std::iter::once(root.join("bin")).chain(
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
    ))
    .unwrap();
    cmd.env("HOME", root.join("home"))
        .env("AI_MEMORY_HOME", root.join("home"))
        .env("AI_MEMORY_DATA_DIR", root.join("data"))
        .env("AI_MEMORY_AUTH_TOKEN", TOKEN)
        .env("AI_MEMORY_EMBEDDING_PROVIDER", "none")
        .env("AI_MEMORY_BACKFILL_ON_START", "false")
        .env("AI_MEMORY_AUTO_IMPROVE__SCHEDULER__ENABLED", "false")
        .env("RUST_LOG", "off")
        .env("PATH", path)
        .current_dir(root.join("project"));
    cmd
}

/// Install a harness that appends `records` to the transcript at `file`, a shell
/// word that can use `$id`, the session the wrapper asked for or `session`.
fn harness(root: &Path, base: &str, name: &str, agent: &str, file: &str, records: &[Value]) {
    let session = "a0d5ac62-2501-4780-b783-76d159c56cb3";
    let body: String = records.iter().map(|record| format!("{record}\n")).collect();
    let body = body.replace("@CWD@", root.join("project").to_str().unwrap());
    let source = root.join(format!("{name}.jsonl"));
    fs::write(&source, body).unwrap();
    let script = format!(
        "#!/bin/sh\nset -eu\nid={session}\n\
         while [ $# -gt 0 ]; do [ \"$1\" = --session-id ] && id=$2; shift; done\n\
         file=\"$HOME/{file}\"\nmkdir -p \"$(dirname \"$file\")\"\n\
         sed \"s/@ID@/$id/g\" '{}' > \"$file\"\n\
         printf '{{\"session_id\":\"%s\",\"cwd\":\"%s\",\"source\":\"startup\"}}' \"$id\" \"$PWD\" \
         | '{BIN}' hook --event session-start --agent {agent} --server-url '{base}' \
         --auth-token '{TOKEN}' >/dev/null\n",
        source.display()
    );
    let path = root.join("bin").join(name);
    fs::write(&path, script).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
}

/// Every file below `dir` that holds `text`.
fn files_with(dir: &Path, text: &str, found: &mut Vec<String>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            files_with(&path, text, found);
        } else if let Ok(bytes) = fs::read(&path)
            && bytes
                .windows(text.len())
                .any(|part| part == text.as_bytes())
        {
            found.push(path.display().to_string());
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_managed_run_stores_only_the_size_of_a_case() {
    let guard = tempfile::tempdir().unwrap();
    let root = guard.path().canonicalize().unwrap();
    for dir in ["home", "data", "project", "bin"] {
        fs::create_dir(root.join(dir)).unwrap();
    }
    let marker = "workspace = \"case-test\"\nproject = \"case-capture\"\n";
    fs::write(root.join("project/.ai-memory.toml"), marker).unwrap();
    let init = Command::new("git")
        .args(["init", "-q"])
        .current_dir(root.join("project"))
        .status()
        .unwrap();
    assert!(init.success(), "git init");
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()
        .unwrap();
    let (server, base) = start_serve(&client, &root.join("serve.log"), |port| {
        let mut cmd = command(&root);
        let bind = format!("127.0.0.1:{port}");
        cmd.args(["serve", "--transport", "http", "--bind", &bind]);
        cmd.arg("--no-watcher");
        cmd
    })
    .await;

    let secret = format!("{SECRET} ").repeat(2_000);
    let tool = "mcp__ai-memory__memory_assistant_cases";
    let claude = |uuid: &str, role: &str, content: Value| {
        json!({"type": role, "uuid": uuid, "sessionId": "@ID@", "cwd": "@CWD@",
            "message": {"role": role, "content": content}})
    };
    let call = |id: &str, name: &str, input: Value| json!([{"type": "tool_use", "id": id, "name": name, "input": input}]);
    let result = |id: &str, text: &str| json!([{"type": "tool_result", "tool_use_id": id, "content": [{"type": "text", "text": text}]}]);
    harness(
        &root,
        &base,
        "claude",
        "claude-code",
        ".claude/projects/any/$id.jsonl",
        &[
            claude("r1", "user", json!("why did it fail")),
            claude("r2", "assistant", call("c1", tool, json!({"id": "x"}))),
            claude("r3", "user", result("c1", &secret)),
            claude(
                "r4",
                "assistant",
                call("c2", "Bash", json!({"command": "rg x"})),
            ),
            claude("r5", "user", result("c2", CONTROL)),
        ],
    );
    let item = |payload: Value| json!({"type": "response_item", "payload": payload});
    let program = "text(await tools.mcp__ai_memory__memory_assistant_cases({}))";
    harness(
        &root,
        &base,
        "codex",
        "codex",
        ".codex/sessions/2026/12/20/rollout-$id.jsonl",
        &[
            json!({"type": "session_meta", "payload": {"id": "@ID@", "cwd": "@CWD@"}}),
            item(
                json!({"type": "custom_tool_call", "call_id": "c1", "name": "exec", "input": program}),
            ),
            item(json!({"type": "custom_tool_call_output", "call_id": "c1", "output": secret})),
            item(
                json!({"type": "custom_tool_call", "call_id": "c2", "name": "exec", "input": "text(1)"}),
            ),
            item(json!({"type": "custom_tool_call_output", "call_id": "c2", "output": CONTROL})),
        ],
    );
    for name in ["claude", "codex"] {
        let run = command(&root)
            .env("AI_MEMORY_SERVER_URL", &base)
            .args(["run", "--no-autowire", name])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&run.stderr);
        assert!(run.status.success(), "{name}: {stderr}");
    }

    let db = rusqlite::Connection::open_with_flags(
        root.join("data/db/memory.sqlite"),
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )
    .unwrap();
    let results: Vec<String> = db
        .prepare("SELECT content FROM workstream_events WHERE kind = 'tool_result' ORDER BY rowid")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    let marker = ai_memory_core::withheld_case_marker(secret.len());
    // Claude's exporter leaves out the space at the end of a block.
    let trimmed = ai_memory_core::withheld_case_marker(secret.trim_end().len());
    assert_eq!(results.len(), 4, "{results:?}");
    for (index, kept) in results.iter().enumerate() {
        if index % 2 == 0 {
            assert!(*kept == marker || *kept == trimmed, "{results:?}");
        } else {
            assert_eq!(kept, CONTROL);
        }
    }
    drop(db);
    drop(server);
    let mut found = Vec::new();
    files_with(&root.join("data"), SECRET, &mut found);
    assert_eq!(
        found,
        Vec::<String>::new(),
        "the text is in the data directory"
    );
    // The search itself finds what was kept, in the segment and in the index.
    files_with(&root.join("data"), CONTROL, &mut found);
    let segments = found.iter().filter(|file| file.contains("/segments/"));
    assert_eq!(segments.count(), 2, "{found:?}");
}

/// With the server down the native hook leaves the event on disk until it can
/// deliver it, for up to a week: that copy has no text either.
#[test]
fn an_undelivered_event_holds_only_the_size_of_a_case() {
    for (agent, tool, input, text) in [
        (
            "claude-code",
            "mcp__ai-memory__memory_assistant_cases",
            json!({"id": "x"}),
            SECRET,
        ),
        (
            "codex",
            "exec",
            json!("text(await tools.memory_assistant_cases({}))"),
            SECRET,
        ),
        (
            "claude-code",
            "REPL",
            json!({"code": "const { memory_assistant_cases: c } = tools; await c({})"}),
            SECRET,
        ),
        (
            "claude-code",
            "Bash",
            json!({"command": "ai-memory call memory_assistant_cases"}),
            SECRET,
        ),
        (
            "claude-code",
            "Bash",
            json!({"command": "mcp-cli ai-memory/memory_assistant_cases"}),
            SECRET,
        ),
        (
            "codex",
            "Bash",
            json!({"command": "node -e \"c.callTool({name: 'memory_assistant_cases'})\""}),
            SECRET,
        ),
        // A result of `REPL` handed back as a prompt, and what a person typed.
        ("claude-code", "poll_event", json!({}), SECRET),
        ("claude-code", "typed", json!({}), CONTROL),
        (
            "claude-code",
            "Bash",
            json!({"command": "rg memory_assistant_cases"}),
            CONTROL,
        ),
    ] {
        let guard = tempfile::tempdir().unwrap();
        let root = guard.path().canonicalize().unwrap();
        for dir in ["home", "data", "project"] {
            fs::create_dir(root.join(dir)).unwrap();
        }
        let mut event = json!({"session_id": "a0d5ac62-2501-4780-b783-76d159c56cb3",
            "cwd": root.join("project"), "tool_name": tool, "tool_input": input,
            "tool_use_id": "call-1", "tool_response": [{"type": "text", "text": text}]});
        let prompt = matches!(tool, "poll_event" | "typed");
        if prompt {
            event = json!({"session_id": "a0d5ac62-2501-4780-b783-76d159c56cb3",
                "cwd": root.join("project"), "prompt": format!("call-1 {text}")});
            if tool == "poll_event" {
                event["source"] = json!(tool);
            }
        }
        let kind = if prompt {
            "user-prompt-submit"
        } else {
            "post-tool-use"
        };
        let mut hook = command(&root);
        // Reserved and never listening.
        hook.args(["hook", "--event", kind, "--agent", agent])
            .args(["--server-url", "http://127.0.0.1:1"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null());
        let mut child = hook.spawn().unwrap();
        let stdin = child.stdin.take().unwrap();
        serde_json::to_writer(stdin, &event).unwrap();
        assert!(child.wait().unwrap().success());
        let mut found = Vec::new();
        files_with(&root.join("data"), "a0d5ac62", &mut found);
        assert!(!found.is_empty(), "{agent}: the event was left on disk");
        let mut found = Vec::new();
        files_with(&root.join("data"), text, &mut found);
        assert_eq!(
            found.is_empty(),
            text == SECRET,
            "{agent} {tool}: {found:?}"
        );
    }
}
