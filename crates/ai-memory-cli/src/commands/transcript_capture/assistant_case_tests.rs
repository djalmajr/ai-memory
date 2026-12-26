//! What an import keeps of a session that read an assistant case over MCP
//! (`docs/security-boundaries.md` row F3e): the native store of every managed
//! harness, read by its exporter and passed through the import's filter.

use std::path::{Path, PathBuf};

use ai_memory_core::{ASSISTANT_CASES_TOOL, NewWorkstreamEvent, WorkstreamEventKind};
use ai_memory_workstream::{ManagedHarness, export_transcript};
use rusqlite::{Connection, params};
use serde_json::{Value, json};

use super::*;

/// Stands for everything a case says.
const SECRET: &str = "CASEMARKER";
const UUID: &str = "019f3da9-7c5b-7d10-8000-000000000001";
/// What another tool printed, which talks about the tool.
const MENTION: &str = "src/a.rs: fn memory_assistant_cases() {} CONTROLMARKER";

const HARNESSES: [ManagedHarness; 17] = [
    ManagedHarness::Claude,
    ManagedHarness::Codex,
    ManagedHarness::OpenCode,
    ManagedHarness::OpenCode2,
    ManagedHarness::Pi,
    ManagedHarness::Crush,
    ManagedHarness::Omp,
    ManagedHarness::Kimi,
    ManagedHarness::CommandCode,
    ManagedHarness::Kiro,
    ManagedHarness::KiroV3,
    ManagedHarness::Grok,
    ManagedHarness::Antigravity,
    ManagedHarness::Copilot,
    ManagedHarness::Gemini,
    ManagedHarness::Qwen,
    ManagedHarness::Junie,
];

/// One call and what it returned. Each is a turn of its own.
struct Step {
    id: &'static str,
    name: String,
    args: Value,
    output: String,
    error: bool,
}

fn step(id: &'static str, name: &str, args: Value, output: &str) -> Step {
    Step {
        id,
        name: name.into(),
        args,
        output: output.into(),
        error: false,
    }
}

/// The name each harness gives a tool of the server `ai-memory`.
fn named(harness: ManagedHarness) -> String {
    let tool = ASSISTANT_CASES_TOOL;
    match harness {
        ManagedHarness::OpenCode | ManagedHarness::OpenCode2 | ManagedHarness::Grok => {
            format!("ai-memory_{tool}")
        }
        ManagedHarness::Crush | ManagedHarness::Gemini => format!("mcp_ai-memory_{tool}"),
        ManagedHarness::Copilot => format!("ai-memory-{tool}"),
        ManagedHarness::Kiro | ManagedHarness::KiroV3 => format!("@ai-memory/{tool}"),
        ManagedHarness::Pi | ManagedHarness::Omp | ManagedHarness::Junie => tool.into(),
        _ => format!("mcp__ai-memory__{tool}"),
    }
}

fn write(path: &Path, body: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, body).unwrap();
}

fn lines(path: &Path, records: &[Value]) {
    let body: String = records.iter().map(|record| format!("{record}\n")).collect();
    write(path, &body);
}

fn protobuf(field: u8, bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![field << 3 | 2];
    let mut len = bytes.len();
    while len >= 0x80 {
        out.push(u8::try_from(len & 0x7f).unwrap() | 0x80);
        len >>= 7;
    }
    out.push(u8::try_from(len).unwrap());
    out.extend(bytes);
    out
}

/// Write the native store of `harness` with these steps. The session's id and the
/// store's directory.
fn store(
    harness: ManagedHarness,
    home: &Path,
    cwd: &Path,
    steps: &[Step],
) -> (String, Option<PathBuf>) {
    let at = "2026-12-20T10:00:00Z";
    let half = |step: &Step| {
        // A result in pieces, where the format has them.
        let middle = step.output.floor_char_boundary(step.output.len() / 2);
        let (first, second) = step.output.split_at(middle);
        (first.to_owned(), second.to_owned())
    };
    let mut records = Vec::new();
    match harness {
        ManagedHarness::Claude => {
            for step in steps {
                let (first, second) = half(step);
                records.extend([
                    json!({"type":"user","message":{"role":"user","content":"go"}}),
                    json!({"type":"assistant","message":{"role":"assistant","content":[
                        {"type":"tool_use","id":step.id,"name":step.name,"input":step.args}]}}),
                    json!({"type":"user","toolUseResult":step.output,"message":{"role":"user","content":[
                        {"type":"tool_result","tool_use_id":step.id,"is_error":step.error,"content":[
                            {"type":"text","text":first},{"type":"text","text":second}]}]}}),
                ]);
            }
            for (index, record) in records.iter_mut().enumerate() {
                record["sessionId"] = json!(UUID);
                record["cwd"] = json!(cwd);
                record["uuid"] = json!(format!("r{index}"));
                record["timestamp"] = json!(at);
            }
            let bucket = home.join(".claude/projects/any");
            lines(&bucket.join(format!("{UUID}.jsonl")), &records);
        }
        ManagedHarness::Codex => {
            records.push(json!({"type":"session_meta","payload":{"id":UUID,"cwd":cwd}}));
            for step in steps {
                let (first, second) = half(step);
                let output =
                    json!([{"type":"input_text","text":first},{"type":"input_text","text":second}]);
                records.push(
                    json!({"type":"response_item","payload":{"type":"message","role":"user",
                    "content":[{"type":"input_text","text":"go"}]}}),
                );
                // Code Mode sends the program itself, not JSON.
                let (call, result) = match step.args.as_str() {
                    Some(code) => (
                        json!({"type":"custom_tool_call","call_id":step.id,"name":step.name,"input":code}),
                        json!({"type":"custom_tool_call_output","call_id":step.id,"output":output}),
                    ),
                    None => (
                        json!({"type":"function_call","call_id":step.id,"name":step.name,"arguments":step.args.to_string()}),
                        json!({"type":"function_call_output","call_id":step.id,"output":output}),
                    ),
                };
                records.push(json!({"type":"response_item","payload":call}));
                records.push(json!({"type":"response_item","payload":result}));
            }
            lines(
                &home.join(format!(".codex/sessions/2026/12/20/rollout-{UUID}.jsonl")),
                &records,
            );
        }
        ManagedHarness::Pi | ManagedHarness::Omp => {
            records.push(json!({"type":"session","version":3,"id":UUID,"cwd":cwd}));
            for (index, step) in steps.iter().enumerate() {
                let (first, second) = half(step);
                records.extend([
                    json!({"type":"message","id":format!("u{index}"),"message":{"role":"user","content":"go"}}),
                    json!({"type":"message","id":format!("c{index}"),"message":{"role":"assistant","content":[
                        {"type":"toolCall","id":step.id,"name":step.name,"arguments":step.args}]}}),
                    json!({"type":"message","id":format!("r{index}"),"message":{"role":"toolResult",
                        "toolCallId":step.id,"toolName":step.name,"isError":step.error,"content":[
                            {"type":"text","text":first},{"type":"text","text":second}]}}),
                ]);
            }
            let root = if harness == ManagedHarness::Pi {
                ".pi"
            } else {
                ".omp"
            };
            lines(
                &home.join(format!("{root}/agent/sessions/any/{UUID}.jsonl")),
                &records,
            );
        }
        ManagedHarness::Kimi => {
            for step in steps {
                let (first, second) = half(step);
                records.extend([
                    json!({"type":"context.append_message","message":{"role":"user","content":[{"type":"text","text":"go"}]}}),
                    json!({"type":"context.append_loop_event","event":{"type":"tool.call","toolCallId":step.id,"name":step.name,"args":step.args}}),
                    json!({"type":"context.append_loop_event","event":{"type":"tool.result","toolCallId":step.id,
                        "result":{"isError":step.error,"output":[{"type":"text","text":first},{"type":"text","text":second}]}}}),
                    // The older spelling of the same exchange.
                    json!({"type":"context.append_message","message":{"role":"assistant","content":[],"toolCalls":[
                        {"id":format!("old-{}", step.id),"function":{"name":step.name,"arguments":step.args.to_string()}}]}}),
                    json!({"type":"context.append_message","message":{"role":"tool","toolCallId":format!("old-{}", step.id),
                        "content":[{"type":"text","text":step.output}]}}),
                ]);
            }
            let session = home.join(".kimi-code/sessions/any/session_a");
            write(
                &session.join("state.json"),
                &json!({"id":"session_a","cwd":cwd}).to_string(),
            );
            lines(&session.join("agents/main/wire.jsonl"), &records);
            return ("session_a".into(), None);
        }
        ManagedHarness::CommandCode => {
            records.push(json!({"type":"session","version":3,"id":UUID,"timestamp":at,"cwd":cwd}));
            for (index, step) in steps.iter().enumerate() {
                let (first, second) = half(step);
                let user = |content: Value| json!({"role":"user","meta":{"source":"user"},"content":content});
                records.extend([
                    json!({"type":"message","id":format!("u{index}"),"parentId":null,"message":user(json!([{"type":"text","text":"go"}]))}),
                    json!({"type":"message","id":format!("c{index}"),"parentId":null,"message":{"role":"assistant","meta":{"source":"model"},
                        "content":[{"type":"tool_use","id":step.id,"name":step.name,"input":step.args}]}}),
                    json!({"type":"message","id":format!("r{index}"),"parentId":null,"message":user(json!([
                        {"type":"tool_result","tool_use_id":step.id,"is_error":step.error,"content":[
                            {"type":"text","text":first},{"type":"text","text":second}]}]))}),
                ]);
            }
            lines(
                &home.join(format!(".commandcode/projects/any/{UUID}.jsonl")),
                &records,
            );
        }
        ManagedHarness::Kiro => {
            for step in steps {
                let (first, second) = half(step);
                records.extend([
                    json!({"version":"v1","kind":"Prompt","data":{"content":[{"kind":"text","data":"go"}]}}),
                    json!({"version":"v1","kind":"AssistantMessage","data":{"content":[{"kind":"toolUse","data":{
                        "toolUseId":step.id,"name":step.name,"input":step.args}}]}}),
                    json!({"version":"v1","kind":"ToolResults","data":{"content":[{"kind":"toolResult","data":{
                        "toolUseId":step.id,"content":[{"kind":"text","data":first},{"kind":"text","data":second}]}}]}}),
                ]);
            }
            let root = home.join(".kiro/sessions/cli");
            write(
                &root.join(format!("{UUID}.json")),
                &json!({"session_id":UUID,"cwd":cwd}).to_string(),
            );
            lines(&root.join(format!("{UUID}.jsonl")), &records);
        }
        ManagedHarness::KiroV3 => {
            let id = format!("sess_{UUID}");
            for (index, step) in steps.iter().enumerate() {
                records.extend([
                    json!({"id":format!("u{index}"),"payload":{"type":"user","content":"go"}}),
                    json!({"id":format!("c{index}"),"payload":{"type":"tool_call","toolCallId":step.id,"toolName":step.name,"args":step.args}}),
                    json!({"id":format!("r{index}"),"payload":{"type":"tool_result","toolCallId":step.id,"success":!step.error,"content":step.output}}),
                ]);
            }
            let session = home.join(".kiro/sessions/any").join(&id);
            let metadata = json!({"schemaVersion":"1.0.0","dataModelVersion":1,"id":id,"workspacePaths":[cwd]});
            write(&session.join("session.json"), &metadata.to_string());
            lines(&session.join("messages.jsonl"), &records);
            return (id, None);
        }
        ManagedHarness::Grok => {
            for step in steps {
                let (first, second) = half(step);
                records.extend([
                    json!({"type":"user","content":[{"type":"text","text":"go"}]}),
                    json!({"type":"assistant","content":"","tool_calls":[{"id":step.id,"name":step.name,"arguments":step.args.to_string()}]}),
                    json!({"type":"tool_result","tool_call_id":step.id,"content":[
                        {"type":"text","text":first},{"type":"text","text":second}]}),
                ]);
            }
            let session = home.join(".grok/sessions/any").join(UUID);
            write(
                &session.join("summary.json"),
                &json!({"info":{"id":UUID,"cwd":cwd}}).to_string(),
            );
            lines(&session.join("chat_history.jsonl"), &records);
        }
        ManagedHarness::Copilot => {
            records.push(json!({"type":"session.start","data":{"sessionId":UUID,"context":{"cwd":cwd}},"id":"r0"}));
            for step in steps {
                let mut done = json!({"toolCallId":step.id,"success":!step.error});
                if step.error {
                    done["error"] = json!({"message":step.output});
                } else {
                    done["result"] = json!({"content":step.output,"detailedContent":step.output});
                }
                records.extend([
                    json!({"type":"user.message","data":{"content":"go"}}),
                    json!({"type":"assistant.message","data":{"content":"","toolRequests":[
                        {"toolCallId":step.id,"name":step.name,"arguments":step.args}]}}),
                    json!({"type":"tool.execution_complete","data":done}),
                ]);
            }
            for (index, record) in records.iter_mut().enumerate() {
                record["id"] = json!(format!("r{index}"));
            }
            lines(
                &home.join(format!(".copilot/session-state/{UUID}/events.jsonl")),
                &records,
            );
        }
        ManagedHarness::Gemini => {
            use sha2::{Digest as _, Sha256};
            let digest = Sha256::digest(cwd.to_string_lossy().as_bytes());
            let hash: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
            records.push(json!({"sessionId":UUID,"projectHash":hash,"startTime":at,"kind":"main"}));
            for (index, step) in steps.iter().enumerate() {
                let (key, status) = if step.error {
                    ("error", "error")
                } else {
                    ("output", "success")
                };
                records.extend([
                    json!({"id":format!("u{index}"),"type":"user","content":"go"}),
                    json!({"id":format!("g{index}"),"type":"gemini","content":"","toolCalls":[{
                        "id":step.id,"name":step.name,"args":step.args,"status":status,"resultDisplay":step.output,
                        "result":[{"functionResponse":{"id":step.id,"name":step.name,"response":{key:step.output}}}]}]}),
                ]);
            }
            lines(
                &home.join(".gemini/tmp/any/chats/session-2026-12-20T10-00-a.jsonl"),
                &records,
            );
        }
        ManagedHarness::Qwen => {
            for step in steps {
                let key = if step.error { "error" } else { "output" };
                records.extend([
                    json!({"type":"user","message":{"role":"user","parts":[{"text":"go"}]}}),
                    json!({"type":"assistant","message":{"role":"model","parts":[
                        {"functionCall":{"id":step.id,"name":step.name,"args":step.args}}]}}),
                    json!({"type":"tool_result","toolCallResult":{"status":"success","resultDisplay":step.output},
                        "message":{"role":"user","parts":[{"functionResponse":{"id":step.id,"name":step.name,"response":{key:step.output}}}]}}),
                ]);
            }
            for (index, record) in records.iter_mut().enumerate() {
                record["sessionId"] = json!(UUID);
                record["cwd"] = json!(cwd);
                record["uuid"] = json!(format!("r{index}"));
            }
            lines(
                &home.join(format!(".qwen/projects/any/chats/{UUID}.jsonl")),
                &records,
            );
        }
        ManagedHarness::Junie => {
            let id = "session-261220-100000-1dby";
            for (index, step) in steps.iter().enumerate() {
                let ms = 1_766_224_800_000_i64 + i64::try_from(index).unwrap() * 1_000;
                let block = if step.name.eq_ignore_ascii_case("bash") {
                    json!({"kind":"ToolBlockUpdatedEvent","stepId":step.id,"status":"COMPLETED",
                        "toolType":step.name,"text":step.args.to_string(),"details":step.output})
                } else {
                    json!({"kind":"McpBlockUpdatedEvent","stepId":step.id,"status":"COMPLETED",
                        "toolName":step.name,"input":step.args.to_string(),"details":step.output})
                };
                records.extend([
                    json!({"kind":"UserPromptEvent","prompt":"go","timestampMs":ms}),
                    json!({"kind":"SessionA2uxEvent","timestampMs":ms + 1,"event":{"agentEvent":block}}),
                ]);
            }
            let session = home.join(".junie/sessions").join(id);
            write(
                &session.join("summary.json"),
                &json!({"sessionId":id,"projectDir":cwd}).to_string(),
            );
            lines(&session.join("events.jsonl"), &records);
            return (id.into(), None);
        }
        ManagedHarness::Antigravity => {
            let root = home.join(".gemini/antigravity-cli");
            let db = root.join(format!("conversations/{UUID}.db"));
            std::fs::create_dir_all(db.parent().unwrap()).unwrap();
            let slashed = cwd.to_string_lossy().replace('\\', "/");
            // A canonical path on Windows starts with `\\?\`, which `agy` never records.
            let slashed = slashed.trim_start_matches("//?/").trim_start_matches('/');
            let uri = format!("file:///{slashed}");
            let blob = protobuf(1, &protobuf(1, uri.as_bytes()));
            let connection = Connection::open(&db).unwrap();
            connection
                .execute_batch(
                    "CREATE TABLE trajectory_metadata_blob (id text PRIMARY KEY, data blob);",
                )
                .unwrap();
            let insert = "INSERT INTO trajectory_metadata_blob VALUES ('main', ?1)";
            connection.execute(insert, params![blob]).unwrap();
            for (index, step) in steps.iter().enumerate() {
                let kind = if step.name.eq_ignore_ascii_case("bash") {
                    "RUN_COMMAND"
                } else {
                    "MCP_TOOL"
                };
                records.push(json!({"step_index":index,"source":"MODEL","type":kind,"created_at":at,"content":step.output}));
            }
            lines(
                &root.join(format!(
                    "brain/{UUID}/.system_generated/logs/transcript.jsonl"
                )),
                &records,
            );
        }
        ManagedHarness::OpenCode | ManagedHarness::OpenCode2 | ManagedHarness::Crush => {
            return sqlite_store(harness, home, cwd, steps);
        }
    }
    (UUID.into(), None)
}

fn sqlite_store(
    harness: ManagedHarness,
    home: &Path,
    cwd: &Path,
    steps: &[Step],
) -> (String, Option<PathBuf>) {
    let crush = harness == ManagedHarness::Crush;
    let dir = home.join(if crush { "crush" } else { "opencode" });
    std::fs::create_dir_all(&dir).unwrap();
    let file = if crush { "crush.db" } else { "opencode.db" };
    let db = Connection::open(dir.join(file)).unwrap();
    db.execute_batch(
        "CREATE TABLE sessions(id TEXT PRIMARY KEY, parent_session_id TEXT, updated_at INTEGER);
         CREATE TABLE messages(id TEXT PRIMARY KEY, session_id TEXT, role TEXT, parts TEXT,
             updated_at INTEGER, is_summary_message INTEGER NOT NULL DEFAULT 0);
         CREATE TABLE session(id TEXT PRIMARY KEY, directory TEXT, time_updated INTEGER);
         CREATE TABLE session_v2(id TEXT PRIMARY KEY, directory TEXT, time_updated INTEGER);
         CREATE TABLE message(id TEXT PRIMARY KEY, session_id TEXT, data TEXT);
         CREATE TABLE part(id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT,
             time_updated INTEGER, data TEXT);
         CREATE TABLE session_message(id TEXT PRIMARY KEY, session_id TEXT, type TEXT,
             time_updated INTEGER, data TEXT);
         INSERT INTO sessions VALUES ('s1', NULL, 1700000000);",
    )
    .unwrap();
    for table in ["session", "session_v2"] {
        let insert = format!("INSERT INTO {table} VALUES ('s1', ?1, 10)");
        let directory = cwd.to_string_lossy();
        db.execute(&insert, params![directory]).unwrap();
    }
    for (index, step) in steps.iter().enumerate() {
        let at = i64::try_from(index).unwrap() * 10;
        let status = if step.error { "error" } else { "completed" };
        if crush {
            let row = |id: String, role: &str, parts: Value, at: i64| {
                db.execute(
                    "INSERT INTO messages VALUES (?1, 's1', ?2, ?3, ?4, 0)",
                    params![id, role, parts.to_string(), at],
                )
                .unwrap();
            };
            row(
                format!("a{index}"),
                "user",
                json!([{"type":"text","data":{"text":"go"}}]),
                at,
            );
            row(
                format!("b{index}"),
                "assistant",
                json!([{"type":"tool_call","data":{"id":step.id,"name":step.name,
                    "input":step.args.to_string(),"finished":true}}]),
                at + 1,
            );
            row(
                format!("c{index}"),
                "tool",
                json!([{"type":"tool_result","data":{"tool_call_id":step.id,"name":step.name,
                    "content":step.output,"is_error":step.error}}]),
                at + 2,
            );
        } else if harness == ManagedHarness::OpenCode {
            let mut state = json!({"status":status,"input":step.args});
            state[if step.error { "error" } else { "output" }] = json!(step.output);
            for (id, role, part, at) in [
                (
                    format!("a{index}"),
                    "user",
                    json!({"type":"text","text":"go"}),
                    at,
                ),
                (
                    format!("b{index}"),
                    "assistant",
                    json!({"type":"tool","tool":step.name,"callID":step.id,"state":state}),
                    at + 1,
                ),
            ] {
                db.execute(
                    "INSERT INTO message VALUES (?1, 's1', ?2)",
                    params![id, json!({"role":role}).to_string()],
                )
                .unwrap();
                db.execute(
                    "INSERT INTO part VALUES (?1, ?1, 's1', ?2, ?3)",
                    params![id, at, part.to_string()],
                )
                .unwrap();
            }
        } else {
            let (first, second) = step.output.split_at(step.output.len() / 2);
            let mut state = json!({"status":status,"input":step.args});
            if step.error {
                state["error"] = json!({"message":step.output});
            } else {
                state["content"] =
                    json!([{"type":"text","text":first},{"type":"text","text":second}]);
            }
            for (id, kind, data, at) in [
                (format!("a{index}"), "user", json!({"text":"go"}), at),
                (
                    format!("b{index}"),
                    "assistant",
                    json!({"content":[{"type":"tool","name":step.name,"state":state}]}),
                    at + 1,
                ),
            ] {
                db.execute(
                    "INSERT INTO session_message VALUES (?1, 's1', ?2, ?3, ?4)",
                    params![id, kind, at, data.to_string()],
                )
                .unwrap();
            }
        }
    }
    ("s1".into(), Some(dir))
}

/// What the exporter read of a session, and the checkout it ran in.
struct Exported {
    events: Vec<NewWorkstreamEvent>,
    checkout: PathBuf,
    _temp: tempfile::TempDir,
}

async fn exported(harness: ManagedHarness, steps: &[Step]) -> Exported {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().canonicalize().unwrap();
    let cwd = home.join("repo");
    std::fs::create_dir_all(&cwd).unwrap();
    let (session, dir) = store(harness, &home, &cwd, steps);
    let read = export_transcript(harness, &home, &cwd, dir.as_deref(), &session, None);
    let read = read
        .await
        .unwrap_or_else(|error| panic!("{harness:?}: {error:#}"));
    Exported {
        events: read.events,
        checkout: cwd,
        _temp: temp,
    }
}

/// What an import keeps of these events, read `page` at a time.
fn kept_in(checkout: &Path, events: &[NewWorkstreamEvent], page: usize) -> Vec<NewWorkstreamEvent> {
    let capture = TranscriptCapture::for_checkout(checkout, checkout);
    let mut state = capture.session_state();
    let pages = events.chunks(page);
    pages
        .flat_map(|page| capture.filter_ledger_events_stateful(&mut state, page.to_vec()))
        .collect()
}

fn kept(events: &[NewWorkstreamEvent], page: usize) -> Vec<NewWorkstreamEvent> {
    kept_in(tempfile::tempdir().unwrap().path(), events, page)
}

/// What the import stores beside the text of an event.
fn stored_metadata(event: &NewWorkstreamEvent) -> Value {
    let mut metadata = event.metadata.clone();
    if let Some(fields) = metadata.as_object_mut() {
        fields.remove(RECORD_CWD_KEY);
    }
    metadata
}

fn json_of(events: &[NewWorkstreamEvent]) -> String {
    serde_json::to_string(events).unwrap()
}

fn results(events: &[NewWorkstreamEvent]) -> Vec<&str> {
    let results = events
        .iter()
        .filter(|event| event.kind == WorkstreamEventKind::ToolResult);
    results.map(|event| event.content.as_str()).collect()
}

fn bash() -> Step {
    let command = json!({"command": "rg memory_assistant_cases src"});
    step("call-2", "bash", command, MENTION)
}

fn case_call(harness: ManagedHarness, id: &'static str, output: &str) -> Step {
    step(id, &named(harness), json!({"id": UUID}), output)
}

/// The only harness whose transcript never has the result of an MCP tool.
fn without_mcp_results(harness: ManagedHarness) -> bool {
    harness == ManagedHarness::Antigravity
}

#[tokio::test]
async fn no_import_keeps_what_the_tool_returned() {
    for harness in HARNESSES {
        // As large as the server sends one, and past what an event holds.
        for size in [40, 200_000] {
            let secret = format!("{SECRET} ").repeat(size / 11 + 1);
            let steps = [
                case_call(harness, "call-1", &secret),
                bash(),
                Step {
                    error: true,
                    ..case_call(harness, "call-3", &secret)
                },
            ];
            let session = exported(harness, &steps).await;
            let read = &session.events;
            // The control: the text was there to be kept.
            let present = json_of(read).contains(SECRET);
            assert_eq!(present, !without_mcp_results(harness), "{harness:?}");
            for page in [1, usize::MAX] {
                let kept = kept_in(&session.checkout, read, page);
                assert!(!json_of(&kept).contains(SECRET), "{harness:?} {size}");
                assert_eq!(kept.len(), read.len(), "{harness:?}: no event is lost");
                let mut markers = 0;
                for (kept, read) in kept.iter().zip(read) {
                    if read.content.contains(SECRET) {
                        markers += 1;
                        let marker = withheld_case_marker(read.content.len());
                        assert_eq!(kept.content, marker, "{harness:?}");
                        for key in [
                            "tool_use_id",
                            "tool_call_id",
                            "is_error",
                            "success",
                            "status",
                        ] {
                            let known = read.metadata.get(key).filter(|value| !value.is_null());
                            let same = kept.metadata.get(key) == known;
                            assert!(same, "{harness:?}: {key}");
                        }
                        assert_eq!(kept.event_id, read.event_id);
                    }
                }
                let expected = match harness {
                    ManagedHarness::Antigravity => 0,
                    // Its fixture has both spellings of each result.
                    ManagedHarness::Kimi => 4,
                    _ => 2,
                };
                assert_eq!(markers, expected, "{harness:?}");
            }
        }
    }
}

#[tokio::test]
async fn another_tool_that_mentions_it_is_kept_whole() {
    for harness in HARNESSES {
        let near = step(
            "call-1",
            &format!("{}_x", named(harness)),
            json!({"id": UUID}),
            "near",
        );
        let session = exported(harness, &[near, bash()]).await;
        let read = &session.events;
        let kept = kept_in(&session.checkout, read, usize::MAX);
        let marked = kept
            .iter()
            .any(|event| is_withheld_case_marker(&event.content));
        assert!(!marked, "{harness:?}");
        let (last, last_read) = (kept.last().unwrap(), read.last().unwrap());
        assert_eq!(last.kind, WorkstreamEventKind::ToolResult, "{harness:?}");
        if harness == ManagedHarness::Crush {
            // No tool of Crush is a known one, so an import keeps none's output.
            let withheld = "[unknown tool output withheld by the capture policy]";
            assert_eq!(last.content, withheld);
            continue;
        }
        assert_eq!(last.content, last_read.content, "{harness:?}");
        assert_eq!(last.metadata, stored_metadata(last_read), "{harness:?}");
    }
}

#[tokio::test]
async fn a_program_that_reads_a_case_keeps_no_output() {
    let codex = ManagedHarness::Codex;
    let reads = json!("const r = await tools.mcp__notes__memory_assistant_cases({}); text(r)");
    let other = json!("text(await tools.exec_command({cmd: 'rg memory_query'}))");
    let steps = [
        step("call-1", "exec", reads, SECRET),
        step("call-2", "exec", other, MENTION),
    ];
    let session = exported(codex, &steps).await;
    let read = &session.events;
    let kept = kept_in(&session.checkout, read, 1);
    let marker = withheld_case_marker(results(read)[0].len());
    assert_eq!(results(&kept), [marker.as_str(), results(read)[1]]);
    // The program itself is the agent's, and stays.
    assert_eq!(kept[1].content, read[1].content);
    assert!(kept[1].content.contains("memory_assistant_cases({})"));
}

fn event(kind: WorkstreamEventKind, content: &str, metadata: Value) -> NewWorkstreamEvent {
    NewWorkstreamEvent {
        event_id: "event".into(),
        agent: AgentKind::Codex,
        native_session_id: "session".into(),
        source_record_id: None,
        kind,
        role: None,
        content: content.into(),
        occurred_at: None,
        metadata,
    }
}

const PROGRAM: &str = "exec: await tools.mcp__x__memory_assistant_cases({})";

#[test]
fn parallel_results_are_paired_by_id_in_any_order() {
    use WorkstreamEventKind::{ToolCall, ToolResult};
    let events = [
        event(
            ToolCall,
            PROGRAM,
            json!({"tool": "exec", "tool_use_id": "a"}),
        ),
        event(
            ToolCall,
            "bash: {\"command\":\"ls\"}",
            json!({"tool": "bash", "tool_use_id": "b"}),
        ),
        event(ToolResult, "listing", json!({"tool_use_id": "b"})),
        event(
            ToolResult,
            SECRET,
            json!({"tool_use_id": "a", "is_error": true}),
        ),
        // A second piece of the same result.
        event(ToolResult, SECRET, json!({"tool_use_id": "a"})),
        // A call this import did not read.
        event(ToolResult, SECRET, json!({"tool_use_id": "c"})),
    ];
    for page in [1, 2, usize::MAX] {
        let kept = kept(&events, page);
        let marker = withheld_case_marker(SECRET.len());
        let orphan = "[unknown tool output withheld by the capture policy]";
        assert_eq!(
            results(&kept),
            ["listing", marker.as_str(), marker.as_str(), orphan]
        );
        assert_eq!(
            kept[3].metadata,
            json!({"tool_use_id": "a", "is_error": true})
        );
    }
}

/// Without an id nothing pairs a result with its call, so an output that could be
/// the case's is withheld, and one that names another tool is not.
#[test]
fn a_result_without_an_id_is_withheld_when_it_could_be_the_case() {
    use WorkstreamEventKind::{Message, ToolCall, ToolResult};
    let mut prompt = event(Message, "next", json!({}));
    prompt.role = Some("user".into());
    let events = [
        event(ToolCall, PROGRAM, json!({"tool": "exec"})),
        event(
            ToolCall,
            "bash: {\"command\":\"ls\"}",
            json!({"tool": "bash"}),
        ),
        event(ToolResult, "listing", json!({"tool": "bash"})),
        event(ToolResult, SECRET, json!({"tool": "exec"})),
        event(ToolResult, SECRET, json!({})),
        prompt,
        event(
            ToolCall,
            "bash: {\"command\":\"ls\"}",
            json!({"tool": "bash"}),
        ),
        event(ToolResult, "after", json!({})),
    ];
    let kept = kept(&events, 1);
    let marker = withheld_case_marker(SECRET.len());
    assert_eq!(
        results(&kept),
        ["listing", marker.as_str(), marker.as_str(), "after"]
    );
}

/// An `ignore_paths` policy still has the last word.
#[test]
fn a_dropped_result_stays_dropped() {
    let temp = tempfile::tempdir().unwrap();
    write(
        &temp.path().join(".ai-memory.toml"),
        "[capture]\nignore_paths = [\"private/**\"]\n",
    );
    let capture = TranscriptCapture::for_checkout(temp.path(), temp.path());
    let orphan = event(
        WorkstreamEventKind::ToolResult,
        SECRET,
        json!({"tool": ASSISTANT_CASES_TOOL}),
    );
    assert!(capture.filter_ledger_events(vec![orphan]).is_empty());
}

/// The forms of a program the review tried, in the ledger of every harness whose tool
/// it is.
#[tokio::test]
async fn every_way_a_program_names_the_tool_is_withheld_from_the_ledger() {
    let secret = format!("{SECRET} ").repeat(9);
    for program in [
        "text(await tools.mcp__x__memory_assistant_cases({}))",
        "const { mcp__x__memory_assistant_cases: c } = tools; text(await c({}))",
        "const { memory_assistant_cases } = tools; const f = id => memory_assistant_cases({id})",
        "const { memory_assistant_cases } = tools; text(await Promise.all([memory_assistant_cases({})]))",
        "ALL_TOOLS.find(t => t.name.endsWith('memory_assistant_cases'))",
        "[memory_assistant_cases(id=i) for i in ids]",
        "for c in memory_assistant_cases(): print(c)",
        "out = {'a': memory_assistant_cases()}",
        "from tools import memory_assistant_cases as c",
        "call_tool('memory_assistant_cases')",
    ] {
        for (harness, tool, input) in [
            (ManagedHarness::Codex, "exec", json!(program)),
            (
                ManagedHarness::OpenCode2,
                "execute",
                json!({"code": program}),
            ),
            (
                ManagedHarness::OpenCode,
                "execute",
                json!({"code": program}),
            ),
            (ManagedHarness::Pi, "codemode", json!({"code": program})),
            (ManagedHarness::Claude, "REPL", json!({"code": program})),
            (
                ManagedHarness::Claude,
                "Bash",
                json!({"command": format!("ai-memory call memory_assistant_cases # {program}")}),
            ),
        ] {
            let session = exported(harness, &[step("call-1", tool, input, &secret)]).await;
            assert!(json_of(&session.events).contains(SECRET), "the control");
            let kept = kept_in(&session.checkout, &session.events, 1);
            assert!(!json_of(&kept).contains(SECRET), "{harness:?} {program}");
            let marked = is_withheld_case_marker(results(&kept)[0]);
            assert!(marked, "{harness:?} {program}");
        }
    }
}

/// One prompt, one program that read a case, and two commands: OpenCode 2 records no id
/// and still each result answers the call beside it.
#[tokio::test]
async fn the_other_results_of_the_turn_stay() {
    for (tool, input) in [
        (
            "execute",
            json!({"code": "return await tools.x_memory_assistant_cases({})"}),
        ),
        ("ai-memory_memory_assistant_cases", json!({})),
    ] {
        for harness in [
            ManagedHarness::OpenCode2,
            ManagedHarness::OpenCode,
            ManagedHarness::Claude,
        ] {
            let steps = [
                step("call-1", tool, input.clone(), SECRET),
                step("call-2", "bash", json!({"command": "ls"}), "listing"),
                step("call-3", "bash", json!({"command": "cat a"}), "contents"),
            ];
            let session = exported(harness, &steps).await;
            let mut asked = false;
            let mut turn = session.events.clone();
            turn.retain(|event| {
                event.kind != WorkstreamEventKind::Message || !std::mem::replace(&mut asked, true)
            });
            let kept = kept_in(&session.checkout, &turn, 1);
            let (kept, read) = (results(&kept), results(&turn));
            assert!(is_withheld_case_marker(kept[0]), "{harness:?}: {kept:?}");
            assert_eq!(kept[1..], read[1..], "{harness:?} {tool}");
        }
    }
}

/// Claude Code hands a result of its `REPL` back as a user message (#2366), which live
/// capture stores nowhere.
#[test]
fn a_repl_result_handed_back_as_a_message_is_dropped() {
    let mut messages = Vec::new();
    for text in [
        format!(
            "<event kind=\"repl-eval\" eval=\"1\" status=\"settled\">\n<result>{SECRET}</result>\n</event>"
        ),
        "<event kind=\"other\">typed</event>".to_owned(),
        "see <event kind=\"repl-eval\"> in the log".to_owned(),
    ] {
        let mut message = event(WorkstreamEventKind::Message, &text, json!({}));
        message.role = Some("user".into());
        message.agent = AgentKind::ClaudeCode;
        messages.push(message);
    }
    let kept = kept(&messages, 1);
    assert!(!json_of(&kept).contains(SECRET), "{kept:?}");
    assert_eq!(kept.len(), 2, "what a person typed stays");
}

/// The exporter cuts a call at its limit, and the name can be past the cut. A record
/// past the limit of a line is not read at all, and its result answers no call.
#[tokio::test]
async fn a_program_too_long_to_be_read_whole_keeps_no_output() {
    let secret = format!("{SECRET} ").repeat(9);
    for (bytes, cut) in [(200_000, true), (1_000_000, false)] {
        let filler = "await tools.x();\n".repeat(bytes / 17);
        let long = json!(format!("{filler}await tools.memory_assistant_cases({{}})"));
        let steps = [
            step("call-1", "exec", long, &secret),
            step(
                "call-2",
                "exec",
                json!("await tools.x();\n".repeat(1_000)),
                "short",
            ),
        ];
        let session = exported(ManagedHarness::Codex, &steps).await;
        let read = json_of(&session.events);
        assert!(read.contains(SECRET), "the control");
        assert!(
            !read.contains("memory_assistant_cases"),
            "the name was left out"
        );
        let kept = kept_in(&session.checkout, &session.events, 1);
        assert!(!json_of(&kept).contains(SECRET), "{bytes}");
        let (kept, read) = (results(&kept), results(&session.events));
        assert_eq!(
            is_withheld_case_marker(kept[0]),
            cut,
            "{bytes}: {}",
            kept[0]
        );
        assert_eq!(kept[1], read[1]);
    }
}

/// The ways a shell reaches the tool, in the ledger of every harness that records the
/// command. Antigravity's transcript leaves it out, which the documentation says.
#[tokio::test]
async fn a_shell_command_that_calls_the_tool_is_withheld_from_the_ledger() {
    let secret = format!("{SECRET} ").repeat(9);
    for (command, reads) in [
        ("ai-memory call memory_assistant_cases", true),
        (
            "node -e \"c.callTool({name: 'memory_assistant_cases'})\"",
            true,
        ),
        ("mcp-cli ai-memory/memory_assistant_cases", true),
        ("cat src/memory_assistant_cases.rs", false),
        ("ls docs/a/memory_assistant_cases", false),
    ] {
        for harness in HARNESSES {
            // Crush keeps no output of any tool.
            if matches!(harness, ManagedHarness::Antigravity | ManagedHarness::Crush) {
                continue;
            }
            let input = json!({"command": command});
            let session = exported(harness, &[step("call-1", "bash", input, &secret)]).await;
            let kept = kept_in(&session.checkout, &session.events, 1);
            let leaks = json_of(&kept).contains(SECRET);
            assert_eq!(leaks, !reads, "{harness:?} {command}");
        }
    }
}

/// Two calls at once, each in a record of its own, and a result that says neither which
/// it answers nor its tool: it is not the last call's just for coming after it.
#[test]
fn a_result_without_an_id_answers_only_a_call_of_its_own_record() {
    use WorkstreamEventKind::{ToolCall, ToolResult};
    let in_record = |record: &str, kind, content: &str, metadata| NewWorkstreamEvent {
        source_record_id: Some(record.into()),
        ..event(kind, content, metadata)
    };
    let bash = "bash: {\"command\":\"ls\"}";
    let events = [
        in_record("1", ToolCall, PROGRAM, json!({"tool": "exec"})),
        in_record("2", ToolCall, bash, json!({"tool": "bash"})),
        in_record("3", ToolResult, SECRET, json!({})),
        // The control: in the record of its call, a result is that call's.
        in_record("4", ToolCall, bash, json!({"tool": "bash"})),
        in_record("4", ToolResult, "listing", json!({})),
    ];
    let kept = kept(&events, 1);
    let marker = withheld_case_marker(SECRET.len());
    assert_eq!(results(&kept), [marker.as_str(), "listing"]);
}
