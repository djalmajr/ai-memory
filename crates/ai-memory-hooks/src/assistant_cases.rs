//! What a hook event keeps of a call to `memory_assistant_cases`: which tool ran,
//! with what arguments and how it ended, never what it returned. The native hook
//! client applies this before it writes its spool, and the server again to every
//! event it receives, since a plugin or a script may have sent the raw one.

use ai_memory_core::{assistant_cases_call, is_withheld_case_marker, withheld_case_marker};
use serde_json::{Map, Value};

use crate::HookEvent;

/// Where a harness puts the name of the tool and its arguments.
const NAMES: [&str; 4] = ["tool_name", "toolName", "tool", "name"];
const INPUTS: [&str; 7] = [
    "tool_input",
    "toolInput",
    "args",
    "arguments",
    "input",
    "parameters",
    "params",
];
/// The objects that can hold both, besides the event itself. `payload` is the
/// one of the first OpenCode plugins.
const CALLS: [&str; 6] = [
    "payload",
    "toolCall",
    "tool_call",
    "tool_result",
    "preToolUse",
    "postToolUse",
];
/// The objects that are part of the event, not of what the tool returned: Hermes
/// keeps the result in `extra`, beside its own ids.
const EVENTS: [&str; 2] = ["payload", "extra"];
/// Where a harness puts what the tool returned.
const OUTPUTS: [&str; 31] = [
    "tool_response",
    "toolResponse",
    "tool_output",
    "toolOutput",
    "tool_result",
    "toolResult",
    "toolUseResult",
    "tool_error",
    "output",
    "result",
    "response",
    "content",
    "text",
    "body",
    "message",
    "summary",
    "description",
    "title",
    "details",
    "metadata",
    "data",
    "error",
    "error_message",
    "errorMessage",
    "error_details",
    "stdout",
    "stderr",
    "structuredContent",
    "llmContent",
    "returnDisplay",
    "postToolUse",
];
/// Short words beside an output that say how the call ended or which it was.
const KEPT: [&str; 12] = [
    "status",
    "outcome",
    "result_type",
    "failure_type",
    "type",
    "id",
    "callID",
    "tool_call_id",
    "tool_use_id",
    "toolCallId",
    "task_id",
    "session_id",
];
/// Flags and codes beside an output that say how the call ended.
const FLAGS: [&str; 7] = [
    "success",
    "is_error",
    "isError",
    "exit_code",
    "exitCode",
    "interrupted",
    "timedOut",
];
/// A string under a key no harness is known to use stays when it is this short.
const MAX_UNKNOWN_BYTES: usize = 512;

/// Whether the event carries a call that reads assistant cases, under any of the
/// shapes the harnesses send.
fn reads_assistant_cases(raw: &Value) -> bool {
    let calls = CALLS.iter().filter_map(|key| raw.get(*key));
    std::iter::once(raw).chain(calls).any(|call| {
        let input = INPUTS.iter().find_map(|key| call.get(*key));
        let names = NAMES.iter().filter_map(|key| call.get(*key));
        names
            .filter_map(Value::as_str)
            .any(|name| assistant_cases_call(name, input).is_some())
    })
}

/// Replace what the tool returned with a marker of its size, when the event is
/// the result of a call that reads assistant cases. Returns the marker.
pub(crate) fn withhold_assistant_case(raw: &mut Value, event: HookEvent) -> Option<String> {
    // `Other` holds the events of an extension, which name their own.
    if !matches!(event, HookEvent::PostToolUse | HookEvent::Other) || !reads_assistant_cases(raw) {
        return None;
    }
    // A client that already withheld it knows the size; the marker is all it sent.
    let marker =
        sent_marker(raw).unwrap_or_else(|| withheld_case_marker(largest_output(raw).unwrap_or(0)));
    for key in EVENTS {
        if let Some(part) = raw.get_mut(key).and_then(Value::as_object_mut) {
            withhold_fields(part, &marker);
        }
    }
    if let Some(event) = raw.as_object_mut() {
        withhold_fields(event, &marker);
    }
    Some(marker)
}

fn outputs(raw: &Value) -> impl Iterator<Item = (&'static str, &Value)> {
    let parts = EVENTS.iter().filter_map(|key| raw.get(*key));
    std::iter::once(raw).chain(parts).flat_map(|container| {
        OUTPUTS
            .iter()
            .filter_map(|key| Some((*key, container.get(*key)?)))
    })
}

fn sent_marker(raw: &Value) -> Option<String> {
    fn find(value: &Value) -> Option<&str> {
        match value {
            Value::String(text) => is_withheld_case_marker(text).then_some(text),
            Value::Object(fields) => fields.values().find_map(find),
            _ => None,
        }
    }
    outputs(raw)
        .find_map(|(_, value)| find(value))
        .map(str::to_owned)
}

/// The size of what the tool returned: a harness can send it more than once, for
/// the model and for the screen, so the largest of the copies.
fn largest_output(raw: &Value) -> Option<usize> {
    fn text_bytes(value: &Value) -> usize {
        match value {
            Value::String(text) => text.len(),
            Value::Array(items) => items.iter().map(text_bytes).sum(),
            Value::Object(fields) => fields
                .iter()
                .filter(|(key, value)| !is_kept_word(key, value))
                .map(|(_, value)| text_bytes(value))
                .sum(),
            _ => 0,
        }
    }
    // An object that also holds the call: its name and arguments are not output.
    let of_the_call = |key: &str| NAMES.contains(&key) || INPUTS.contains(&key);
    let in_a_call = |fields: &Map<String, Value>| {
        let output =
            |(key, value): &(&String, &Value)| !of_the_call(key) && !is_kept_word(key, value);
        let fields = fields.iter().filter(output);
        fields.map(|(_, value)| text_bytes(value)).sum()
    };
    let calls = CALLS.iter().filter_map(|key| raw.get(*key)?.as_object());
    let calls: usize = calls.map(in_a_call).max().unwrap_or(0);
    let outside = outputs(raw).filter(|(key, _)| !CALLS.contains(key));
    outside
        .map(|(_, value)| text_bytes(value))
        .chain([calls])
        .max()
}

fn withhold_fields(event: &mut Map<String, Value>, marker: &str) {
    for (key, value) in event.iter_mut() {
        if OUTPUTS.contains(&key.as_str()) {
            withhold(value, marker, CALLS.contains(&key.as_str()));
        } else if !INPUTS.contains(&key.as_str())
            && !CALLS.contains(&key.as_str())
            && !EVENTS.contains(&key.as_str())
            && !key.starts_with("_ai_memory_")
            && serde_json::to_string(value).is_ok_and(|text| text.len() > MAX_UNKNOWN_BYTES)
        {
            *value = Value::String(marker.to_owned());
        }
    }
}

/// Leave the fields and the words that say how the call ended, and no other text,
/// not even as the name of a field. `call` is true for an object that also holds the
/// call.
fn withhold(value: &mut Value, marker: &str, call: bool) {
    match value {
        Value::String(text) if text.is_empty() => {}
        Value::String(_) | Value::Array(_) => *value = Value::String(marker.to_owned()),
        Value::Object(fields) => {
            let of_the_call = |key: &str| call && (NAMES.contains(&key) || INPUTS.contains(&key));
            let before = fields.len();
            fields.retain(|key, value| {
                let key = key.as_str();
                let word = is_kept_word(key, value);
                if !word && !of_the_call(key) && OUTPUTS.contains(&key) {
                    withhold(value, marker, false);
                }
                word || of_the_call(key)
                    || OUTPUTS.contains(&key)
                    || FLAGS.contains(&key) && (value.is_boolean() || value.is_number())
            });
            if fields.len() < before {
                fields.insert("text".into(), Value::String(marker.to_owned()));
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn is_kept_word(key: &str, value: &Value) -> bool {
    KEPT.contains(&key) && value.as_str().is_some_and(is_word)
}

fn is_word(text: &str) -> bool {
    (1..=128).contains(&text.len())
        && text
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.' | b':'))
}

#[cfg(test)]
mod tests {
    use ai_memory_core::{AgentKind, Sanitizer};
    use serde_json::json;

    use super::*;
    use crate::payload::{HookEnvelope, HookQuery, compact_tool_payload_for_client};

    /// Stands for everything a case says.
    const SECRET: &str = "CASEMARKER";
    const TOOL: &str = "mcp__ai-memory__memory_assistant_cases";

    /// A finished call as each harness sends it: the query's agent, and the event.
    fn finished(tool: &str, input: &Value, output: &Value, error: bool) -> Vec<(String, Value)> {
        let mut events = Vec::new();
        let claude = json!({"hook_event_name": "PostToolUse", "tool_name": tool,
            "tool_input": input, "tool_use_id": "call-1", "tool_response": output});
        for agent in [
            "claude-code",
            "codex",
            "command-code",
            "cursor",
            "grok",
            "grizzybot",
            "zcode",
            "muse-code",
            "codebuddy",
            "workbuddy",
            "ibm-bob",
            "dsh",
            "qwen-code",
            "qoder",
            "minimax-code",
            "junie",
            "kimi-code",
            "droid",
            "pool",
        ] {
            let mut event = claude.clone();
            if error {
                event.as_object_mut().unwrap().remove("tool_response");
                event["error"] = output.clone();
            }
            events.push((agent.to_owned(), event));
        }
        let plugin = json!({"tool": tool, "args": input, "callID": "call-1", "output": output,
            "details": output, "metadata": {"output": output}, "title": output, "isError": error});
        for agent in ["opencode", "pi", "omp", "openclaw"] {
            events.push((agent.to_owned(), plugin.clone()));
        }
        let call = json!({"tool_name": tool, "tool_input": input});
        let mut with = |agent: &str, extra: Value| {
            let mut event = call.clone();
            let fields = extra.as_object().unwrap().clone();
            event.as_object_mut().unwrap().extend(fields);
            events.push((agent.to_owned(), event));
        };
        with(
            "kiro-cli",
            json!({"tool_response": {"success": !error, "result": [output]}}),
        );
        with(
            "devin",
            json!({"tool_response": {"success": !error, "output": output, "error": null}}),
        );
        with(
            "gemini-cli",
            json!({"tool_response": {"llmContent": [{"text": output}], "returnDisplay": output}}),
        );
        with(
            "copilot-cli",
            json!({"tool_result": {"result_type": "success", "text_result_for_llm": output}}),
        );
        with(
            "hermes",
            json!({"extra": {"tool_call_id": "call-1", "status": "ok", "result": output}}),
        );
        with(
            "antigravity-cli",
            json!({"toolCall": {"name": tool, "args": input}, "output": output}),
        );
        with(
            "cline",
            json!({"tool_result": {"id": "call-1", "name": tool, "input": input, "output": output}}),
        );
        // The first OpenCode plugins, and one that sends no arguments.
        events.push((
            "opencode".into(),
            json!({"payload": {"tool": tool, "output": output}}),
        ));
        events.push((
            "opencode".into(),
            json!({"payload": {"tool": tool, "args": input, "error": output}}),
        ));
        for (_, event) in &mut events {
            event["session_id"] = json!("session-1");
            event["cwd"] = json!("/repo");
        }
        events
    }

    fn received(agent: &str, raw: Value) -> HookEnvelope {
        let query = HookQuery {
            event: "post-tool-use".into(),
            agent: Some(agent.into()),
            ..HookQuery::default()
        };
        HookEnvelope::from_query_and_body(query, raw)
    }

    fn outputs_of(text: &str) -> [Value; 4] {
        [
            json!(text),
            json!([{"type": "text", "text": text}, {"type": "text", "text": text}]),
            json!({"content": [{"type": "text", "text": text}], "structuredContent": {"case": {"question": text}}}),
            // Text where a harness is only known to put words.
            json!({"status": format!("{text} {text}"), "name": text, "input": text, text: 1}),
        ]
    }

    #[test]
    fn no_agent_s_event_keeps_what_the_tool_returned() {
        let secret = format!("{SECRET} ").repeat(1_000);
        for output in outputs_of(&secret).iter().chain(&outputs_of(SECRET)) {
            for error in [false, true] {
                for (agent, sent) in finished(TOOL, &json!({"id": "case-1"}), output, error) {
                    let kind = received(&agent, json!({})).agent;
                    let mut spooled = sent.clone();
                    let cleaned = compact_tool_payload_for_client(
                        &mut spooled,
                        kind,
                        HookEvent::PostToolUse,
                        &Sanitizer::builtin(),
                    );
                    assert!(cleaned, "{agent}");
                    let text = spooled.to_string();
                    assert!(!text.contains(SECRET), "{agent} spools {text}");
                    let direct = received(&agent, sent.clone());
                    let later = received(&agent, spooled);
                    for event in [&direct, &later] {
                        let text = format!(
                            "{:?} {:?} {}",
                            event.title_hint, event.body_excerpt, event.raw
                        );
                        assert!(!text.contains(SECRET), "{agent} keeps {text}");
                        assert_eq!(event.session_id.as_deref(), Some("session-1"), "{agent}");
                        assert_eq!(event.cwd.as_deref(), Some("/repo"), "{agent}");
                    }
                    assert_eq!(direct.body_excerpt, later.body_excerpt, "{agent}");
                    let body = direct
                        .body_excerpt
                        .unwrap_or_else(|| panic!("{agent}: {sent}"));
                    let (_, marker) = body.split_once("\n---\n").unwrap();
                    assert!(is_withheld_case_marker(marker), "{agent}: {body}");
                    assert_ne!(marker, withheld_case_marker(0), "{agent}: {body}");
                }
            }
        }
    }

    #[test]
    fn the_call_and_its_outcome_stay() {
        for (agent, sent) in finished(TOOL, &json!({"id": "case-1"}), &json!(SECRET), false) {
            let body = received(&agent, sent.clone()).body_excerpt.unwrap();
            assert!(body.contains("memory_assistant_cases"), "{agent}: {body}");
            let (_, marker) = body.split_once("\n---\n").unwrap();
            // Gemini CLI sends the text twice in one object: for the model and the screen.
            let copies = if agent == "gemini-cli" { 2 } else { 1 };
            assert_eq!(
                marker,
                withheld_case_marker(SECRET.len() * copies),
                "{agent}"
            );
            // Everything before the marker is what it was with another tool's name.
            let near = TOOL.replace("cases", "cases_x");
            let mut other = sent.to_string().replace(TOOL, &near);
            other = other.replace(SECRET, "output");
            let other = received(&agent, serde_json::from_str(&other).unwrap());
            let other = other.body_excerpt.unwrap().replace("cases_x", "cases");
            let head = body.split("\n---\n").next().unwrap();
            assert!(other.starts_with(head), "{agent}: {body} / {other}");
        }
    }

    #[test]
    fn a_program_that_reads_a_case_keeps_no_output() {
        let program = "text(await tools.mcp__notes__memory_assistant_cases({}))";
        for (agent, tool, input) in [
            ("codex", "exec", json!(program)),
            ("codex", "exec", json!({"input": program})),
            ("dsh", "run_code", json!({"code": program})),
            (
                "hermes",
                "execute_code",
                json!({"code": "print(mcp_notes_memory_assistant_cases())"}),
            ),
        ] {
            let events = finished(tool, &input, &json!(SECRET), false);
            let (_, sent) = events.into_iter().find(|(name, _)| name == agent).unwrap();
            let body = received(agent, sent).body_excerpt.unwrap();
            assert!(body.starts_with("tool_family: non-file"), "{agent}: {body}");
            assert!(
                body.ends_with(&withheld_case_marker(SECRET.len())),
                "{agent}: {body}"
            );
        }
    }

    #[test]
    fn the_events_of_an_extension_are_withheld_too() {
        let query = HookQuery {
            event: "tool-finished".into(),
            extension: Some("relay".into()),
            ..HookQuery::default()
        };
        let raw = json!({"tool_name": TOOL, "message": SECRET});
        let event = HookEnvelope::from_query_and_body(query, raw);
        let marker = withheld_case_marker(SECRET.len());
        assert_eq!(event.body_excerpt, Some(marker));
    }

    #[test]
    fn another_tool_that_mentions_it_changes_in_nothing() {
        let output = json!(format!(
            "src/a.rs: fn {TOOL}() [assistant case withheld; 3 bytes]"
        ));
        for (tool, input) in [
            ("Bash", json!({"command": format!("rg {TOOL}")})),
            ("exec", json!({"command": "rg memory_assistant_cases"})),
            ("Grep", json!({"pattern": "memory_assistant_cases"})),
            (
                "mcp__ai-memory__memory_assistant_cases_x",
                json!({"id": "x"}),
            ),
            (
                "mcp__ai-memory__memory_query",
                json!({"query": "memory_assistant_cases"}),
            ),
        ] {
            for (agent, sent) in finished(tool, &input, &output, false) {
                let mut raw = sent.clone();
                let marker = withhold_assistant_case(&mut raw, HookEvent::PostToolUse);
                assert_eq!(marker, None, "{agent} {tool}");
                assert_eq!(raw, sent, "{agent} {tool}");
                if tool == "Bash" {
                    let body = received(&agent, sent.clone()).body_excerpt;
                    let body = body.unwrap_or_else(|| panic!("{agent}: {sent}"));
                    let output = output.as_str().unwrap();
                    assert!(body.contains(output), "{agent}: {body}");
                }
            }
        }
        // Only the result of a call is one: a prompt or a start is not.
        let mut raw = json!({"tool_name": TOOL, "tool_input": {}, "prompt": SECRET});
        for event in [
            HookEvent::PreToolUse,
            HookEvent::UserPrompt,
            HookEvent::Stop,
        ] {
            assert_eq!(withhold_assistant_case(&mut raw, event), None);
        }
        assert_eq!(
            received("claude-code", json!({})).agent,
            AgentKind::ClaudeCode
        );
    }
}
