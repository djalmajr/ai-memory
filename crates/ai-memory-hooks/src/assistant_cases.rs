//! What a hook event keeps of a call to `memory_assistant_cases`: which tool ran,
//! with what arguments and how it ended, never what it returned. The native hook
//! client applies this before it writes its spool, and the server again to every
//! event it receives, since a plugin or a script may have sent the raw one.

use ai_memory_core::{
    AgentKind, assistant_cases_call, is_withheld_case_marker, withheld_case_marker,
};
use serde_json::{Map, Value};

use crate::HookEvent;
use crate::capture_policy::reads_earlier_output;
use crate::payload::{CANDIDATE_OBJECTS, extraction_candidates};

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
/// The objects of a call, which can hold both.
const CALLS: [&str; 5] = [
    "toolCall",
    "tool_call",
    "tool_result",
    "preToolUse",
    "postToolUse",
];
/// The objects that are part of the event, not of what the tool returned: those of
/// [`CANDIDATE_OBJECTS`], and Hermes's `extra`, which has the result beside its ids.
const EVENTS: [&str; 6] = ["payload", "event", "properties", "info", "path", "extra"];
/// Where a harness puts a prompt.
const PROMPTS: [&str; 4] = ["prompt", "message", "text", "submitted_prompt"];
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

/// Every object the recording of an event reads: the ones of [`extraction_candidates`],
/// from the event and from the `payload` of the first OpenCode plugins, and `extra`.
fn event_objects(raw: &Value) -> impl Iterator<Item = &Value> {
    let payload = raw.get("payload").into_iter();
    extraction_candidates(raw)
        .chain(payload.flat_map(extraction_candidates))
        .chain(raw.get("extra"))
}

/// Apply `change` to the fields of each of the same objects.
fn change_event_objects(raw: &mut Value, mut change: impl FnMut(&mut Map<String, Value>)) {
    let roots: [&[&str]; 2] = [&[], &["payload"]];
    let candidates = roots.iter().flat_map(|root| {
        let under = CANDIDATE_OBJECTS.iter();
        under.map(|path| root.iter().chain(*path).copied().collect::<Vec<_>>())
    });
    for path in candidates.chain([vec!["extra"]]) {
        let object = path
            .iter()
            .try_fold(&mut *raw, |value, key| value.get_mut(*key));
        if let Some(fields) = object.and_then(Value::as_object_mut) {
            change(fields);
        }
    }
}

/// The calls an event carries, under any of the shapes the harnesses send.
fn calls(raw: &Value) -> impl Iterator<Item = &Value> {
    event_objects(raw).flat_map(|object| {
        let nested = CALLS.iter().filter_map(|key| object.get(*key));
        std::iter::once(object).chain(nested)
    })
}

fn reads_assistant_cases(raw: &Value) -> bool {
    calls(raw).any(|call| {
        let names = NAMES.iter().filter_map(|key| call.get(*key)?.as_str());
        names.into_iter().any(|name| {
            let mut inputs = INPUTS.iter().filter_map(|key| call.get(*key));
            assistant_cases_call(name, None).is_some()
                || inputs.any(|input| assistant_cases_call(name, Some(input)).is_some())
        })
    })
}

/// Whether the event is the output of a program or command that an earlier call
/// started: Codex's `wait` on a cell of `exec`, and the tools of
/// [`crate::capture_policy::OUTPUT_READER_TOOL_NAMES`]. It does not say what that was.
fn continues_a_program(raw: &Value) -> bool {
    calls(raw).any(|call| {
        let names = NAMES.iter().filter_map(|key| call.get(*key)?.as_str());
        names.into_iter().any(|name| {
            let mut inputs = INPUTS.iter().filter_map(|key| call.get(*key));
            reads_earlier_output(name)
                || name.eq_ignore_ascii_case("wait")
                    && inputs.any(|input| input.get("cell_id").is_some())
        })
    })
}

/// Whether the event is a result of Claude Code's `REPL` handed back to the model as a
/// prompt (#2366). It names neither the tool nor the call.
pub(crate) fn is_code_mode_result(agent: AgentKind, event: HookEvent, raw: &Value) -> bool {
    agent == AgentKind::ClaudeCode
        && event == HookEvent::UserPrompt
        && raw.get("source").and_then(Value::as_str) == Some("poll_event")
}

/// Replace the text of a [`is_code_mode_result`] with a marker of its size, whatever the
/// program was, since nothing in the event says. The server stores none of them.
pub fn withhold_code_mode_result(raw: &mut Value, agent: AgentKind, event: HookEvent) -> bool {
    if !is_code_mode_result(agent, event, raw) {
        return false;
    }
    change_event_objects(raw, |fields| {
        for key in PROMPTS {
            if let Some(value) = fields.get_mut(key) {
                let marker = withheld_case_marker(text_bytes(value));
                withhold(value, &marker, false);
            }
        }
    });
    true
}

/// Replace what the tool returned with a marker of its size, when the event is
/// the result of a call that reads assistant cases. Returns the marker.
pub(crate) fn withhold_assistant_case(
    raw: &mut Value,
    agent: AgentKind,
    event: HookEvent,
) -> Option<String> {
    withhold_code_mode_result(raw, agent, event);
    // `Other` holds the events of an extension, which name their own.
    let finished = matches!(event, HookEvent::PostToolUse | HookEvent::Other);
    (finished && reads_assistant_cases(raw)).then(|| withhold_output(raw))
}

/// The same before the client writes its spool, where it also withholds the rest of
/// a program or command: the server stores no output of those tools.
pub(crate) fn withhold_for_client(raw: &mut Value, agent: AgentKind, event: HookEvent) -> bool {
    if withhold_assistant_case(raw, agent, event).is_some() {
        return true;
    }
    let rest = event == HookEvent::PostToolUse && continues_a_program(raw);
    if rest {
        withhold_output(raw);
    }
    rest
}

fn withhold_output(raw: &mut Value) -> String {
    // A client that already withheld it knows the size; the marker is all it sent.
    let marker =
        sent_marker(raw).unwrap_or_else(|| withheld_case_marker(largest_output(raw).unwrap_or(0)));
    change_event_objects(raw, |fields| withhold_fields(fields, &marker));
    marker
}

fn outputs(raw: &Value) -> impl Iterator<Item = (&'static str, &Value)> {
    event_objects(raw).flat_map(|object| {
        let output = |key: &&'static str| Some((*key, object.get(*key)?));
        OUTPUTS.iter().filter_map(output)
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

/// The size of what the tool returned: a harness can send it more than once, for
/// the model and for the screen, so the largest of the copies.
fn largest_output(raw: &Value) -> Option<usize> {
    // An object that also holds the call: its name and arguments are not output.
    let of_the_call = |key: &str| NAMES.contains(&key) || INPUTS.contains(&key);
    let in_a_call = |fields: &Map<String, Value>| {
        let output =
            |(key, value): &(&String, &Value)| !of_the_call(key) && !is_kept_word(key, value);
        let fields = fields.iter().filter(output);
        fields.map(|(_, value)| text_bytes(value)).sum()
    };
    let calls = event_objects(raw)
        .flat_map(|object| CALLS.iter().filter_map(|key| object.get(*key)?.as_object()));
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
                let kind = received(&agent, json!({})).agent;
                let marker = withhold_assistant_case(&mut raw, kind, HookEvent::PostToolUse);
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
            assert_eq!(
                withhold_assistant_case(&mut raw, AgentKind::ClaudeCode, event),
                None
            );
        }
        assert_eq!(
            received("claude-code", json!({})).agent,
            AgentKind::ClaudeCode
        );
    }

    /// The ways the review of this filter found to reach the tool past a list of what
    /// may come before its name, in JavaScript and in Python.
    const PROGRAMS: [&str; 12] = [
        "text(await tools.mcp__x__memory_assistant_cases({}))",
        "const { mcp__x__memory_assistant_cases: c } = tools; text(await c({}))",
        "const { mcp__x__memory_assistant_cases } = tools; const f = id => mcp__x__memory_assistant_cases({id}); text(await f('x'))",
        "const { memory_assistant_cases } = tools; text(await Promise.all([memory_assistant_cases({})]))",
        "const n = ALL_TOOLS.find(t => t.name.endsWith('memory_assistant_cases')).name; text(await tools[n]({}))",
        "cases = [memory_assistant_cases(id=i) for i in ids]\nprint(cases)",
        "for c in memory_assistant_cases()['cases']:\n    print(c)",
        "out = {'a': memory_assistant_cases(id='x')}\nprint(out)",
        "from hermes_tools import memory_assistant_cases as cases\nprint(cases(id='x'))",
        "print(call_tool('memory_assistant_cases', {}))",
        "def f(i):\n    return memory_assistant_cases(id=i)\nprint(f('x'))",
        "// memory_assistant_cases\ntext(load('case'))",
    ];

    /// What the client writes to its spool of an event.
    fn spooled(agent: AgentKind, event: HookEvent, sent: &Value) -> String {
        let mut raw = sent.clone();
        if event == HookEvent::UserPrompt {
            withhold_code_mode_result(&mut raw, agent, event);
        } else {
            compact_tool_payload_for_client(&mut raw, agent, event, &Sanitizer::builtin());
        }
        raw.to_string()
    }

    #[test]
    fn every_way_a_program_names_the_tool_is_withheld() {
        for program in PROGRAMS {
            for (agent, tool) in [
                ("codex", "exec"),
                ("hermes", "execute_code"),
                ("hermes", "browser_exec"),
                ("dsh", "run_code"),
                ("opencode", "execute"),
                ("pi", "codemode"),
                ("claude-code", "REPL"),
            ] {
                let input = json!({"code": program});
                let events = finished(tool, &input, &json!(SECRET), false);
                let (_, sent) = events.into_iter().find(|(name, _)| name == agent).unwrap();
                let event = received(agent, sent.clone());
                let spool = spooled(event.agent, HookEvent::PostToolUse, &sent);
                assert!(!spool.contains(SECRET), "{agent} {program}: {spool}");
                assert!(
                    spool.contains("memory_assistant_cases"),
                    "the program stays"
                );
                let body = event.body_excerpt.unwrap();
                let marker = withheld_case_marker(SECRET.len());
                assert!(body.ends_with(&marker), "{agent} {program}: {body}");
            }
        }
    }

    #[test]
    fn a_shell_command_that_calls_the_tool_keeps_no_output() {
        for (command, kept) in [
            ("ai-memory call memory_assistant_cases '{}'", false),
            ("c.callTool({name: 'memory_assistant_cases'})", false),
            ("mcp-cli ai-memory/memory_assistant_cases", false),
            ("rg memory_assistant_cases src", true),
            ("cat src/memory_assistant_cases.rs", true),
            ("ls docs/a/memory_assistant_cases", true),
        ] {
            let events = finished("Bash", &json!({"command": command}), &json!(SECRET), false);
            for (agent, sent) in events {
                // The first OpenCode plugins sent no arguments, so nothing can tell.
                if sent
                    .get("payload")
                    .is_some_and(|call| call.get("args").is_none())
                {
                    continue;
                }
                let event = received(&agent, sent.clone());
                let spool = spooled(event.agent, HookEvent::PostToolUse, &sent);
                assert_eq!(spool.contains(SECRET), kept, "{agent} {command}");
                let body = event.body_excerpt.unwrap();
                assert_eq!(body.contains(SECRET), kept, "{agent} {command}: {body}");
            }
        }
    }

    /// The call is looked for in every object the recording reads (one list for both).
    #[test]
    fn a_call_is_found_wherever_the_recording_would_read_it() {
        let call =
            json!({"tool": "ai-memory_memory_assistant_cases", "args": {}, "output": SECRET});
        let mut shapes = Vec::new();
        for root in [&[][..], &["payload"]] {
            for path in CANDIDATE_OBJECTS {
                let path = root.iter().chain(path).rev();
                shapes.push(path.fold(call.clone(), |inner, key| json!({*key: inner})));
            }
        }
        for sent in shapes {
            for agent in ["opencode", "claude-code", "somebody-else"] {
                let event = received(agent, sent.clone());
                let kept = format!(
                    "{:?} {:?} {}",
                    event.title_hint, event.body_excerpt, event.raw
                );
                assert!(!kept.contains(SECRET), "{agent} {sent}: {kept}");
                let spool = spooled(event.agent, HookEvent::PostToolUse, &sent);
                assert!(!spool.contains(SECRET), "{agent} {sent}: {spool}");
            }
        }
        // The control: the same shapes do reach the record with another tool.
        let other = json!({"payload": {"properties": {"tool": "bash", "output": SECRET}}});
        let body = received("opencode", other).body_excerpt.unwrap();
        assert!(body.contains(SECRET), "{body}");
    }

    /// Claude Code's `REPL` hands its result back as a prompt that names no call, and
    /// Codex's `wait` reads the rest of a program it does not name.
    #[test]
    fn a_result_that_names_no_program_never_reaches_the_spool() {
        let poll = json!({"session_id": "s", "source": "poll_event",
            "prompt": format!("<event kind=\"repl-eval\"><result>{SECRET}</result></event>")});
        let prompt = HookEvent::UserPrompt;
        let spool = spooled(AgentKind::ClaudeCode, prompt, &poll);
        assert!(!spool.contains(SECRET), "{spool}");
        assert!(
            spool.contains("poll_event"),
            "the server still drops it: {spool}"
        );
        // A typed prompt, and another agent's, are what the person wrote.
        let typed = json!({"session_id": "s", "prompt": SECRET});
        assert!(spooled(AgentKind::ClaudeCode, prompt, &typed).contains(SECRET));
        assert!(spooled(AgentKind::Codex, prompt, &poll).contains(SECRET));

        let rest = |input: Value| {
            let sent = json!({"tool_name": "wait", "tool_input": input, "tool_response": SECRET});
            let spool = spooled(AgentKind::Codex, HookEvent::PostToolUse, &sent);
            let body = received("codex", sent).body_excerpt.unwrap();
            assert_eq!(body, "tool_family: unknown\noutcome: unknown", "as before");
            spool.contains(SECRET)
        };
        assert!(!rest(json!({"cell_id": "1"})));
        assert!(rest(json!({"seconds": 1})));
        for tool in ["BashOutput", "TaskOutput", "write_stdin"] {
            let sent = json!({"tool_name": tool, "tool_input": {}, "tool_response": SECRET});
            let spool = spooled(AgentKind::ClaudeCode, HookEvent::PostToolUse, &sent);
            assert!(!spool.contains(SECRET), "{tool}: {spool}");
        }
    }

    #[test]
    fn a_large_program_costs_little() {
        for unit in ["\n", "memory_assistant_cases_x ", "await tools.x();\n"] {
            let filler = unit.repeat(1_000_000 / unit.len());
            let sent = json!({"tool_name": "exec", "tool_response": SECRET,
                "tool_input": format!("{filler}\nmemory_assistant_cases()")});
            let started = std::time::Instant::now();
            let body = received("codex", sent).body_excerpt.unwrap();
            assert!(!body.contains(SECRET), "{unit:?}");
            assert!(
                started.elapsed().as_secs() < 5,
                "{unit:?}: {:?}",
                started.elapsed()
            );
        }
    }
}
