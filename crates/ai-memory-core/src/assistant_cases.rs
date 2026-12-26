//! What a capture recognizes and keeps of `memory_assistant_cases`.
//!
//! The tool returns what a person asked the web assistant, which the server keeps
//! for a limited time and erases once analyzed. A capture has no such period, so
//! every path that stores a session replaces what the tool returned with a marker.
//! Which call is one is decided here alone: the hook server, the native hook
//! client, the import of native transcripts and the generated TypeScript plugins
//! (which embed the patterns and the names below) all ask this module.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::Value;

/// The name of the tool on the server.
pub const ASSISTANT_CASES_TOOL: &str = "memory_assistant_cases";

/// The name of the tool as an agent writes it, in lower case: bare, or after the
/// name of the server and any separator (`mcp__ai-memory__…`, `ai-memory_…`,
/// `@ai-memory/…`, `ai-memory.…`), whatever the server is called there. Read the
/// same by Rust and by JavaScript.
pub const ASSISTANT_CASES_TOOL_PATTERN: &str =
    r"^(?:[^\n]*[^a-z0-9\n])?memory[_-]assistant[_-]cases$";

/// The name of the tool as a whole word anywhere in a program, in lower case: called,
/// renamed, quoted or in a comment, with or without the name of the server. A program
/// has too many ways to reach a tool to list them, so one that only mentions it counts
/// too. An escaped line break inside a string (`\n`) ends a word. Nothing in it
/// repeats, so it is linear also where JavaScript backtracks.
pub const ASSISTANT_CASES_CODE_PATTERN: &str =
    r"(?:^|[^a-z0-9]|\\[nrtbfv])memory[_-]assistant[_-]cases(?:[^a-z0-9_$]|$)";

/// Tools that run a program which can call other tools (Code Mode), in lower case:
/// Codex and OpenClaw `exec`, OpenCode 2 `execute`, DSH and MiniMax Code `run_code`,
/// Hermes `execute_code` and `browser_exec`, Pi `codemode`, Claude Code `REPL`.
pub const CODE_MODE_TOOLS: [&str; 7] = [
    "exec",
    "execute",
    "run_code",
    "execute_code",
    "browser_exec",
    "codemode",
    "repl",
];
/// The arguments that hold a shell command, not a program, in any tool: some harnesses
/// name their shell `exec` or `execute`. A command that only mentions the tool, such as
/// a search for it, is not a call.
pub const SHELL_ARGUMENTS: [&str; 4] = ["command", "cmd", "CommandLine", "commands"];
/// What a shell command that names the tool also has when it calls it: the word `call`
/// or `callTool`, as in `ai-memory call …`, `tools/call` or `call_tool`; or the name
/// right after a server and one slash (`mcp-cli ai-memory/memory_assistant_cases`),
/// which a deeper path or a file with an extension is not. In lower case and linear,
/// like the pattern above.
pub const SHELL_CALL_PATTERN: &str = concat!(
    r"(?:^|[^a-z0-9])call(?:tool)?(?:[^a-z0-9]|$)",
    r#"|(?:^|[ \t\r\n"'`=(;|&])@?[a-z0-9][a-z0-9_.-]*/"#,
    r"memory[_-]assistant[_-]cases(?:[^a-z0-9_$./-]|$)",
);
/// Where a tool that calls another one names it, and where it names the server.
pub const WRAPPED_TOOL_ARGUMENTS: [&str; 5] = [
    "ToolName",
    "tool_name",
    "toolName",
    "tool",
    "recipient_name",
];
/// See [`WRAPPED_TOOL_ARGUMENTS`].
pub const WRAPPED_SERVER_ARGUMENTS: [&str; 4] =
    ["ServerName", "server_name", "serverName", "server"];

static TOOL: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(ASSISTANT_CASES_TOOL_PATTERN).ok());
static CODE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(ASSISTANT_CASES_CODE_PATTERN).ok());

static SHELL_CALL: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(SHELL_CALL_PATTERN).ok());

/// Whether `name` is the tool, under any server name.
#[must_use]
pub fn is_assistant_cases_tool(name: &str) -> bool {
    let name = name.trim().to_ascii_lowercase();
    TOOL.as_ref().is_none_or(|pattern| pattern.is_match(&name))
}

/// How a call can hand its result the text of a case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssistantCasesCall {
    /// The tool itself, or a generic MCP tool told to call it.
    Tool,
    /// A program or a shell command that calls it.
    Code,
}

/// Whether a call reads assistant cases. `input` is its arguments, or its program as
/// text where the harness sends no JSON.
#[must_use]
pub fn assistant_cases_call(name: &str, input: Option<&Value>) -> Option<AssistantCasesCall> {
    if is_assistant_cases_tool(name) {
        return Some(AssistantCasesCall::Tool);
    }
    let input = input?;
    if shell_calls_it(input) {
        return Some(AssistantCasesCall::Code);
    }
    if runs_programs(name) {
        return program_names_it(input).then_some(AssistantCasesCall::Code);
    }
    told_to_call_it(input).then_some(AssistantCasesCall::Tool)
}

/// Whether `name` is one of [`CODE_MODE_TOOLS`].
#[must_use]
pub fn runs_programs(name: &str) -> bool {
    CODE_MODE_TOOLS.contains(&name.trim().to_ascii_lowercase().as_str())
}

/// Whether any text of the arguments names the tool; the argument that holds the
/// program differs from one harness to the next.
fn program_names_it(input: &Value) -> bool {
    match input {
        Value::String(text) => {
            let text = text.to_ascii_lowercase();
            CODE.as_ref().is_none_or(|pattern| pattern.is_match(&text))
        }
        Value::Array(items) => items.iter().any(program_names_it),
        Value::Object(fields) => fields.iter().any(|(key, value)| {
            !SHELL_ARGUMENTS.contains(&key.as_str()) && program_names_it(value)
        }),
        _ => false,
    }
}

/// Whether the arguments hold a shell command that calls the tool. The words of a
/// command given as a list are read together.
fn shell_calls_it(input: &Value) -> bool {
    fn words(value: &Value, out: &mut String) {
        match value {
            Value::String(text) => {
                out.push_str(text);
                out.push(' ');
            }
            Value::Array(items) => items.iter().for_each(|item| words(item, out)),
            Value::Object(fields) => fields.values().for_each(|item| words(item, out)),
            _ => {}
        }
    }
    let mut commands = SHELL_ARGUMENTS.iter().filter_map(|key| input.get(*key));
    commands.any(|command| {
        let mut text = String::new();
        words(command, &mut text);
        text.make_ascii_lowercase();
        let says = |pattern: &Option<Regex>| pattern.as_ref().is_none_or(|p| p.is_match(&text));
        says(&CODE) && says(&SHELL_CALL)
    })
}

/// One tool for every MCP call, or for several calls at once, with the real one as
/// an argument: Antigravity's `call_mcp_tool`, Grok's `use_tool`, a batch. `name`
/// alone could be any argument, so it counts only beside a server.
fn told_to_call_it(input: &Value) -> bool {
    match input {
        Value::Array(items) => items.iter().any(told_to_call_it),
        Value::Object(fields) => {
            let text = |key: &&str| fields.get(*key).and_then(Value::as_str);
            let is = |key: &&str| text(key).is_some_and(is_assistant_cases_tool);
            WRAPPED_TOOL_ARGUMENTS.iter().any(&is)
                || WRAPPED_SERVER_ARGUMENTS
                    .iter()
                    .any(|key| text(key).is_some())
                    && is(&"name")
                || fields.values().any(told_to_call_it)
        }
        _ => false,
    }
}

const MARKER_START: &str = "[assistant case withheld; ";
const MARKER_END: &str = " bytes]";

/// What stands in the place of `bytes` bytes that the tool returned.
#[must_use]
pub fn withheld_case_marker(bytes: usize) -> String {
    format!("{MARKER_START}{bytes}{MARKER_END}")
}

/// Whether `text` is nothing but a marker, which a client already put there.
#[must_use]
pub fn is_withheld_case_marker(text: &str) -> bool {
    text.strip_prefix(MARKER_START)
        .and_then(|rest| rest.strip_suffix(MARKER_END))
        .is_some_and(|size| {
            (1..=20).contains(&size.len()) && size.bytes().all(|byte| byte.is_ascii_digit())
        })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn the_tool_is_known_under_every_name_an_agent_gives_it() {
        for name in [
            "memory_assistant_cases",
            "mcp__ai-memory__memory_assistant_cases",
            "mcp__plugin_ai-memory_ai-memory__memory_assistant_cases",
            "mcp__team-notes__memory_assistant_cases",
            "mcp_ai-memory_memory_assistant_cases",
            "mcp_ai_memory_memory_assistant_cases",
            "ai-memory_memory_assistant_cases",
            "ai-memory-memory_assistant_cases",
            "ai-memory__memory_assistant_cases",
            "ai-memory___memory_assistant_cases",
            "ai-memory.memory_assistant_cases",
            "ai-memory:memory_assistant_cases",
            "@ai-memory/memory_assistant_cases",
            "MCP: ai-memory/memory_assistant_cases",
            "mcp__AI-Memory__Memory_Assistant_Cases",
            "ai-memory-memory-assistant-cases",
            " memory_assistant_cases ",
        ] {
            assert!(is_assistant_cases_tool(name), "{name}");
        }
        for name in [
            "",
            "memory_assistant_cases_x",
            "mcp__ai-memory__memory_assistant_cases_x",
            "xmemory_assistant_cases",
            "memory_assistant_case",
            "assistant_cases",
            "mcp__memory_assistant_cases__read",
            "memory_query",
            "rg memory_assistant_cases src",
            "memory_assistant_cases\nread",
        ] {
            assert!(!is_assistant_cases_tool(name), "{name}");
        }
    }

    #[test]
    fn a_program_is_one_when_it_names_the_tool_anywhere() {
        let call = |name: &str, input: Value| assistant_cases_call(name, Some(&input));
        for program in [
            "const r = await tools.mcp__ai_memory__memory_assistant_cases({id}); text(r)",
            "await tools\n  .memory_assistant_cases ({})",
            "await tools['mcp__ai-memory__memory_assistant_cases']({})",
            "const { mcp__x__memory_assistant_cases: c } = tools; text(await c({}))",
            "const { memory_assistant_cases } = tools; const f = id => memory_assistant_cases({id})",
            "text(await Promise.all([memory_assistant_cases({})]))",
            "ALL_TOOLS.find(t => t.name.endsWith('memory_assistant_cases'))",
            "[memory_assistant_cases(id=i) for i in ids]",
            "for c in memory_assistant_cases()['cases']: print(c)",
            "out = {'a': memory_assistant_cases(id='x')}",
            "from hermes_tools import memory_assistant_cases as cases",
            "print(call_tool('memory_assistant_cases', {}))",
            "eval(\"x = 1\\nmemory_assistant_cases()\")",
            "// memory_assistant_cases",
            "await tools.exec_command({cmd: 'rg memory_assistant_cases src'})",
            "MCP__Notes__Memory_Assistant_Cases",
        ] {
            let code = Some(AssistantCasesCall::Code);
            for tool in CODE_MODE_TOOLS {
                assert_eq!(call(tool, json!(program)), code, "{tool} {program}");
                let input = json!({"options": {"timeout": 1}, "source": [program]});
                assert_eq!(call(tool, input), code, "{tool} {program}");
            }
            assert_eq!(call("REPL", json!({"code": program})), code);
        }
        for program in [
            "await tools.memory_assistant_cases_x({})",
            "await tools.my_memory_assistant_cases2({})",
            "await tools.xmemory_assistant_cases({})",
            "await tools.memory_assistant_cases$({})",
            "await tools.memory_query({query: 'assistant cases'})",
        ] {
            assert_eq!(call("exec", json!(program)), None, "{program}");
        }
    }

    #[test]
    fn a_shell_command_is_one_when_it_calls_the_tool() {
        let call = |name: &str, input: Value| assistant_cases_call(name, Some(&input));
        for command in [
            "ai-memory call memory_assistant_cases '{}' | jq .",
            "cd /x && ./ai-memory --quiet call 'memory_assistant_cases'",
            "curl -d '{\"method\":\"tools/call\",\"params\":{\"name\":\"memory_assistant_cases\"}}' $U",
            "python3 -c \"print(s.call_tool('memory_assistant_cases', {}))\"",
            "node -e \"c.callTool({name: 'memory_assistant_cases'})\"",
            "mcp-cli ai-memory/memory_assistant_cases",
            "mcp-cli '@team.notes/memory_assistant_cases' '{}'",
            "x=$(mcp-cli --tool=notes/memory_assistant_cases)",
        ] {
            let code = Some(AssistantCasesCall::Code);
            assert_eq!(call("Bash", json!({"command": command})), code, "{command}");
            assert_eq!(call("exec_command", json!({"cmd": command})), code);
            assert_eq!(
                call("exec", json!({"command": ["sh", "-c", command]})),
                code
            );
            assert_eq!(
                call("run_commands", json!({"commands": [{"command": command}]})),
                code
            );
        }
        let split = json!({"command": ["ai-memory", "call", "memory_assistant_cases"]});
        assert!(call("shell", split).is_some());
        for command in [
            "rg memory_assistant_cases src",
            "rg 'fn memory_assistant_cases(' src # callers",
            "ai-memory call memory_query '{}'",
            "ai-memory call memory_assistant_cases_x",
            "mcp-cli ai-memory/memory_assistant_cases_x",
            "cat src/memory_assistant_cases.rs",
            "ls docs/a/memory_assistant_cases",
            "ls /memory_assistant_cases ./memory_assistant_cases ../memory_assistant_cases",
            "cat src/memory_assistant_cases/mod.rs",
            "rg recalltool memory_assistant_cases",
        ] {
            assert_eq!(call("Bash", json!({"command": command})), None, "{command}");
            assert_eq!(call("exec", json!({"command": command})), None, "{command}");
        }
        // Text for a file is not a command.
        let content = "ai-memory call memory_assistant_cases";
        assert_eq!(call("Write", json!({"content": content})), None);
    }

    /// 1 MB of what a backtracking or repeated search is slow on.
    #[test]
    fn a_large_program_is_read_in_linear_time() {
        for (unit, reads) in [
            ("\n", false),
            ("memory_assistant_cases_", false),
            ("_memory_", false),
        ] {
            let filler = unit.repeat(1_000_000 / unit.len());
            let started = std::time::Instant::now();
            let call = |program: &str| assistant_cases_call("exec", Some(&json!(program)));
            assert_eq!(call(&filler).is_some(), reads, "{unit:?}");
            assert!(call(&format!("{filler} memory_assistant_cases()")).is_some());
            assert!(
                started.elapsed().as_secs() < 5,
                "{unit:?}: {:?}",
                started.elapsed()
            );
        }
    }

    #[test]
    fn a_generic_mcp_tool_is_one_when_told_to_call_it() {
        let input = |tool: &str| json!({"ServerName": "notes", "ToolName": tool, "Arguments": {}});
        let call = |name: &str, input: Value| assistant_cases_call(name, Some(&input));
        let tool = Some(AssistantCasesCall::Tool);
        assert_eq!(call("call_mcp_tool", input(ASSISTANT_CASES_TOOL)), tool);
        assert_eq!(call("call_mcp_tool", input("memory_query")), None);
        assert_eq!(
            call("mcp", json!({"tool": "notes_memory_assistant_cases"})),
            tool
        );
        let batch = json!({"tool_uses": [{"recipient_name": "functions.bash", "parameters": {}},
            {"recipient_name": "mcp__x__memory_assistant_cases", "parameters": {}}]});
        assert_eq!(call("parallel", batch), tool);
        // Without a server it is some other tool's argument.
        assert_eq!(call("lookup", json!({"name": ASSISTANT_CASES_TOOL})), None);
        assert_eq!(assistant_cases_call(ASSISTANT_CASES_TOOL, None), tool);
        assert_eq!(assistant_cases_call("exec", None), None);
    }

    #[test]
    fn only_a_whole_marker_is_one() {
        assert!(is_withheld_case_marker(&withheld_case_marker(0)));
        assert!(is_withheld_case_marker(&withheld_case_marker(usize::MAX)));
        let marker = withheld_case_marker(12);
        for text in [
            format!("{marker} and more"),
            format!("more {marker}"),
            "[assistant case withheld; the text bytes]".to_owned(),
            "[assistant case withheld;  bytes]".to_owned(),
            format!("[assistant case withheld; {} bytes]", "1".repeat(21)),
            String::new(),
        ] {
            assert!(!is_withheld_case_marker(&text), "{text}");
        }
    }
}
