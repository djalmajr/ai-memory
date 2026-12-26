//! What a capture recognizes and keeps of `memory_assistant_cases`.
//!
//! The tool returns what a person asked the web assistant, which the server keeps
//! for a limited time and erases once analyzed. A capture has no such period, so
//! every path that stores a session replaces what the tool returned with a marker.
//! Which call is one is decided here alone: the hook server, the native hook
//! client, the import of native transcripts and the generated TypeScript plugins
//! (which embed the two patterns) all ask this module.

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

/// The tool named by a program: a member (`tools.mcp__x__…`), an index
/// (`tools["…"]`), a call, or a quoted name with its server. A name that is only
/// part of another string, such as a search for it, is not one. In lower case, and
/// read the same by Rust and by JavaScript.
pub const ASSISTANT_CASES_CODE_PATTERN: &str = concat!(
    r"\.\s*(?:[a-z0-9_$]*_)?memory_assistant_cases(?:[^a-z0-9_$]|$)",
    r#"|\[\s*["'`](?:[^"'`\s]*[^a-z0-9"'`\s])?memory[_-]assistant[_-]cases["'`]"#,
    r#"|["'`][^"'`\s]*[^a-z0-9"'`\s]memory[_-]assistant[_-]cases["'`]"#,
    r"|(?:^|[;{}(,=\n]|\bawait|\breturn)\s*(?:[a-z0-9_$]*_)?memory_assistant_cases\s*\(",
);

/// Tools that run a program which can call other tools (Code Mode), and the
/// arguments that hold it. A shell is not one: its text only mentions names.
pub const CODE_MODE_TOOLS: [&str; 4] = ["exec", "execute", "run_code", "execute_code"];
/// See [`CODE_MODE_TOOLS`].
pub const CODE_MODE_ARGUMENTS: [&str; 4] = ["code", "input", "script", "source"];

static TOOL: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(ASSISTANT_CASES_TOOL_PATTERN).ok());
static CODE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(ASSISTANT_CASES_CODE_PATTERN).ok());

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
    /// A program that calls it.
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
    if CODE_MODE_TOOLS.contains(&name.trim().to_ascii_lowercase().as_str()) {
        let program = input.as_str().or_else(|| {
            let argument = |key: &&str| input.get(*key).and_then(Value::as_str);
            CODE_MODE_ARGUMENTS.iter().find_map(argument)
        })?;
        let program = program.to_ascii_lowercase();
        let reads = CODE
            .as_ref()
            .is_none_or(|pattern| pattern.is_match(&program));
        return reads.then_some(AssistantCasesCall::Code);
    }
    // One tool for every MCP call, with the real one as an argument: Antigravity's
    // `call_mcp_tool` and the like. `name` alone could be any argument, so it
    // counts only beside a server.
    let text = |keys: &[&str]| {
        keys.iter()
            .find_map(|key| input.get(*key).and_then(Value::as_str))
    };
    let named = text(&["ToolName", "tool_name", "toolName", "tool"]).or_else(|| {
        text(&["ServerName", "server_name", "serverName", "server"])?;
        text(&["name"])
    })?;
    is_assistant_cases_tool(named).then_some(AssistantCasesCall::Tool)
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
    fn a_program_is_one_only_when_it_calls_the_tool() {
        let call = |name: &str, input: Value| assistant_cases_call(name, Some(&input));
        for program in [
            "const r = await tools.mcp__ai_memory__memory_assistant_cases({id}); text(r)",
            "await tools\n  .memory_assistant_cases ({})",
            "const f = tools.mcp__x__memory_assistant_cases; await f({})",
            "await tools['mcp__ai-memory__memory_assistant_cases']({})",
            "const n = `mcp__ai-memory__memory_assistant_cases`; await tools[n]({})",
            "print(memory_assistant_cases(id='x'))",
        ] {
            let code = Some(AssistantCasesCall::Code);
            assert_eq!(call("exec", json!(program)), code, "{program}");
            assert_eq!(call("run_code", json!({"code": program})), code);
            // The same text given to a shell, or as another argument, is only text.
            assert_eq!(call("bash", json!({"command": program})), None);
            assert_eq!(call("exec", json!({"command": program})), None);
        }
        for program in [
            "await tools.exec_command({cmd: 'rg memory_assistant_cases src'})",
            "await tools.exec_command({cmd: 'rg \"memory_assistant_cases\" src'})",
            "await tools.memory_assistant_cases_x({})",
            "await tools.memory_query({query: 'memory_assistant_cases'})",
            "await tools.exec_command({cmd: \"rg 'fn memory_assistant_cases(' src\"})",
        ] {
            assert_eq!(call("exec", json!(program)), None, "{program}");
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
