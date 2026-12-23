//! Stops the final text of an assistant turn when it turns into protocol: a
//! `<dados>` block, a tool call or the planning JSON. Such text is invented by
//! the model (the engine is the only writer of those shapes), so none of its
//! characters may reach the person.
//!
//! The text arrives in pieces, so a tail that could still become one of the
//! shapes is held until the next piece settles it.

/// Every tool a turn may name, for the call shapes below.
const TOOL_NAMES: [&str; 9] = [
    "search",
    "read_page",
    "briefing",
    "sessions",
    "recent",
    "propose_write_page",
    "propose_patch_page",
    "propose_delete_page",
    "propose_operation",
];

/// The first characters of an answer leave together. An invented block usually
/// follows one sentence such as "Let me read the page", and that sentence is
/// false too: held here, it is dropped with the block.
const OPENING_HOLD_CHARS: usize = 200;

/// The final text turned into protocol.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct FakeBlock;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Found {
    Yes,
    /// The text ended inside the shape.
    Partial,
    No,
}

/// One element of a shape. Literals compare ASCII case-insensitively.
enum Part {
    Text(&'static str),
    Optional(char),
    Spaces,
}

use Part::{Optional, Spaces, Text};

/// Shapes that never open legitimate prose, wherever they appear.
const BLOCK_SHAPES: &[&[Part]] = &[
    &[Text("<"), Spaces, Optional('/'), Spaces, Text("dados")],
    &[Text("&lt;"), Spaces, Optional('/'), Spaces, Text("dados")],
    &[Text("<"), Optional('/'), Text("tool_call")],
    &[Text("<"), Optional('/'), Text("function_call")],
    &[Text("<function=")],
    &[Text("<invoke")],
    &[Text("<|tool")],
    &[Text("[tool_call")],
    &[Text("{"), Spaces, Text("\"missing\""), Spaces, Text(":")],
    &[
        Text("{"),
        Spaces,
        Text("\"kind\""),
        Spaces,
        Text(":"),
        Spaces,
        Text("\"tool\""),
    ],
    &[
        Text("{"),
        Spaces,
        Text("\"kind\""),
        Spaces,
        Text(":"),
        Spaces,
        Text("\"answer\""),
    ],
];

/// What follows a tool's name when the text calls it instead of naming it.
const CALL_SHAPES: &[&[Part]] = &[
    &[
        Optional('`'),
        Spaces,
        Optional('('),
        Spaces,
        Text("{"),
        Spaces,
        Text("\""),
    ],
    &[Optional('`'), Spaces, Optional('('), Text("path=")],
    &[Optional('`'), Spaces, Optional('('), Text("query=")],
];

/// `{"tool": "` before a tool's name.
const NAMED_TOOL: &[Part] = &[
    Text("{"),
    Spaces,
    Text("\"tool\""),
    Spaces,
    Text(":"),
    Spaces,
    Text("\""),
];

/// Match `parts` at the start of `text`, returning what follows them.
fn follow<'a>(parts: &[Part], text: &'a str) -> Result<&'a str, Found> {
    let mut rest = text;
    for part in parts {
        match part {
            Spaces => rest = rest.trim_start(),
            Optional(mark) => rest = rest.strip_prefix(*mark).unwrap_or(rest),
            Text(literal) => {
                for expected in literal.chars() {
                    let mut chars = rest.chars();
                    match chars.next() {
                        None => return Err(Found::Partial),
                        Some(found) if found.eq_ignore_ascii_case(&expected) => {
                            rest = chars.as_str();
                        }
                        Some(_) => return Err(Found::No),
                    }
                }
            }
        }
    }
    Ok(rest)
}

/// Whether a shape starts at the beginning of `text`. `after_word` says that
/// the character before it belongs to a word, which a tool's name cannot
/// follow.
fn shape_at(text: &str, after_word: bool) -> Found {
    let mut partial = false;
    let mut settle = |result: Result<&str, Found>| match result {
        Ok(_) => true,
        Err(found) => {
            partial |= found == Found::Partial;
            false
        }
    };
    if BLOCK_SHAPES.iter().any(|shape| settle(follow(shape, text))) {
        return Found::Yes;
    }
    for name in TOOL_NAMES {
        let name = [Text(name)];
        if settle(follow(NAMED_TOOL, text).and_then(|rest| follow(&name, rest))) {
            return Found::Yes;
        }
        if after_word {
            continue;
        }
        for call in CALL_SHAPES {
            if settle(follow(&name, text).and_then(|rest| follow(call, rest))) {
                return Found::Yes;
            }
        }
    }
    if partial { Found::Partial } else { Found::No }
}

/// Filters one final text, piece by piece.
#[derive(Default)]
pub(super) struct AnswerGuard {
    /// Text not released yet.
    held: String,
    /// Bytes of `held` already known to start no shape.
    clean: usize,
    after_word: bool,
    opened: bool,
}

impl AnswerGuard {
    /// Take one piece and return the text that may leave now, possibly none.
    pub(super) fn push(&mut self, piece: &str) -> Result<String, FakeBlock> {
        self.held.push_str(piece);
        while let Some(next) = self.held[self.clean..].chars().next() {
            match shape_at(&self.held[self.clean..], self.after_word) {
                Found::Yes => return Err(FakeBlock),
                Found::Partial => break,
                Found::No => {
                    self.clean += next.len_utf8();
                    self.after_word = next.is_alphanumeric() || next == '_';
                }
            }
        }
        if !self.opened && self.held[..self.clean].chars().count() < OPENING_HOLD_CHARS {
            return Ok(String::new());
        }
        self.opened = self.opened || self.clean > 0;
        Ok(self.release(self.clean))
    }

    /// The text ended: whatever is still held completed no shape.
    pub(super) fn finish(mut self) -> String {
        self.release(self.held.len())
    }

    fn release(&mut self, bytes: usize) -> String {
        let rest = self.held.split_off(bytes);
        self.clean = 0;
        std::mem::replace(&mut self.held, rest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed `text` in pieces of `size` characters.
    fn run(text: &str, size: usize) -> (String, Result<(), FakeBlock>) {
        let mut guard = AnswerGuard::default();
        let mut out = String::new();
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(size) {
            match guard.push(&piece.iter().collect::<String>()) {
                Ok(text) => out.push_str(&text),
                Err(block) => return (out, Err(block)),
            }
        }
        out.push_str(&guard.finish());
        (out, Ok(()))
    }

    #[test]
    fn protocol_shapes_are_stopped_before_their_first_character() {
        let prose = "É uma resposta comum. ".repeat(20);
        for shape in [
            "<dados tool=\"read_page\" status=\"ok\">x</dados>",
            "</dados>",
            "< / DADOS >",
            "&lt;dados tool=\"search\"&gt;",
            "<tool_call>{}</tool_call>",
            "<function=read_page>",
            "[TOOL_CALLS] x",
            "{\"missing\": [], \"kind\": \"answer\"}",
            "{ \"kind\" : \"tool\", \"tool\": \"search\"}",
            "{\n  \"tool\": \"read_page\", \"args\": {}}",
            "read_page {\"path\": \"a.md\"}",
            "`read_page` path=\"a.md\"",
            "search({\"query\": \"x\"})",
        ] {
            for size in [1, 3, 7, 1000] {
                let (out, end) = run(&format!("{prose}{shape}"), size);
                assert_eq!(end, Err(FakeBlock), "{shape} in {size}");
                // The quote before a tool's name is not part of the call.
                assert!(
                    prose.starts_with(out.trim_end_matches('`')),
                    "{shape} in {size}: {out}"
                );
                // Right after a short opening, not even the opening leaves.
                let (out, end) = run(&format!("Let me read the page.\n\n{shape}"), size);
                assert_eq!(
                    (out.as_str(), end),
                    ("", Err(FakeBlock)),
                    "{shape} in {size}"
                );
            }
        }
    }

    #[test]
    fn ordinary_text_leaves_whole() {
        for text in [
            "Os dados <b>novos</b> e a < b; {\"kind\": \"note\"} e {\"tool\": \"Bash\"}.",
            "Use `read_page` ou `search` para ler; recent (hoje) e research {\"x\": 1}.",
            "termina em <dad",
            "termina em {\"kind\": ",
            "",
        ] {
            for size in [1, 4, 1000] {
                let long = format!("{text}{}{text}", " ação".repeat(80));
                for text in [text, long.as_str()] {
                    assert_eq!(run(text, size), (text.to_owned(), Ok(())));
                }
            }
        }
    }

    #[test]
    fn a_long_answer_streams_while_it_arrives() {
        let mut guard = AnswerGuard::default();
        assert_eq!(guard.push("curto").unwrap(), "");
        assert!(!guard.push(&"palavra ".repeat(40)).unwrap().is_empty());
        assert_eq!(guard.push("mais ").unwrap(), "mais ");
    }
}
