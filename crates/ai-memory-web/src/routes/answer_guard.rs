//! Stops the final text of an assistant turn when it turns into the engine's
//! own protocol: a `<dados>` block, a tool call as the catalog writes it, or
//! the planning JSON. Only the engine writes those, so in a final text they are
//! invented, and none of their characters may reach the person.
//!
//! An answer may legitimately show any of them, or something close: this
//! project's documentation, an XML tag, an API example. Those are quoted as
//! code, so nothing inside a code span or a code fence is judged, and outside
//! code only the exact shapes count.
//!
//! The text arrives in pieces, so a tail that could still become one of the
//! shapes is held until the next piece settles it.

/// Every tool a turn may name.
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

/// The keys of the planning JSON. One that is not here makes it another JSON.
const PLANNING_KEYS: [&str; 5] = ["missing", "kind", "tool", "args", "citations"];

/// The first characters of an answer leave together. An invented block usually
/// follows one sentence such as "Let me read the page", and that sentence is
/// false too: held here, it is dropped with the block.
const OPENING_HOLD_CHARS: usize = 200;

/// The final text turned into protocol.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct FakeBlock {
    /// The text before it that had not been released yet.
    pub(super) before: String,
    /// Whether the text before it is more than an opening sentence.
    pub(super) useful: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Found {
    Yes,
    /// The text ended inside the shape.
    Partial,
    No,
}

/// What follows `literal` at the start of `text`, compared ASCII
/// case-insensitively.
fn follow<'a>(literal: &str, text: &'a str) -> Result<&'a str, Found> {
    let mut rest = text.chars();
    for expected in literal.chars() {
        match rest.next() {
            None => return Err(Found::Partial),
            Some(found) if found.eq_ignore_ascii_case(&expected) => {}
            Some(_) => return Err(Found::No),
        }
    }
    Ok(rest.as_str())
}

/// The strongest of several alternatives.
fn any(found: impl IntoIterator<Item = Found>) -> Found {
    let mut best = Found::No;
    for found in found {
        match found {
            Found::Yes => return Found::Yes,
            Found::Partial => best = Found::Partial,
            Found::No => {}
        }
    }
    best
}

fn settled(result: Result<&str, Found>) -> Found {
    result.map_or_else(|found| found, |_| Found::Yes)
}

/// `<dados` with one of the attributes the engine writes, anywhere; the bare
/// tag, open or closed, only where a line starts.
fn data_block_at(text: &str, line_start: bool) -> Found {
    let with_attribute = follow("<dados", text).and_then(|rest| {
        let attributes = rest.trim_start();
        if attributes.is_empty() {
            return Err(Found::Partial);
        }
        if attributes.len() == rest.len() {
            return Err(Found::No);
        }
        match any(["tool=", "status=", "scope="].map(|name| settled(follow(name, attributes)))) {
            Found::Yes => Ok(attributes),
            found => Err(found),
        }
    });
    if line_start {
        any([
            settled(with_attribute),
            settled(follow("<dados>", text)),
            settled(follow("</dados>", text)),
        ])
    } else {
        settled(with_attribute)
    }
}

/// A tool's name and its JSON arguments, the way the catalog writes a call.
fn tool_call_at(text: &str) -> Found {
    any(TOOL_NAMES.map(|name| {
        settled(follow(name, text).and_then(|rest| {
            let rest = rest.trim_start_matches([' ', '\t']);
            let rest = rest.strip_prefix('(').unwrap_or(rest);
            let rest = follow("{", rest)?.trim_start();
            match any(["\"", "}"].map(|next| settled(follow(next, rest)))) {
                Found::Yes => Ok(rest),
                found => Err(found),
            }
        }))
    }))
}

/// The JSON string at the start of `text` and what follows it.
fn string_at(text: &str) -> Result<(&str, &str), Found> {
    let inner = follow("\"", text)?;
    let mut escaped = false;
    for (at, letter) in inner.char_indices() {
        match letter {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            '"' => return Ok((&inner[..at], &inner[at + 1..])),
            _ => {}
        }
    }
    Err(Found::Partial)
}

/// What follows the JSON value at the start of `text`. Brackets are only
/// counted: the caller asks which object this is, not whether it is valid.
fn after_value(text: &str) -> Result<&str, Found> {
    let mut rest = text;
    let mut depth = 0usize;
    loop {
        let Some(letter) = rest.chars().next() else {
            return Err(Found::Partial);
        };
        match letter {
            '"' => {
                rest = string_at(rest)?.1;
                if depth == 0 {
                    return Ok(rest);
                }
                continue;
            }
            '{' | '[' => depth += 1,
            '}' | ']' if depth == 0 => return Ok(rest),
            '}' | ']' => {
                depth -= 1;
                if depth == 0 {
                    return Ok(&rest[1..]);
                }
            }
            ',' if depth == 0 => return Ok(rest),
            _ => {}
        }
        rest = &rest[letter.len_utf8()..];
    }
}

/// One planning step, whatever the order of its keys: only the keys of a step,
/// and either a `kind` a step has beside another key, or a real tool with its
/// `args`.
fn planning_json_at(text: &str) -> Found {
    let step = || -> Result<(), Found> {
        let mut rest = follow("{", text)?.trim_start();
        let (mut keys, mut kind, mut tool, mut args) = (0, false, false, false);
        loop {
            let (key, after) = string_at(rest)?;
            if !PLANNING_KEYS.contains(&key) {
                return Err(Found::No);
            }
            let value = follow(":", after.trim_start())?.trim_start();
            let text = value
                .starts_with('"')
                .then(|| string_at(value))
                .transpose()?;
            let is_one_of = |names: &[&str]| text.is_some_and(|(text, _)| names.contains(&text));
            rest = after_value(value)?.trim_start();
            keys += 1;
            match key {
                "kind" if is_one_of(&["tool", "answer"]) => kind = true,
                "kind" => return Err(Found::No),
                "tool" => tool = is_one_of(&TOOL_NAMES),
                "args" => args = true,
                _ => {}
            }
            if (kind && keys > 1) || (tool && args) {
                return Ok(());
            }
            rest = follow(",", rest)?.trim_start();
        }
    };
    step().map_or_else(|found| found, |()| Found::Yes)
}

fn shape_at(text: &str, line_start: bool) -> Found {
    match text.chars().next() {
        Some('<') => data_block_at(text, line_start),
        Some('{') => planning_json_at(text),
        Some(_) if line_start => tool_call_at(text),
        _ => Found::No,
    }
}

/// The code the text is inside of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Code {
    /// A span opened by this many backticks. It ends with its line: a stray
    /// backtick must not switch the guard off for the rest of the answer.
    Span(usize),
    /// A fence opened by this mark, this many times.
    Fence(char, usize),
}

/// Filters one final text, piece by piece.
pub(super) struct AnswerGuard {
    /// Text not released yet.
    held: String,
    /// Bytes of `held` already known to start no shape.
    clean: usize,
    /// Nothing but indentation and list or quote marks since the line began.
    line_start: bool,
    /// Nothing but indentation or quote marks: only there a fence closes.
    bare: bool,
    number: ListNumber,
    code: Option<Code>,
    opened: bool,
}

/// How much of a list number, such as `1. `, the line has so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ListNumber {
    None,
    Digits,
    Closed,
}

impl Default for AnswerGuard {
    fn default() -> Self {
        Self {
            held: String::new(),
            clean: 0,
            line_start: true,
            bare: true,
            number: ListNumber::None,
            code: None,
            opened: false,
        }
    }
}

impl AnswerGuard {
    /// Take one piece and return the text that may leave now, possibly none.
    pub(super) fn push(&mut self, piece: &str) -> Result<String, FakeBlock> {
        self.held.push_str(piece);
        while let Some(next) = self.held[self.clean..].chars().next() {
            let rest = &self.held[self.clean..];
            if matches!(next, '`' | '~') {
                let run = rest.chars().take_while(|mark| *mark == next).count();
                if run == rest.len() {
                    // The run may go on in the next piece.
                    break;
                }
                self.code = self.code_after(next, run);
                self.clean += run;
                self.line_start = false;
                self.bare = false;
                self.number = ListNumber::None;
                continue;
            }
            if self.code.is_none() {
                match shape_at(rest, self.line_start) {
                    Found::Yes => {
                        let useful = self.opened || self.opening_is_long();
                        return Err(FakeBlock {
                            before: self.release(self.clean),
                            useful,
                        });
                    }
                    Found::Partial => break,
                    Found::No => {}
                }
            }
            self.clean += next.len_utf8();
            let number = match (self.number, next) {
                (ListNumber::None, '0'..='9') if self.line_start => ListNumber::Digits,
                (ListNumber::Digits, '0'..='9') => ListNumber::Digits,
                (ListNumber::Digits, '.' | ')') => ListNumber::Closed,
                _ => ListNumber::None,
            };
            self.bare = next == '\n' || (self.bare && (next.is_whitespace() || next == '>'));
            let numbered = std::mem::replace(&mut self.number, number) == ListNumber::Closed;
            if next == '\n' || (numbered && next.is_whitespace()) {
                self.line_start = true;
                if matches!(self.code, Some(Code::Span(_))) {
                    self.code = None;
                }
            } else if !(next.is_whitespace() || matches!(next, '>' | '-' | '*' | '+')) {
                self.line_start = false;
            }
        }
        if !self.opened && !self.opening_is_long() {
            return Ok(String::new());
        }
        self.opened = true;
        Ok(self.release(self.clean))
    }

    /// The text ended: whatever is still held completed no shape.
    pub(super) fn finish(mut self) -> String {
        self.release(self.held.len())
    }

    /// The code the text is in after `run` marks in a row.
    fn code_after(&self, mark: char, run: usize) -> Option<Code> {
        match self.code {
            None if self.line_start && run >= 3 => Some(Code::Fence(mark, run)),
            None if mark == '`' => Some(Code::Span(run)),
            Some(Code::Span(opened)) if mark == '`' && run == opened => None,
            Some(Code::Fence(opened, length)) if self.bare && mark == opened && run >= length => {
                None
            }
            code => code,
        }
    }

    fn opening_is_long(&self) -> bool {
        self.held[..self.clean].chars().count() >= OPENING_HOLD_CHARS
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

    /// Feed `text` in pieces of `size` characters: what was released, and what
    /// stopped it.
    fn run(text: &str, size: usize) -> (String, Option<FakeBlock>) {
        let mut guard = AnswerGuard::default();
        let mut out = String::new();
        let chars: Vec<char> = text.chars().collect();
        for piece in chars.chunks(size) {
            match guard.push(&piece.iter().collect::<String>()) {
                Ok(text) => out.push_str(&text),
                Err(block) => return (out, Some(block)),
            }
        }
        out.push_str(&guard.finish());
        (out, None)
    }

    #[test]
    fn the_engines_protocol_is_stopped_before_its_first_character() {
        let prose = "É uma resposta comum.\n".repeat(20);
        for shape in [
            "<dados tool=\"read_page\" status=\"ok\">x</dados>",
            "<DADOS\n status=\"ok\">",
            "<dados scope=\"current\">",
            "<dados>\ntexto",
            "</dados>",
            "> <dados>",
            "{\"missing\": [], \"kind\": \"answer\"}",
            "{ \"kind\" : \"tool\", \"tool\": \"search\"}",
            "{\n  \"tool\": \"read_page\", \"args\": {}}",
            // Any order of the keys.
            "{\"citations\": [\"a.md\"], \"kind\": \"answer\"}",
            "{\"args\": {\"path\": \"a}\\\".md\"}, \"tool\": \"read_page\", \"kind\": \"tool\"}",
            "{\"citations\": [], \"missing\": [\"x\"], \"kind\": \"answer\"}",
            "read_page {\"path\": \"a.md\"}",
            "- search ({\"query\": \"x\"})",
            "1. read_page {\"path\": \"a.md\"}",
            "12) search {\"query\": \"x\"}",
            "recent {}",
            // A stray backtick, or a span closed before, hides nothing.
            "um ` solto\n<dados tool=\"search\" status=\"ok\">",
            "`código` <dados tool=\"search\" status=\"ok\">",
            "> ```\n> código\n> ```\n<dados tool=\"search\" status=\"ok\">",
            "- item\n\n  ```\n  código\n  ```\n<dados tool=\"search\" status=\"ok\">",
            "```\n1. ```\nfim\n```\n<dados tool=\"search\" status=\"ok\">",
            "```\ncódigo\n```\n<dados tool=\"search\" status=\"ok\">",
        ] {
            let kept = |text: &str| {
                let marks = ["<dados", "<DADOS", "</dados", "{", "read_page", "search ("];
                !marks.iter().any(|mark| text.contains(mark))
            };
            for size in [1, 3, 7, 1000] {
                let (out, end) = run(&format!("{prose}{shape}"), size);
                let end = end.unwrap_or_else(|| panic!("{shape} in {size} got through"));
                let before = format!("{out}{}", end.before);
                assert!(before.starts_with(&prose), "{shape} in {size}: {before}");
                assert!(kept(&before), "{shape} in {size}: {before}");
                assert!(end.useful, "{shape} in {size}");
                // Right after a short opening, not even the opening leaves.
                let (out, end) = run(&format!("Let me read the page.\n\n{shape}"), size);
                assert_eq!(out, "", "{shape} in {size}");
                assert!(end.is_some_and(|end| !end.useful), "{shape} in {size}");
            }
        }
    }

    #[test]
    fn a_legitimate_answer_leaves_whole() {
        for text in [
            // From the review of 8f19553cc.
            "O resultado de cada ferramenta chega ao modelo dentro de um bloco `<dados>`.",
            "O laço é `for (let i = 0; i < dados.length; i++)`.",
            "O XML da nota começa em `<dadosNFe>`.",
            "Para entrar, envie:\n\n```http\nPOST /sessions\n{\"email\": \"a@b.c\"}\n```",
            "A busca é feita assim:\n\n```\nGET /search\n{\n  \"query\": {}\n}\n```",
            "curl -X POST https://api.test/search {\"q\": 1}",
            "O relatório devolve `{\"missing\": [\"cpf\"]}` quando falta um campo.",
            "Vou ler a página amanhã com a equipe.",
            "```json\n{\"name\": \"x\", \"kind\": \"tool\"}\n```",
            // XML and tags, in and out of code.
            "A nota abre com <dadosNFe> e fecha com </dadosNFe>.",
            "<dadosNFe>\n  <emit>1</emit>\n</dadosNFe>",
            "Preencha <dados do cliente> e envie.",
            "A tag <dados> guarda o corpo, e </dados> a fecha.",
            "```xml\n<dados>\n  <item/>\n</dados>\n```",
            "~~~xml\n<dados tool=\"x\">\n~~~",
            // JSON APIs without code marks.
            "A resposta é {\"missing\": [\"cpf\"]} quando falta um campo.",
            "O evento {\"kind\": \"tool\", \"name\": \"Bash\"} vem do cliente.",
            "Envie {\"tool\": \"Bash\", \"args\": {\"command\": \"ls\"}} ao servidor.",
            "Ele aceita {\"kind\": \"answer\"} sozinho.",
            "POST /sessions {\"email\": \"a@b.c\"}",
            // Lists with numbers.
            "1. ```json\n   {\"kind\": \"tool\", \"tool\": \"search\"}\n   ```\n2. Pronto.",
            "Em 2026. Depois, 3.5 search {\"q\": 1}",
            "```markdown\n1. ```json\n{\"kind\": \"tool\", \"tool\": \"search\"}\n```",
            "```markdown\n- ```json\n{\"kind\": \"tool\", \"tool\": \"search\"}\n```",
            "> ```json\n> {\"kind\": \"tool\", \"tool\": \"search\"}\n> ```\n\nPronto.",
            // Comparisons.
            "Pare quando i < dados.length, ou se total <dados.max.",
            "Se x < dados e y > 2, some.",
            // This project's own documentation.
            "Os resultados vêm como `<dados tool=\"search\" status=\"ok\">` e são escapados.",
            "O passo é ``{\"missing\": [], \"kind\": \"answer\", \"citations\": []}``.",
            "Exemplo:\n\n  ```json\n  {\"kind\": \"tool\", \"tool\": \"search\", \"args\": {}}\n  ```",
            "- `read_page {\"path\": \"a.md\"}` lê uma página.",
            "- read_page {path, workspace?, project?} — lê uma página.",
            "search e recent cobrem tudo; sessions (hoje) lista as sessões.",
            // Cut in the middle of what could have been a shape.
            "termina em <dad",
            "termina em {\"kind\": ",
            "termina em ``",
            "",
        ] {
            for size in [1, 4, 1000] {
                let long = format!("{text}\n{}\n{text}", " ação".repeat(80));
                for text in [text, long.as_str()] {
                    assert_eq!(run(text, size), (text.to_owned(), None), "in {size}");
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
