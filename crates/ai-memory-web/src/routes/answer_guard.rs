//! Stops the final text of an assistant turn when it turns into the engine's
//! own protocol: a `<dados>` block, a tool call as the catalog writes it, or
//! the planning JSON. Only the engine writes those, so in a final text they are
//! invented, and none of their characters may reach the person.
//!
//! An answer may legitimately show any of them, or something close: this
//! project's documentation, an XML tag, an API example. Those are quoted as
//! code, so nothing inside code is judged, and outside code only the exact
//! shapes count. What is code follows `CommonMark`, as the page that shows the
//! answer does: <https://spec.commonmark.org/0.31.2/#fenced-code-blocks>. A
//! fence taken for open when it is not would switch the guard off.
//!
//! The text arrives in pieces, so a tail that could still become one of the
//! shapes is held until the next piece settles it. A shape after a backtick is
//! held until its code span closes or its paragraph ends, and a line that may
//! open a backtick fence until that line ends. All other text leaves at once.

/// Every tool a turn may name.
const TOOL_NAMES: [&str; 10] = [
    "search",
    "read_page",
    "briefing",
    "sessions",
    "recent",
    "notices",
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

/// A block that holds other blocks, as `CommonMark` defines them.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Container {
    Quote,
    /// Its lines are indented by at least `width` columns. An `empty` one has
    /// only its mark so far, and a blank line ends it.
    Item {
        width: usize,
        empty: bool,
    },
}

/// The innermost block, when the next line may continue it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Leaf {
    None,
    Paragraph,
    /// A fence opened by this mark, this many times.
    Fence(char, usize),
}

/// The blocks open where a line starts.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Blocks {
    containers: Vec<Container>,
    leaf: Leaf,
}

/// What a line is.
struct Line {
    /// The blocks open after it.
    blocks: Blocks,
    /// The whole line is code or opens or closes a fence.
    code: bool,
    /// It goes on with the paragraph of the line before.
    continues: bool,
}

/// A place in a line, by column: a tab reaches the next multiple of four.
#[derive(Clone, Copy)]
struct Cursor<'a> {
    rest: &'a str,
    column: usize,
    /// Columns of a tab already passed that are still to be used.
    owed: usize,
}

impl<'a> Cursor<'a> {
    fn blanks(&self) -> usize {
        let mut column = self.column + self.owed;
        for letter in self.rest.chars() {
            match letter {
                ' ' => column += 1,
                '\t' => column += 4 - column % 4,
                _ => break,
            }
        }
        column - self.column
    }

    fn skip_blanks(&mut self, mut columns: usize) {
        while columns > 0 {
            if self.owed == 0 {
                self.owed = match self.rest.chars().next() {
                    Some(' ') => 1,
                    Some('\t') => 4 - self.column % 4,
                    _ => return,
                };
                self.rest = &self.rest[1..];
            }
            let used = self.owed.min(columns);
            self.owed -= used;
            self.column += used;
            columns -= used;
        }
    }

    /// Pass an ASCII mark of this many characters.
    fn skip_mark(&mut self, length: usize) {
        self.rest = &self.rest[length..];
        self.column += length;
    }

    /// The first character that is not blank, `None` on a blank line.
    /// `Err(Undecided)` when the text ends before it.
    fn mark(&self, end: bool) -> Result<Option<char>, Undecided> {
        first_mark(self.rest, end)
    }

    fn text(&self) -> &'a str {
        self.rest.trim_start_matches([' ', '\t'])
    }
}

/// The text received so far does not settle the question.
struct Undecided;

fn first_mark(text: &str, end: bool) -> Result<Option<char>, Undecided> {
    let text = text.trim_start_matches([' ', '\t']);
    match text.chars().next() {
        Some('\n') => Ok(None),
        Some('\r') if text.starts_with("\r\n") => Ok(None),
        Some('\r') if text.len() == 1 => end.then_some(None).ok_or(Undecided),
        Some(mark) => Ok(Some(mark)),
        None => end.then_some(None).ok_or(Undecided),
    }
}

/// How many times `mark` repeats at the start of `text`.
fn run_of(mark: char, text: &str, end: bool) -> Result<usize, Undecided> {
    let run = text.chars().take_while(|letter| *letter == mark).count();
    if run * mark.len_utf8() == text.len() && !end {
        return Err(Undecided);
    }
    Ok(run)
}

/// Whether the line holds nothing but `mark` and blanks, and how many marks.
fn only(mark: char, text: &str, end: bool) -> Result<Option<usize>, Undecided> {
    let mut count = 0;
    for (at, letter) in text.char_indices() {
        match letter {
            '\n' => return Ok(Some(count)),
            ' ' | '\t' => {}
            '\r' if matches!(&text[at + 1..], "" | "\n") || text[at + 1..].starts_with('\n') => {}
            letter if letter == mark => count += 1,
            _ => return Ok(None),
        }
    }
    end.then_some(Some(count)).ok_or(Undecided)
}

/// The length of the fence `text` opens. The rest of the line of a backtick
/// fence has no backtick: with one, the marks are a code span.
fn fence_at(mark: char, text: &str, end: bool) -> Result<Option<usize>, Undecided> {
    let run = run_of(mark, text, end)?;
    if run < 3 {
        return Ok(None);
    }
    if mark == '`' {
        match text[run..].find(['`', '\n']) {
            Some(at) if text[run + at..].starts_with('`') => return Ok(None),
            Some(_) => {}
            None if end => {}
            None => return Err(Undecided),
        }
    }
    Ok(Some(run))
}

/// The length of the list mark `text` starts with, and its number.
fn list_mark(text: &str, end: bool) -> Result<Option<(usize, Option<u32>)>, Undecided> {
    let digits = text.bytes().take_while(u8::is_ascii_digit).count();
    let (length, number) = match text[digits..].chars().next() {
        None if !end => return Err(Undecided),
        Some('-' | '+' | '*') if digits == 0 => (1, None),
        Some('.' | ')') if (1..=9).contains(&digits) => (digits + 1, text[..digits].parse().ok()),
        _ => return Ok(None),
    };
    match text[length..].chars().next() {
        None if !end => Err(Undecided),
        None | Some(' ' | '\t' | '\r' | '\n') => Ok(Some((length, number))),
        Some(_) => Ok(None),
    }
}

impl Blocks {
    /// What the line at the start of `text` is. With `end`, no more text comes.
    fn line(&self, text: &str, end: bool) -> Result<Line, Undecided> {
        let mut at = Cursor {
            rest: text,
            column: 0,
            owed: 0,
        };
        let mut containers = Vec::with_capacity(self.containers.len());
        for container in &self.containers {
            let mark = at.mark(end)?;
            containers.push(match container {
                Container::Quote if mark == Some('>') && at.blanks() <= 3 => {
                    at.skip_blanks(at.blanks());
                    at.skip_mark(1);
                    at.skip_blanks(1);
                    Container::Quote
                }
                Container::Item {
                    width,
                    empty: false,
                } if mark.is_none() => Container::Item {
                    width: *width,
                    empty: false,
                },
                Container::Item { width, .. } if mark.is_some() && at.blanks() >= *width => {
                    at.skip_blanks(*width);
                    Container::Item {
                        width: *width,
                        empty: false,
                    }
                }
                _ => break,
            });
        }
        let inside = containers.len() == self.containers.len();
        let line = |containers, leaf, code, continues| {
            Ok(Line {
                blocks: Self { containers, leaf },
                code,
                continues,
            })
        };
        if let (Leaf::Fence(mark, length), true) = (self.leaf, inside) {
            let closes = at.mark(end)? == Some(mark) && at.blanks() <= 3 && {
                let run = run_of(mark, at.text(), end)?;
                run >= length && first_mark(&at.text()[run..], end)?.is_none()
            };
            let leaf = if closes { Leaf::None } else { self.leaf };
            return line(containers, leaf, true, false);
        }
        // Until a new container opens, the line may belong to the paragraph.
        let mut paragraph = self.leaf == Leaf::Paragraph;
        loop {
            let Some(mark) = at.mark(end)? else {
                return line(containers, Leaf::None, false, false);
            };
            let indent = at.blanks();
            if indent >= 4 {
                break;
            }
            at.skip_blanks(indent);
            if mark == '>' {
                at.skip_mark(1);
                at.skip_blanks(1);
                containers.push(Container::Quote);
                paragraph = false;
                continue;
            }
            if matches!(mark, '`' | '~')
                && let Some(length) = fence_at(mark, at.rest, end)?
            {
                return line(containers, Leaf::Fence(mark, length), true, false);
            }
            let heading = mark == '#'
                && (1..=6).contains(&run_of('#', at.rest, end)?)
                && at
                    .rest
                    .trim_start_matches('#')
                    .starts_with([' ', '\t', '\r', '\n']);
            let rule = matches!(mark, '-' | '*' | '_')
                && only(mark, at.rest, end)?.is_some_and(|marks| marks >= 3);
            let underline = matches!(mark, '-' | '=')
                && paragraph
                && inside
                && first_mark(&at.rest[run_of(mark, at.rest, end)?..], end)?.is_none();
            if heading || rule || underline {
                return line(containers, Leaf::None, false, false);
            }
            let Some((length, number)) = list_mark(at.rest, end)? else {
                break;
            };
            let mut item = at;
            item.skip_mark(length);
            let empty = item.mark(end)?.is_none();
            // Only an item with text, and numbered 1, interrupts a paragraph.
            if paragraph && inside && (empty || number.is_some_and(|number| number != 1)) {
                break;
            }
            let blanks = match item.blanks() {
                blanks @ 1..=4 if !empty => blanks,
                _ => 1,
            };
            item.skip_blanks(blanks);
            containers.push(Container::Item {
                width: indent + length + blanks,
                empty,
            });
            at = item;
            paragraph = false;
        }
        if paragraph {
            // Inside its containers or not, the text goes on with it.
            return line(self.containers.clone(), Leaf::Paragraph, false, true);
        }
        if at.blanks() >= 4 {
            return line(containers, Leaf::None, true, false);
        }
        line(containers, Leaf::Paragraph, false, false)
    }
}

/// Where a place in the text of a paragraph is.
enum Place {
    /// In a code span that ends after this many bytes.
    Code(usize),
    Text,
}

/// Filters one final text, piece by piece.
pub(super) struct AnswerGuard {
    /// Text not released yet.
    held: String,
    /// Bytes of `held` already known to start no shape.
    clean: usize,
    /// Bytes of `held` known to be in a code span.
    span: usize,
    /// Nothing but indentation and list or quote marks since the line began.
    line_start: bool,
    number: ListNumber,
    blocks: Blocks,
    /// What the current line is, whether all of it is code. `None` where a
    /// line starts.
    line_is_code: Option<bool>,
    /// The runs of backticks of this paragraph that may open a code span: how
    /// long, and whether a backslash takes the first one away.
    runs: Vec<(usize, bool)>,
    /// An odd number of backslashes came just before.
    escaped: bool,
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
            span: 0,
            line_start: true,
            number: ListNumber::None,
            blocks: Blocks {
                containers: Vec::new(),
                leaf: Leaf::None,
            },
            line_is_code: None,
            runs: Vec::new(),
            escaped: false,
            opened: false,
        }
    }
}

impl AnswerGuard {
    /// Take one piece and return the text that may leave now, possibly none.
    pub(super) fn push(&mut self, piece: &str) -> Result<String, FakeBlock> {
        self.held.push_str(piece);
        self.advance(false)?;
        if !self.opened && !self.opening_is_long() {
            return Ok(String::new());
        }
        self.opened = true;
        Ok(self.release(self.clean))
    }

    /// The text ended: what is still held leaves, unless only the end showed
    /// that it is outside code.
    pub(super) fn finish(mut self) -> Result<String, FakeBlock> {
        self.advance(true)?;
        Ok(self.release(self.held.len()))
    }

    /// Judge the held text as far as it settles. With `end`, no more comes.
    fn advance(&mut self, end: bool) -> Result<(), FakeBlock> {
        while let Some(next) = self.held[self.clean..].chars().next() {
            let rest = &self.held[self.clean..];
            let code = match self.line_is_code {
                Some(code) => code,
                None => {
                    let Ok(line) = self.blocks.line(rest, end) else {
                        break;
                    };
                    if !line.continues {
                        self.runs.clear();
                    }
                    self.blocks = line.blocks;
                    self.line_is_code = Some(line.code);
                    line.code
                }
            };
            if code {
                match rest.find('\n') {
                    Some(at) => {
                        self.clean += at + 1;
                        self.start_line();
                    }
                    None => self.clean = self.held.len(),
                }
                continue;
            }
            let in_span = self.clean < self.span;
            if next == '`' {
                let Ok(run) = run_of('`', rest, end) else {
                    break;
                };
                if !in_span {
                    self.runs.push((run, self.escaped));
                }
                self.clean += run;
                self.line_start = false;
                self.number = ListNumber::None;
                self.escaped = false;
                continue;
            }
            let found = if in_span {
                Found::No
            } else {
                shape_at(rest, self.line_start)
            };
            if found == Found::Yes || (found == Found::Partial && !end) {
                match self.place(rest, end) {
                    Ok(Place::Code(length)) => {
                        self.span = self.clean + length;
                        self.runs.clear();
                        continue;
                    }
                    Ok(Place::Text) if found == Found::Yes => {
                        let useful = self.opened || self.opening_is_long();
                        return Err(FakeBlock {
                            before: self.release(self.clean),
                            useful,
                        });
                    }
                    Ok(Place::Text) | Err(Undecided) => break,
                }
            }
            self.clean += next.len_utf8();
            self.escaped = next == '\\' && !self.escaped;
            if next == '\n' {
                self.start_line();
                continue;
            }
            let number = match (self.number, next) {
                (ListNumber::None, '0'..='9') if self.line_start => ListNumber::Digits,
                (ListNumber::Digits, '0'..='9') => ListNumber::Digits,
                (ListNumber::Digits, '.' | ')') => ListNumber::Closed,
                _ => ListNumber::None,
            };
            let numbered = std::mem::replace(&mut self.number, number) == ListNumber::Closed;
            if numbered && next.is_whitespace() {
                self.line_start = true;
            } else if !(next.is_whitespace() || matches!(next, '>' | '-' | '*' | '+')) {
                self.line_start = false;
            }
        }
        Ok(())
    }

    fn start_line(&mut self) {
        self.line_is_code = None;
        self.line_start = true;
        self.number = ListNumber::None;
        self.escaped = false;
    }

    /// Whether `rest`, the held text not judged yet, starts in a code span. A
    /// run of backticks opens one only when a run as long follows in the same
    /// paragraph; without it, a stray backtick hides nothing.
    fn place(&self, rest: &str, end: bool) -> Result<Place, Undecided> {
        let mut runs = self.runs.as_slice();
        while let [(length, escaped), after @ ..] = runs {
            runs = after;
            let length = length - usize::from(*escaped);
            if length == 0 {
                continue;
            }
            if let Some(closer) = runs.iter().position(|(run, _)| *run == length) {
                runs = &runs[closer + 1..];
            } else if let Some(closer) = self.closer(rest, length, end)? {
                return Ok(Place::Code(closer));
            }
        }
        Ok(Place::Text)
    }

    /// Where the next run of exactly `length` backticks ends in the rest of
    /// this paragraph.
    fn closer(&self, rest: &str, length: usize, end: bool) -> Result<Option<usize>, Undecided> {
        let mut blocks = self.blocks.clone();
        let mut at = 0;
        loop {
            match rest[at..].find(['`', '\n']) {
                Some(found) if rest[at + found..].starts_with('`') => {
                    at += found;
                    let run = run_of('`', &rest[at..], end)?;
                    at += run;
                    if run == length {
                        return Ok(Some(at));
                    }
                }
                Some(found) => {
                    at += found + 1;
                    if blocks.leaf != Leaf::Paragraph {
                        return Ok(None);
                    }
                    let line = blocks.line(&rest[at..], end)?;
                    if !line.continues {
                        return Ok(None);
                    }
                    blocks = line.blocks;
                }
                None if end => return Ok(None),
                None => return Err(Undecided),
            }
        }
    }

    fn opening_is_long(&self) -> bool {
        self.held[..self.clean].chars().count() >= OPENING_HOLD_CHARS
    }

    fn release(&mut self, bytes: usize) -> String {
        let rest = self.held.split_off(bytes);
        self.clean = 0;
        self.span = self.span.saturating_sub(bytes);
        std::mem::replace(&mut self.held, rest)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use ai_memory_test_support::prop::{Gen, check};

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
        match guard.finish() {
            Ok(text) => out.push_str(&text),
            Err(block) => return (out, Some(block)),
        }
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

    // Mutation captured: a guard that holds a paragraph, or code, until it ends.
    #[test]
    fn only_a_doubtful_shape_or_an_opening_fence_waits() {
        let mut guard = AnswerGuard::default();
        guard.push(&"palavra ".repeat(40)).unwrap();
        for (piece, left) in [
            ("um ` solto ", "um ` solto "),
            ("e segue\n", "e segue\n"),
            ("- item ", "- item "),
            ("com `código", "com `código"),
            ("` e fim\r\n", "` e fim\r\n"),
            // The line that opens a backtick fence, until it ends.
            ("```json", ""),
            ("\n{\"kind\": \"tool\", ", "```json\n{\"kind\": \"tool\", "),
            ("<dados tool=", "<dados tool="),
            ("\n```\nfim ", "\n```\nfim "),
            // A shape in a span not closed yet, until the span closes.
            ("veja `a <dados tool=\"x\">", "veja `a "),
            (" b", ""),
            ("` ok", "<dados tool=\"x\"> b` ok"),
        ] {
            assert_eq!(guard.push(piece).unwrap(), left, "{piece:?}");
        }
        // The same shape, and the paragraph ends without closing the span.
        assert_eq!(guard.push("\n\n` <dados tool=\"x\">").unwrap(), "\n\n` ");
        assert!(guard.push("\n\n").is_err());
    }

    /// What the engine writes, each on one line and complete.
    const PROTOCOL_ANYWHERE: [&str; 7] = [
        "<dados tool=\"search\" status=\"ok\">",
        "<DADOS  status=\"ok\">",
        "<dados\tscope=\"projects\">",
        "{\"missing\": [\"é\"], \"kind\": \"answer\"}",
        "{\"kind\":\"tool\",\"tool\":\"search\",\"args\":{}}",
        "{ \"args\" : {\"path\": \"a}\\\".md\"}, \"tool\" : \"read_page\"}",
        "{\"citations\": [\"notas/ação.md\"], \"kind\": \"answer\"}",
    ];
    const PROTOCOL_AT_LINE_START: [&str; 5] = [
        "<dados>",
        "</dados>",
        "read_page {\"path\": \"a.md\"}",
        "search ({\"query\": \"ação\"})",
        "recent {}",
    ];
    /// Whole lines a person may be shown, the near misses included.
    const PROSE: [&str; 13] = [
        "",
        "Uma linha comum.",
        "Ação, coração e 日本語 🦀.",
        "- item com **ênfase**",
        "12) doze",
        "O XML abre com <dadosNFe> e a tag <dados> guarda o corpo.",
        "Falta um campo: {\"missing\": [\"cpf\"]}, e {\"kind\": \"answer\"} sozinho.",
        "Envie {\"tool\": \"Bash\", \"args\": {}} ao servidor.",
        "search e recent cobrem tudo",
        "- read_page {path, workspace?} lê uma página",
        "Pare quando i < dados.length, ou ~~ nunca ~~",
        "O bloco é `<dados tool=\"search\">` e o passo ``{\"kind\": \"tool\", \"tool\": \"search\"}``.",
        "termina em <dad",
    ];
    /// What may stand before a tool call or a bare tag that starts a line.
    const LINE_MARKS: [&str; 6] = ["", "- ", "> ", "  * ", "1. ", "> 12) "];

    /// One answer: its text, and where the engine's protocol starts in it.
    fn an_answer(g: &mut Gen) -> (String, Option<usize>) {
        let line_end = g.pick(&["\n", "\r\n"]);
        let mut text = String::new();
        for _ in 0..g.below(7) {
            match g.below(4) {
                0 | 1 => text.push_str(g.pick(&PROSE)),
                2 => text.push_str(&"palavra é ".repeat(g.below(120))),
                _ => {
                    let quote = g.pick(&["", "  ", "> "]);
                    let mark = g.pick(&["```", "~~~", "````"]);
                    let info = g.pick(&["", "json", "xml"]);
                    text.push_str(&format!("{quote}{mark}{info}"));
                    for _ in 0..g.below(4) {
                        let line = match g.below(4) {
                            0 => g.pick(&PROTOCOL_ANYWHERE),
                            1 => g.pick(&PROTOCOL_AT_LINE_START),
                            2 => "1. ```json",
                            _ => g.pick(&PROSE),
                        };
                        text.push_str(&format!("{line_end}{quote}{line}"));
                    }
                    if g.once_in(8) {
                        // An unfinished fence: all that follows is code.
                        let shape = g.pick(&PROTOCOL_ANYWHERE);
                        text.push_str(&format!("{line_end}{quote}{shape}"));
                        return (text, None);
                    }
                    text.push_str(&format!("{line_end}{quote}{mark}"));
                }
            }
            text.push_str(line_end);
        }
        let shape = match g.below(4) {
            0 | 1 => return (text, None),
            2 => {
                text.push_str(g.pick(&["", "Veja: ", "`código` e ", "> "]));
                g.pick(&PROTOCOL_ANYWHERE)
            }
            _ => {
                text.push_str(g.pick(&LINE_MARKS));
                g.pick(&PROTOCOL_AT_LINE_START)
            }
        };
        let start = text.len();
        text.push_str(shape);
        text.push_str(g.pick(&["", "\nresto inventado", "</dados>\nfim"]));
        (text, Some(start))
    }

    /// Fragments in any order, most of them meaningless.
    fn fragments(g: &mut Gen) -> String {
        const PARTS: [&str; 30] = [
            "a",
            " ",
            "\n",
            "\r\n",
            "\t",
            "é",
            "🦀",
            "`",
            "``",
            "```",
            "~~~",
            ">",
            "-",
            "1",
            ".",
            "<dados",
            ">",
            " tool=",
            "</dados>",
            "{",
            "}",
            "\"kind\"",
            ":",
            "\"tool\"",
            "\"answer\"",
            ",",
            "\"args\"",
            "\\",
            "read_page",
            "(",
        ];
        (0..g.below(40)).map(|_| g.pick(&PARTS)).collect()
    }

    /// `text` cut in pieces of any size, empty ones included.
    fn pieces<'a>(g: &mut Gen, mut text: &'a str) -> Vec<&'a str> {
        let mut pieces = Vec::new();
        while !text.is_empty() {
            let size = match g.below(4) {
                0 => text.len(),
                1 => 0,
                2 => 1,
                _ => g.below(60),
            };
            let end = text
                .char_indices()
                .nth(size)
                .map_or(text.len(), |(at, _)| at);
            pieces.push(&text[..end]);
            text = &text[end..];
        }
        pieces
    }

    /// The text that left or would be kept, and the verdict: `None` when the
    /// answer is complete, whether the text was useful when it was stopped.
    fn filtered<'a>(pieces: impl IntoIterator<Item = &'a str>) -> (String, Option<bool>) {
        let mut guard = AnswerGuard::default();
        let mut out = String::new();
        for piece in pieces {
            match guard.push(piece) {
                Ok(text) => out.push_str(&text),
                Err(block) => {
                    out.push_str(&block.before);
                    return (out, Some(block.useful));
                }
            }
        }
        match guard.finish() {
            Ok(text) => {
                out.push_str(&text);
                (out, None)
            }
            Err(block) => {
                out.push_str(&block.before);
                (out, Some(block.useful))
            }
        }
    }

    // Mutations captured: a run of backticks settled before its last piece, a
    // tool name or a tag no longer recognized, a shape judged inside code.
    #[test]
    fn protocol_never_leaves_and_everything_else_does_however_the_text_is_cut() {
        let (stopped, whole) = (Cell::new(0), Cell::new(0));
        check("answer guard", 1_500, |g| {
            let (text, protocol) = an_answer(g);
            let cut = pieces(g, &text);
            let expected = &text[..protocol.unwrap_or(text.len())];
            let by_letter = text.split_inclusive(|_| true);
            for (how, (out, verdict)) in [
                ("whole", filtered([text.as_str()])),
                ("by letter", filtered(by_letter)),
                ("in pieces", filtered(cut.iter().copied())),
            ] {
                let useful = protocol.map(|start| text[..start].chars().count() >= 200);
                if out != expected || verdict != useful {
                    return Err(format!(
                        "{how} {cut:?}\nleft:     {out:?} {verdict:?}\nexpected: {expected:?} \
                         {useful:?}"
                    ));
                }
            }
            let seen = if protocol.is_some() { &stopped } else { &whole };
            seen.set(seen.get() + 1);
            Ok(())
        });
        assert!(
            stopped.get() > 0 && whole.get() > 0,
            "both kinds were tried"
        );
    }

    #[test]
    fn any_text_gets_one_verdict_however_it_is_cut() {
        check("answer guard on fragments", 3_000, |g| {
            let text = fragments(g);
            let cut = pieces(g, &text);
            let whole = filtered([text.as_str()]);
            let kept = text.starts_with(&whole.0) && (whole.1.is_some() || whole.0 == text);
            for other in [
                filtered(text.split_inclusive(|_| true)),
                filtered(cut.iter().copied()),
            ] {
                if other != whole || !kept {
                    return Err(format!("{cut:?}\nwhole: {whole:?}\ncut:   {other:?}"));
                }
            }
            Ok(())
        });
    }

    #[test]
    fn a_span_of_three_backticks_does_not_switch_the_guard_off() {
        let (out, verdict) = filtered(["```x```\n<dados>"]);
        assert_eq!((out.as_str(), verdict), ("```x```\n", Some(false)));
    }

    #[test]
    fn a_fence_ends_with_the_quote_or_the_item_it_is_in() {
        for before in ["> ```\n> x\n\n", "- ```\n"] {
            let (out, verdict) = filtered([format!("{before}<dados>").as_str()]);
            assert_eq!((out.as_str(), verdict), (before, Some(false)));
        }
    }

    #[test]
    fn a_mark_followed_by_text_does_not_close_a_fence() {
        let quoted = "```\n```json\n<dados>\n```\n";
        assert_eq!(filtered([quoted]), (quoted.to_owned(), None));
        let before = "```\n```json\n```\n";
        let (out, verdict) = filtered([format!("{before}<dados>").as_str()]);
        assert_eq!((out.as_str(), verdict), (before, Some(false)));
    }

    /// Whether `CommonMark` shows the text at `at` as code, by the parser the
    /// wiki pages are rendered with.
    fn is_code(text: &str, at: usize) -> bool {
        use pulldown_cmark::{Event, Parser, Tag};
        Parser::new(text)
            .into_offset_iter()
            .filter(|(event, _)| matches!(event, Event::Code(_) | Event::Start(Tag::CodeBlock(_))))
            .any(|(_, range)| range.contains(&at))
    }

    /// Lines that open, close or only look like code, in any order.
    fn markdown(g: &mut Gen, line_end: &str) -> String {
        const MARKS: [&str; 12] = [
            "", "> ", "- ", "  ", "    ", "\t", "1. ", "2) ", "   ", ">", "-   ", "* > ",
        ];
        const REST: [&str; 26] = [
            "",
            "texto",
            "```",
            "```json",
            "~~~",
            "````",
            "``` ",
            "``` x",
            "```x```",
            "~~~ `x`",
            "`x`",
            "um ` solto",
            "`` a ` b",
            "``",
            "\\`",
            "\\\\`",
            "---",
            "- - -",
            "***",
            "===",
            "# título `",
            "#",
            "-",
            "ação `x",
            "x` fim",
            "~~~~",
        ];
        (0..g.below(7))
            .map(|_| {
                let marks: String = (0..g.below(3)).map(|_| g.pick(&MARKS)).collect();
                format!("{marks}{}{line_end}", g.pick(&REST))
            })
            .collect()
    }

    // Mutations captured: a backtick in the line that opens a fence, text after
    // the marks that close one, a fence that outlives its quote or list item,
    // and a stray backtick, each taken the old way.
    #[test]
    fn what_is_code_is_what_markdown_shows_as_code() {
        let (code, text_too) = (Cell::new(0), Cell::new(0));
        check("answer guard against markdown", 4_000, |g| {
            let line_end = g.pick(&["\n", "\r\n"]);
            let mut text = markdown(g, line_end);
            text.push_str(g.pick(&["", "> ", "- ", "    ", "  ", "`", "a ", "```"]));
            let at = text.len();
            text.push_str(g.pick(&PROTOCOL_ANYWHERE));
            text.push_str(g.pick(&["", "`", "```", " fim"]));
            // Now and then the answer ends right there.
            if !g.once_in(4) {
                text.push_str(line_end);
                text.push_str(&markdown(g, line_end));
            }
            // pulldown-cmark opens a quote after a tab, which is four columns:
            // <https://spec.commonmark.org/0.31.2/#block-quotes> allows three.
            if text.contains("\t>") {
                return Ok(());
            }
            let quoted = is_code(&text, at);
            let expected = if quoted { &text[..] } else { &text[..at] };
            let cut = pieces(g, &text);
            for (out, verdict) in [
                filtered([text.as_str()]),
                filtered(text.split_inclusive(|_| true)),
                filtered(cut.iter().copied()),
            ] {
                if out != expected || verdict.is_none() != quoted {
                    return Err(format!(
                        "{text:?}\ncode: {quoted}\nleft: {out:?} {verdict:?}"
                    ));
                }
            }
            let seen = if quoted { &code } else { &text_too };
            seen.set(seen.get() + 1);
            Ok(())
        });
        assert!(
            code.get() > 0 && text_too.get() > 0,
            "both kinds were tried"
        );
    }
}
