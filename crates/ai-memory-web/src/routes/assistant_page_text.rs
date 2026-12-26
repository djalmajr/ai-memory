//! What of a step of the assistant may be kept when it may carry the text of a
//! page: a change that is proposed usually has the whole page in it.
//!
//! What stays is named here, not what goes: a field with another name, a text
//! where an object belongs, or a shape that is not of a step may all be the page.

use std::collections::HashMap;

use ai_memory_store::assistant_cases::left_out;
use serde_json::Value;

/// The fields of a step and of its calls that hold a name, a word or a sentence.
const TEXTS: &[&str] = &[
    "anchor",
    "citations",
    "folder",
    "from",
    "id",
    "into",
    "kind",
    "message",
    "missing",
    "op",
    "operation",
    "path",
    "project",
    "queries",
    "query",
    "reason",
    "stays",
    "summary",
    "target",
    "to",
    "to_workspace",
    "tool",
    "workspace",
];
/// The fields that are neither a text nor hold one.
const FLAGS: &[&str] = &[
    "all_projects",
    "asks_for_change",
    "no_llm",
    "only_about_images",
    "only_notices",
    "reembed",
];
/// The fields that hold others.
const HOLDERS: &[&str] = &["args", "edits", "params"];
/// What one field of a call may keep, in all: more is no name nor sentence.
const TEXT_CHARS: usize = 300;
/// Where the numbers and the names of fields that do not exist are counted.
const OTHERS: &str = "";
/// How deep a step goes: `args`, `edits`, an edit, and some to spare.
const DEPTH: usize = 8;

/// How much each field of one call has kept, whether as one text, as a list or in
/// several edits: a page may come in pieces that are each short.
#[derive(Default)]
struct Kept(HashMap<&'static str, usize>);

impl Kept {
    /// Whether `field` has room for `characters` more, which it then takes.
    fn fits(&mut self, field: &'static str, characters: usize) -> bool {
        let used = self.0.entry(field).or_default();
        let fits = *used + characters <= TEXT_CHARS;
        if fits {
            *used += characters;
        }
        fits
    }
}

fn known(name: &str) -> Option<&'static str> {
    let mut names = [TEXTS, FLAGS, HOLDERS].into_iter().flatten();
    names.find(|known| **known == name).copied()
}

/// The arguments of a call as JSON, with the size in the place of every text that
/// may be of a page. Those texts go to `pages`.
pub(super) fn call(args: &Value, pages: &mut Vec<String>) -> String {
    let mut args = args.clone();
    let name = if args.is_object() { "args" } else { "" };
    clean(name, &mut args, &mut Kept::default(), pages);
    args.to_string()
}

/// The name of a tool, or the size of what is too long to be one.
pub(super) fn tool_name(name: &str) -> String {
    let length = name.chars().count();
    if length > 40 {
        left_out(length)
    } else {
        name.to_owned()
    }
}

fn clean(name: &'static str, value: &mut Value, kept: &mut Kept, pages: &mut Vec<String>) {
    let holder = HOLDERS.contains(&name);
    let text = TEXTS.contains(&name);
    match value {
        Value::Null | Value::Bool(_) => {}
        Value::Number(number) if kept.fits(OTHERS, number.to_string().len()) => {}
        Value::String(content) if text && kept.fits(name, content.chars().count()) => {}
        Value::Array(items) if text && only_texts(items) && kept.fits(name, list_length(items)) => {
        }
        Value::Array(items) if holder => {
            for item in items {
                clean(name, item, kept, pages);
            }
        }
        Value::Object(fields) if holder => {
            for (at, (name, mut field)) in std::mem::take(fields).into_iter().enumerate() {
                let known = known(&name);
                clean(known.unwrap_or_default(), &mut field, kept, pages);
                // The name of a field the model made up may be a text too.
                let length = name.chars().count();
                let name = if known.is_some() || length <= 20 && kept.fits(OTHERS, length) {
                    name
                } else {
                    format!("field {at}")
                };
                fields.insert(name, field);
            }
        }
        value => {
            let text = match &mut *value {
                Value::String(text) => std::mem::take(text),
                other => other.to_string(),
            };
            *value = left_out(text.chars().count()).into();
            pages.push(text);
        }
    }
}

/// The length of a list as JSON.
fn list_length(items: &[Value]) -> usize {
    items
        .iter()
        .map(|item| item.to_string().chars().count() + 1)
        .sum::<usize>()
        + 1
}

fn only_texts(items: &[Value]) -> bool {
    items.iter().all(|item| match item {
        Value::Array(items) => only_texts(items),
        item => !item.is_object(),
    })
}

/// What a step that was cut had written, up to the first thing that may be of a
/// page, and the size of the rest. The rest goes to `pages`.
pub(super) fn cut_step(written: &str, pages: &mut Vec<String>) -> String {
    let mut scan = Scan {
        text: written,
        at: 0,
        safe: 0,
        kept: Kept::default(),
    };
    // `None` only says that it stopped, there or at the end.
    let _ = scan.object(0);
    let (kept, rest) = written.split_at(scan.safe);
    if rest.trim().is_empty() {
        return kept.to_owned();
    }
    pages.push(rest.replace("\\n", "\n"));
    format!("{kept}{}", left_out(rest.chars().count()))
}

/// Reads the beginning of a JSON object, for as long as it is one of a step.
struct Scan<'a> {
    text: &'a str,
    at: usize,
    /// Up to where the text may be kept.
    safe: usize,
    kept: Kept,
}

impl Scan<'_> {
    fn next(&mut self) -> Option<u8> {
        let rest = &self.text[self.at..];
        self.at += rest.len() - rest.trim_start_matches([' ', '\n', '\r', '\t']).len();
        self.text.as_bytes().get(self.at).copied()
    }

    /// Take one mark of the syntax, which stays.
    fn mark(&mut self, mark: u8) -> Option<()> {
        (self.next()? == mark).then(|| {
            self.at += 1;
            self.safe = self.at;
        })
    }

    /// Where the string that starts here ends, or the text does.
    fn string(&self) -> (usize, bool) {
        let bytes = self.text.as_bytes();
        let mut at = self.at + 1;
        while let Some(byte) = bytes.get(at) {
            match byte {
                b'"' => return (at + 1, true),
                b'\\' => at += 2,
                _ => at += 1,
            }
        }
        (self.text.len(), false)
    }

    fn object(&mut self, depth: usize) -> Option<()> {
        self.mark(b'{')?;
        if self.next()? == b'}' {
            return self.mark(b'}');
        }
        loop {
            if self.next()? != b'"' {
                return None;
            }
            let (end, whole) = self.string();
            if !whole {
                return None;
            }
            let name = &self.text[self.at + 1..end - 1];
            let known = known(name)?;
            self.at = end;
            self.mark(b':')?;
            self.next()?;
            let (from, before) = (self.at, self.safe);
            let read = self.value(known, depth);
            if TEXTS.contains(&known) {
                // Of a text or a list that is too long nothing stays.
                let characters = self.text[from..self.safe.max(from)].chars().count();
                if !self.kept.fits(known, characters) {
                    self.safe = before;
                    return None;
                }
            }
            read?;
            if self.next()? != b',' {
                return self.mark(b'}');
            }
            self.mark(b',')?;
        }
    }

    fn value(&mut self, name: &'static str, depth: usize) -> Option<()> {
        if depth >= DEPTH {
            return None;
        }
        let holder = HOLDERS.contains(&name);
        let text = TEXTS.contains(&name);
        match self.next()? {
            b'{' if holder => self.object(depth + 2),
            b'[' if holder || text => {
                self.mark(b'[')?;
                if self.next()? == b']' {
                    return self.mark(b']');
                }
                loop {
                    self.value(name, depth + 1)?;
                    if self.next()? != b',' {
                        return self.mark(b']');
                    }
                    self.mark(b',')?;
                }
            }
            b'"' if text => {
                let (end, whole) = self.string();
                // In a call, a text without an end may be the start of a page. What
                // the model lacks comes before the call, and stays.
                if !whole && depth > 1 {
                    return None;
                }
                (self.at, self.safe) = (end, end);
                whole.then_some(())
            }
            _ => {
                let rest = &self.text[self.at..];
                let word = ["true", "false", "null"]
                    .into_iter()
                    .find(|word| rest.starts_with(word) || word.starts_with(rest))?;
                self.at += word.len().min(rest.len());
                self.safe = self.at;
                Some(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashSet;

    /// A page whose every piece is found nowhere else, with what may confuse a
    /// reader of broken JSON: quotes, escapes, braces and names of fields.
    fn body() -> String {
        (0..5)
            .map(|line| {
                format!(
                    "# Part {line}\n\"path\": \"zz{line}\", \"summary\": \"body{line} \\ of\", \
                     {{\"tool\": \"é{line}\"}} \t\"}}]}},\"missing\":[\"in{line}\n"
                )
            })
            .collect()
    }

    /// Every 21 characters in a row of the page, as it is or as JSON writes it.
    fn pieces(page: &str) -> HashSet<Vec<char>> {
        let once = serde_json::to_string(page).unwrap();
        let twice = serde_json::to_string(&once).unwrap();
        let mut pieces = HashSet::new();
        for shape in [page, &once, &twice] {
            let letters: Vec<char> = shape.chars().collect();
            pieces.extend(letters.windows(21).map(<[char]>::to_vec));
        }
        pieces
    }

    fn has_the_page(kept: &str, pieces: &HashSet<Vec<char>>) -> bool {
        let letters: Vec<char> = kept.chars().collect();
        letters.windows(21).any(|piece| pieces.contains(piece))
    }

    /// A proposal in each shape a model may give it.
    fn proposals(page: &str) -> Vec<String> {
        let text = serde_json::to_string(page).unwrap();
        let start = r#"{"missing":["the date"],"asks_for_change":true,"tool":"#;
        let write = json!({"path": "notes/topic.md", "content": page, "summary": "fix"});
        let edit = json!({"op": "append", "target": "end_of_page", "content": page});
        let patch = json!({"path": "notes/topic.md", "edits": [edit], "summary": "fix"});
        vec![
            format!(
                r#"{start}"propose_write_page","args":{{"path":"notes/topic.md","content":{text},"summary":"fix"}}}}"#
            ),
            // The content first, and then what tells which call it is.
            format!(
                r#"{{"args":{{"content":{text},"path":"notes/topic.md"}},"tool":"propose_write_page"}}"#
            ),
            // Spaces wherever JSON takes them.
            format!(
                "{{ \"tool\" : \"propose_write_page\" ,\n \"args\" : {{ \"summary\" : \"fix\" , \"content\"\n :\t {text} }} }}"
            ),
            format!(r#"{start}"propose_patch_page","args":{patch}}}"#),
            format!(
                r###"{start}"propose_patch_page","args":{{"path":"notes/topic.md","edits":[{{"op":"append","target":"end_of_page","content":"short"}},{{"op":"add_section","anchor":"## New","content":{text}}}]}}}}"###
            ),
            // Calls and fields that do not exist.
            format!(r#"{start}"write_page","args":{{"path":"notes/topic.md","body":{text}}}}}"#),
            format!(
                r#"{start}"propose_write_page","args":{{"content":[{text}],"text":{{"content":{text}}}}}}}"#
            ),
            format!(r#"{start}"propose_write_page","content":{text}}}"#),
            // The page where something short belongs.
            format!(r#"{start}"propose_write_page","args":{{"summary":{text},"path":{text}}}}}"#),
            format!(r#"{start}"search","args":{{"queries":[{text}]}}}}"#),
            format!(r#"{{{text}:1}}"#),
            // The arguments, or the whole step, as a text with JSON in it.
            format!(
                r#"{start}"propose_write_page","args":{}}}"#,
                json!(write.to_string())
            ),
            json!(json!({"tool": "propose_write_page", "args": write}).to_string()).to_string(),
            // No step at all.
            page.to_owned(),
            format!("```json\n{write}\n```"),
            format!(r#"{{"tool":"answer","citations":[]}} {text}"#),
        ]
    }

    #[test]
    fn a_proposal_cut_anywhere_keeps_nothing_of_the_page() {
        let page = body();
        let pieces = pieces(&page);
        for (shape, whole) in proposals(&page).into_iter().enumerate() {
            for (at, _) in whole.char_indices().chain([(whole.len(), ' ')]) {
                let written = &whole[..at];
                let mut pages = Vec::new();
                let kept = cut_step(written, &mut pages);
                assert!(!has_the_page(&kept, &pieces), "{shape} at {at}: {kept}");
                // Nothing is lost in silence.
                match pages.as_slice() {
                    [] => assert_eq!(kept.trim_end(), written.trim_end(), "{shape} at {at}"),
                    [rest] => {
                        assert!(!rest.is_empty());
                        assert!(kept.ends_with(" characters left out]"), "{kept}");
                    }
                    more => panic!("{more:?}"),
                }
            }
        }
        // The same oracle finds the page in what the model wrote.
        assert!(
            proposals(&page)
                .iter()
                .all(|whole| has_the_page(whole, &pieces))
        );
    }

    #[test]
    fn what_comes_before_the_page_stays() {
        let kept = |written: &str| cut_step(written, &mut Vec::new());
        let before = r#"{"missing":["the date"],"asks_for_change":true,"tool":"propose_write_page","args":{"path":"notes/topic.md","#;
        let written = format!(r#"{before}"content":"abc"#);
        assert_eq!(kept(&written), format!("{before}[14 characters left out]"));
        for whole in [
            r#"{"missing": ["half a sentence"#,
            r#"{"missing":[],"asks_for_change":tr"#,
            r#"{"tool":"search","args":{"query":"a","queries":["b","c"],"all_projects":true}}"#,
            r#"{"stays":"first"}"#,
            "",
        ] {
            assert_eq!(kept(whole), whole);
        }
        // What the model lacks is a sentence: a longer one goes whole.
        let long = format!(r#"{{"missing":["{}"#, "word ".repeat(80));
        assert!(!kept(&long).contains("word"));
        // A hostile depth ends the reading and not the server.
        let deep = format!(r#"{{"missing":{}"#, "[".repeat(100_000));
        assert!(kept(&deep).ends_with("characters left out]"));
    }

    #[test]
    fn a_whole_call_keeps_its_names_and_nothing_of_the_page() {
        let page = body();
        let pieces = pieces(&page);
        let calls = [
            json!({"path": "notes/topic.md", "content": page, "summary": "fix"}),
            json!({"path": "notes/topic.md", "edits": [
                {"op": "add_section", "anchor": "## New", "content": page},
                {"op": "append", "target": "end_of_page", "text": page},
            ]}),
            json!({"path": "notes/topic.md", "body": {"content": [page]}}),
            json!({"path": "notes/topic.md", "summary": page, "more": [page]}),
            json!({"path": "notes/topic.md", page.clone(): 1}),
        ];
        for args in &calls {
            let mut pages = Vec::new();
            let kept = call(args, &mut pages);
            assert!(!has_the_page(&kept, &pieces), "{kept}");
            assert!(kept.contains("notes/topic.md"), "{kept}");
            assert!(has_the_page(&args.to_string(), &pieces));
        }
        for args in [json!(page), json!([page]), json!([{"content": page}])] {
            assert!(!has_the_page(&call(&args, &mut Vec::new()), &pieces));
        }
        let search = json!({"query": "zzyzx", "queries": ["a", "b"], "all_projects": true});
        assert_eq!(call(&search, &mut Vec::new()), search.to_string());
    }

    /// The page in pieces that are each short enough for a field.
    fn lines() -> Vec<String> {
        (0..2_000).map(|line| format!("piece{line}")).collect()
    }

    /// The characters of the pieces of [`lines`] that were kept, as JSON has them.
    fn pieces_kept(kept: &str) -> usize {
        kept.split(|letter: char| !letter.is_alphanumeric())
            .filter(|word| word.starts_with("piece"))
            .map(str::len)
            .sum()
    }

    #[test]
    fn a_page_in_short_pieces_is_left_out_like_one_in_one_text() {
        let lines = lines();
        let edits: Vec<Value> = lines
            .iter()
            .map(|line| json!({"op": "append", "anchor": line}))
            .collect();
        let nested = json!([[lines[..1_000]], [[lines[1_000..]]]]);
        let names: serde_json::Map<String, Value> =
            lines.iter().map(|line| (line.clone(), json!(1))).collect();
        let calls = [
            json!({"query": "short", "queries": lines}),
            json!({"query": "short", "queries": nested}),
            json!({"query": "short", "queries": ["ok", lines.join(" ")]}),
            json!({"query": "short", "edits": edits}),
            json!({"query": "short", "edits": [lines]}),
            json!({"query": "short", "params": names}),
        ];
        for args in calls {
            let kept = call(&args, &mut Vec::new());
            assert!(pieces_kept(&kept) <= 300, "{kept}");
            assert!(
                kept.contains("left out]") || kept.contains("field 1999"),
                "{kept}"
            );
            assert!(kept.contains("\"query\":\"short\""), "{kept}");
            assert!(pieces_kept(&args.to_string()) > 10_000);

            // The same call in a step that was cut, wherever that was.
            let step = json!({"missing": [], "tool": "search", "args": args}).to_string();
            for at in (0..4_000).chain((4_000..step.len()).step_by(997)) {
                let kept = cut_step(&step[..at.min(step.len())], &mut Vec::new());
                assert!(pieces_kept(&kept) <= 300, "{at}: {kept}");
            }
        }
        // A field given again and again, and the list that is no part of a call.
        let again: String = lines
            .iter()
            .map(|line| format!("\"summary\":\"{line}\","))
            .collect();
        for step in [
            format!("{{\"args\":{{{again}"),
            json!({ "missing": lines }).to_string(),
        ] {
            let mut pages = Vec::new();
            let kept = cut_step(&step, &mut pages);
            assert!(pieces_kept(&kept) <= 300, "{kept}");
            assert_eq!(pages.len(), 1);
        }
        // Numbers may be the page as well.
        let numbers: Vec<u32> = (0..2_000).collect();
        let kept = call(&json!({"edits": numbers, "limit": 5}), &mut Vec::new());
        assert!(!kept.contains("1234"), "{kept}");
    }

    #[test]
    fn a_common_list_of_searches_stays() {
        let args = json!({
            "query": "where is the port set",
            "queries": ["listen address", "port configuration", "bind \"0.0.0.0\"", "firewall"],
            "limit": 5,
        });
        assert_eq!(call(&args, &mut Vec::new()), args.to_string());
        let step = json!({"missing": ["the port", "the host"], "tool": "search", "args": args});
        let step = step.to_string();
        let until = step.find(",\"limit\"").unwrap_or(step.len());
        assert_eq!(cut_step(&step[..until], &mut Vec::new()), step[..until]);
    }
}
