//! What of a step of the assistant may be kept when it may carry the text of a
//! page: a change that is proposed usually has the whole page in it.
//!
//! What stays is named here, not what goes: a field with another name, a text
//! where an object belongs, or a shape that is not of a step may all be the page.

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
/// A text longer than this is no name nor sentence.
const TEXT_CHARS: usize = 300;
/// How deep a step goes: `args`, `edits`, an edit, and some to spare.
const DEPTH: usize = 8;

/// The arguments of a call as JSON, with the size in the place of every text that
/// may be of a page. Those texts go to `pages`.
pub(super) fn call(args: &Value, pages: &mut Vec<String>) -> String {
    let mut args = args.clone();
    match &mut args {
        Value::Object(_) => clean("args", &mut args, pages),
        other => clean("", other, pages),
    }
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

fn clean(name: &str, value: &mut Value, pages: &mut Vec<String>) {
    let holder = HOLDERS.contains(&name);
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
        Value::String(text) if TEXTS.contains(&name) && text.chars().count() <= TEXT_CHARS => {}
        Value::Array(items) if holder || TEXTS.contains(&name) => {
            items.iter_mut().for_each(|item| clean(name, item, pages));
        }
        Value::Object(fields) if holder => {
            for (at, (name, mut field)) in std::mem::take(fields).into_iter().enumerate() {
                clean(&name, &mut field, pages);
                let known = [TEXTS, FLAGS, HOLDERS]
                    .iter()
                    .any(|names| names.contains(&name.as_str()));
                // The name of a field the model made up may be a text too.
                let name = if known || name.chars().count() <= 20 {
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

/// What a step that was cut had written, up to the first thing that may be of a
/// page, and the size of the rest. The rest goes to `pages`.
pub(super) fn cut_step(written: &str, pages: &mut Vec<String>) -> String {
    let mut scan = Scan {
        text: written,
        at: 0,
        safe: 0,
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
            let known = [TEXTS, FLAGS, HOLDERS].iter().find_map(|names| {
                let name = names.iter().find(|known| **known == name)?;
                Some(*name)
            })?;
            self.at = end;
            self.mark(b':')?;
            self.value(known, depth)?;
            if self.next()? != b',' {
                return self.mark(b'}');
            }
            self.mark(b',')?;
        }
    }

    fn value(&mut self, name: &str, depth: usize) -> Option<()> {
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
                if self.text[self.at..end].chars().count() > TEXT_CHARS || !whole && depth > 1 {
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
}
