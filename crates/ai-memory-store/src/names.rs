//! Find projects and pages by name while the person is still typing.
//!
//! Every word typed has to be the start of a word of the title, the path, the
//! project or the workspace, or the starts of several of its words with no
//! space between them. This reads the names and compares them here
//! instead of asking `pages_fts`: a prefix of one or two letters there walks
//! every indexed term that starts with it, body text included, which costs
//! far more than reading the titles, and the project and workspace names are
//! not in that index at all. It also means nothing typed is ever parsed as
//! query syntax.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

use rusqlite::{Connection, params, params_from_iter};
use serde::Serialize;

use crate::error::StoreResult;
use crate::fts_query::bounded_query_text;
use crate::reader::{ReaderPool, now_us, readable_repository_filter};

/// Text typed to find something by name, split into words.
#[derive(Debug, Clone)]
pub struct NameQuery {
    /// All the words in the order typed, one space apart.
    phrase: String,
    /// The words that decide a match, longest first so that a page that does
    /// not match is dropped early.
    words: Vec<String>,
}

impl NameQuery {
    /// Split `text` at everything that is not a letter or a number, ignoring
    /// case and accents. `None` when no word is left. Text past the limit of
    /// the full-text search is dropped, as it is there.
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let mut phrase = String::new();
        fold_words(&bounded_query_text(text), &mut phrase);
        if phrase.is_empty() {
            return None;
        }
        // Where "cont" is the start of a word, so is "c": keep only the longest
        // of each such chain, which sorting puts right after the shorter ones.
        let mut sorted: Vec<&str> = phrase.split(' ').collect();
        sorted.sort_unstable();
        let mut words: Vec<String> = Vec::with_capacity(sorted.len());
        for word in sorted {
            match words.last_mut() {
                Some(last) if word.starts_with(last.as_str()) => word.clone_into(last),
                _ => words.push(word.to_owned()),
            }
        }
        words.sort_by_key(|word| Reverse(word.len()));
        Some(Self { phrase, words })
    }
}

/// A project found by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NamedProject {
    /// Workspace name.
    pub workspace: String,
    /// Project name.
    pub project: String,
}

/// A page found by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NamedPage {
    /// Workspace name.
    pub workspace: String,
    /// Project name.
    pub project: String,
    /// Wiki-relative path.
    pub path: String,
    /// Page title.
    pub title: String,
}

/// What [`ReaderPool::find_names`] found, best first in each list.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct NameMatches {
    /// Projects whose name, with the workspace's, has every word.
    pub projects: Vec<NamedProject>,
    /// Current pages whose title, path, project and workspace have every word.
    pub pages: Vec<NamedPage>,
}

/// Rewrite `text` into `out` as its words, one space apart, without case or
/// accents. The marks dropped are the ones `unicode61 remove_diacritics` drops;
/// others, such as the Japanese voicing marks, tell words apart.
fn fold_words(text: &str, out: &mut String) {
    out.clear();
    let mut push = |ch: char| {
        if ch.is_alphanumeric() {
            out.push(ch);
        } else if !out.is_empty() && !out.ends_with(' ') {
            out.push(' ');
        }
    };
    if text.is_ascii() {
        text.chars().for_each(|ch| push(ch.to_ascii_lowercase()));
    } else {
        let decomposed = icu_normalizer::DecomposingNormalizer::new_nfd();
        let lowercase = text.to_lowercase();
        let bare = decomposed
            .normalize_iter(lowercase.chars())
            .filter(|ch| !('\u{300}'..='\u{36f}').contains(ch))
            // `to_lowercase` writes a capital sigma differently at a word's end.
            .map(|ch| if ch == 'ς' { 'σ' } else { ch });
        icu_normalizer::ComposingNormalizer::new_nfc()
            .normalize_iter(bare)
            .for_each(&mut push);
    }
    out.truncate(out.trim_end().len());
}

/// The words of `text` without case or accents, as the search by name compares
/// them: two texts have a word in common whatever way each was typed.
#[must_use]
pub fn folded_words(text: &str) -> Vec<String> {
    let mut folded = String::new();
    fold_words(text, &mut folded);
    folded.split_whitespace().map(str::to_owned).collect()
}

/// Whether a word of `folded` starts with `word`.
fn has_word(folded: &str, word: &str) -> bool {
    folded.split(' ').any(|own| own.starts_with(word))
}

/// The shortest start of a word that counts when words are typed together,
/// unless it is the whole word or the last thing typed.
const JOINED_START: usize = 3;
/// Text this long is no longer words typed together. One bit of a `u64` for
/// each length already matched has to fit.
const JOINED_MAX: usize = 63;

/// Whether `word` is the starts of words of `folded`, in order and with no space
/// between them: "ligaproje" is "ligacao entre projetos". Other words may stand
/// between. For the start of a single word, ask [`has_word`] first. The last start may have any length, so a name does
/// not leave the list while its next word is being typed.
fn joins_words(folded: &str, word: &str) -> bool {
    let typed = word.chars().count();
    if !(JOINED_START + 1..=JOINED_MAX).contains(&typed) {
        return false;
    }
    // Bit `n` is set when the first `n` characters are starts of words so far.
    let mut matched = 1_u64;
    for own in folded.split(' ') {
        let mut next = matched;
        for from in (0..typed).filter(|from| matched & (1 << from) != 0) {
            let rest = word.chars().skip(from);
            let same = own.chars().zip(rest).take_while(|(a, b)| a == b).count();
            let whole = same > 0 && own.chars().nth(same).is_none();
            for length in 1..=same {
                let last = from + length == typed;
                if length >= JOINED_START || last || (whole && length == same) {
                    next |= 1 << (from + length);
                }
            }
        }
        matched = next;
        if matched & (1 << typed) != 0 {
            return true;
        }
    }
    false
}

/// How the project or the workspace has a word of the query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InScope {
    No,
    Joined,
    Start,
}

/// The order of the page groups; a lower one comes first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PageGroup {
    TitleStart,
    Title,
    TitleAndPath,
    WithScope,
    /// A word is the starts of several words typed together.
    Joined,
}

/// A page's place in the result: the smallest comes first. The names only
/// settle a tie, so the same request always answers in the same order.
type PageRank = (PageGroup, bool, Reverse<i64>, usize, String);

/// A project the viewer may read.
struct Scope {
    workspace_id: Vec<u8>,
    project_id: Vec<u8>,
    workspace: String,
    project: String,
    folded_project: String,
    /// How the project or the workspace has each word of the query.
    has: Vec<InScope>,
}

impl ReaderPool {
    /// The first `limit` projects and the first `limit` current pages whose
    /// names match `query`. Page bodies are never read.
    ///
    /// Pages come in groups: the title starts with the text, the title has
    /// every word, the title and the path have them, the ones that need the
    /// project or workspace name, and the ones found only by words typed
    /// together. In a group, session pages come last and
    /// the newest first. Projects whose name starts with the text come first,
    /// and then the ones with the most recent activity.
    ///
    /// `viewer` is as in [`Self::search_pages`]: `None` reads every repository,
    /// so never pass it for a caller that is neither a user nor unrestricted.
    ///
    /// One search runs at a time; the others wait without a connection, and one
    /// abandoned while it waits never runs.
    ///
    /// # Errors
    /// Propagates any SQL or pool error.
    pub async fn find_names(
        &self,
        query: NameQuery,
        limit: usize,
        viewer: impl Into<crate::ScopeCaller>,
    ) -> StoreResult<NameMatches> {
        let viewer = viewer.into();
        self.read_names(move |conn| {
            // One snapshot, so the pages are read under the grants just checked.
            let snapshot = conn.unchecked_transaction()?;
            find_names(&snapshot, &query, limit, viewer)
        })
        .await
    }

    /// Run `read` in the only place of the search by name.
    async fn read_names<F, T>(&self, read: F) -> StoreResult<T>
    where
        F: FnOnce(&Connection) -> StoreResult<T> + Send + 'static,
        T: Send + 'static,
    {
        let place = self.names_place().await?;
        self.with_conn(move |conn| {
            // Held until the read ends, also when the caller has gone away.
            let _place = place;
            read(conn)
        })
        .await
    }
}

fn find_names(
    conn: &Connection,
    query: &NameQuery,
    limit: usize,
    viewer: crate::ScopeCaller,
) -> StoreResult<NameMatches> {
    let scopes = readable_scopes(conn, query, viewer)?;
    let expired = expired_pages(conn)?;
    // `is_latest`, `expires_at` and `updated_at` are stored after the body, so
    // reading them from the row would walk through all of it. The index answers
    // the first and the last, and `expired` the other.
    let mut pages_of = conn.prepare_cached(
        "SELECT rowid, path, title, updated_at FROM pages \
         WHERE workspace_id = ?1 AND project_id = ?2 AND is_latest = 1 \
         ORDER BY updated_at DESC",
    )?;
    let mut activity_of = conn.prepare_cached(
        "SELECT (SELECT MAX(created_at) FROM observations \
                 WHERE workspace_id = ?1 AND project_id = ?2), \
                (SELECT MAX(started_at) FROM sessions \
                 WHERE workspace_id = ?1 AND project_id = ?2)",
    )?;

    let mut projects = Vec::new();
    // The worst page kept is on top, ready to give its place to a better one.
    let mut best: BinaryHeap<(PageRank, String)> = BinaryHeap::with_capacity(limit + 1);
    let (mut title, mut path) = (String::new(), String::new());
    for (index, scope) in scopes.iter().enumerate() {
        let mut newest_page = None;
        let mut rows = pages_of.query(params![scope.workspace_id, scope.project_id])?;
        while let Some(row) = rows.next()? {
            if expired.contains(&row.get(0)?) {
                continue;
            }
            let updated_at: i64 = row.get(3)?;
            newest_page.get_or_insert(updated_at);
            let stored_path = row.get_ref(1)?.as_str().map_err(rusqlite::Error::from)?;
            let stored_title = row.get_ref(2)?.as_str().map_err(rusqlite::Error::from)?;
            fold_words(stored_title, &mut title);
            fold_words(stored_path, &mut path);
            let Some(group) = page_group(query, &title, &path, &scope.has) else {
                continue;
            };
            let place = (
                group,
                stored_path.starts_with("sessions/"),
                Reverse(updated_at),
                index,
            );
            if best.len() == limit
                && best.peek().is_some_and(|((g, s, u, i, p), _)| {
                    (*g, *s, *u, *i, p.as_str())
                        <= (place.0, place.1, place.2, place.3, stored_path)
                })
            {
                continue;
            }
            let rank = (place.0, place.1, place.2, place.3, stored_path.to_owned());
            best.push((rank, stored_title.to_owned()));
            if best.len() > limit {
                best.pop();
            }
        }
        if !scope.has.contains(&InScope::No) {
            let (observed, started): (Option<i64>, Option<i64>) = activity_of
                .query_row(params![scope.workspace_id, scope.project_id], |row| {
                    Ok((row.get(0)?, row.get(1)?))
                })?;
            projects.push((
                scope.has.contains(&InScope::Joined),
                !scope.folded_project.starts_with(&query.phrase),
                Reverse(newest_page.max(observed).max(started)),
                index,
            ));
        }
    }

    projects.sort_unstable();
    Ok(NameMatches {
        projects: projects
            .into_iter()
            .take(limit)
            .map(|(_, _, _, index)| NamedProject {
                workspace: scopes[index].workspace.clone(),
                project: scopes[index].project.clone(),
            })
            .collect(),
        pages: best
            .into_sorted_vec()
            .into_iter()
            .map(|((_, _, _, index, path), title)| NamedPage {
                workspace: scopes[index].workspace.clone(),
                project: scopes[index].project.clone(),
                path,
                title,
            })
            .collect(),
    })
}

/// The group a page belongs to, or `None` when a word is nowhere in its names.
/// `in_scope` tells, for each word, how the project or workspace has it.
fn page_group(
    query: &NameQuery,
    title: &str,
    path: &str,
    in_scope: &[InScope],
) -> Option<PageGroup> {
    let mut group = PageGroup::Title;
    for (word, in_scope) in query.words.iter().zip(in_scope) {
        if has_word(title, word) {
            continue;
        }
        group = group.max(if has_word(path, word) {
            PageGroup::TitleAndPath
        } else if *in_scope == InScope::Start {
            PageGroup::WithScope
        } else if *in_scope == InScope::Joined
            || joins_words(title, word)
            || joins_words(path, word)
        {
            PageGroup::Joined
        } else {
            return None;
        });
    }
    if title.starts_with(&query.phrase) {
        group = PageGroup::TitleStart;
    }
    Some(group)
}

/// Every project `viewer` may read, by workspace and project name.
fn readable_scopes(
    conn: &Connection,
    query: &NameQuery,
    viewer: crate::ScopeCaller,
) -> StoreResult<Vec<Scope>> {
    let (visible, bound) = readable_repository_filter("p.id", viewer, 1);
    let mut stmt = conn.prepare_cached(&format!(
        "SELECT p.workspace_id, p.id, w.name, p.name FROM projects p \
         JOIN workspaces w ON w.id = p.workspace_id \
         WHERE TRUE{visible} ORDER BY w.name, p.name"
    ))?;
    let scopes = stmt.query_map(params_from_iter(bound), |row| {
        let (workspace, project): (String, String) = (row.get(2)?, row.get(3)?);
        let (mut folded_workspace, mut folded_project) = (String::new(), String::new());
        fold_words(&workspace, &mut folded_workspace);
        fold_words(&project, &mut folded_project);
        Ok(Scope {
            workspace_id: row.get(0)?,
            project_id: row.get(1)?,
            has: query
                .words
                .iter()
                .map(|word| {
                    let names = [&folded_project, &folded_workspace];
                    if names.iter().any(|name| has_word(name, word)) {
                        InScope::Start
                    } else if names.iter().any(|name| joins_words(name, word)) {
                        InScope::Joined
                    } else {
                        InScope::No
                    }
                })
                .collect(),
            workspace,
            project,
            folded_project,
        })
    })?;
    Ok(scopes.collect::<Result<_, _>>()?)
}

/// The current pages whose TTL has passed: what [`crate::reader::not_expired`]
/// hides, read from the index of the pages that have one.
fn expired_pages(conn: &Connection) -> StoreResult<HashSet<i64>> {
    let mut stmt =
        conn.prepare_cached("SELECT rowid FROM pages WHERE is_latest = 1 AND expires_at <= ?1")?;
    let rows = stmt.query_map([now_us()], |row| row.get(0))?;
    Ok(rows.collect::<Result<_, _>>()?)
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// A search by name waits for its place without holding a connection, and
    /// gives the place back when it ends or is abandoned while it waits.
    #[tokio::test]
    async fn one_search_at_a_time_and_no_connection_while_waiting() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::Store::open(tmp.path()).unwrap();
        let reader = &store.reader;
        let find = || reader.find_names(NameQuery::parse("a").unwrap(), 8, None);

        let taken = reader.names_place().await.unwrap();
        let mut waiting = Vec::new();
        for _ in 0..16 {
            let mut search = Box::pin(find());
            assert!(
                tokio::time::timeout(Duration::from_millis(5), &mut search)
                    .await
                    .is_err(),
                "a second search ran"
            );
            waiting.push(search);
        }
        // Every other read goes on.
        tokio::time::timeout(Duration::from_secs(5), reader.with_conn(|_| Ok(())))
            .await
            .expect("the searches took the connections")
            .unwrap();

        drop(waiting);
        drop(taken);
        find().await.unwrap();
        find().await.unwrap();
    }

    /// A search its caller gave up on keeps the place until its read ends, so
    /// it never runs beside the one that follows.
    #[tokio::test]
    async fn an_abandoned_search_keeps_the_place_until_its_read_ends() {
        let tmp = tempfile::TempDir::new().unwrap();
        let store = crate::Store::open(tmp.path()).unwrap();
        let reader = store.reader.clone();
        let (started, reading) = tokio::sync::oneshot::channel();
        let (finish, finished) = std::sync::mpsc::channel::<()>();
        let search = tokio::spawn(async move {
            reader
                .read_names(move |_| {
                    let _ = started.send(());
                    let _ = finished.recv();
                    Ok(())
                })
                .await
        });
        reading.await.unwrap();
        search.abort();
        assert!(search.await.unwrap_err().is_cancelled());

        let mut next = Box::pin(store.reader.names_place());
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut next)
                .await
                .is_err(),
            "the place was given back during the read"
        );
        finish.send(()).unwrap();
        let given_back = tokio::time::timeout(Duration::from_secs(5), next).await;
        assert!(
            matches!(given_back, Ok(Ok(_))),
            "the place was not given back"
        );
    }

    #[test]
    fn words_typed_together_are_starts_of_words_in_order() {
        let title = "ligacao entre projetos";
        for typed in [
            "ligaproje",
            "ligap",
            "ligacaoentreprojetos",
            "ligaentproj",
            "entreproj",
            "ligent",
        ] {
            assert!(joins_words(title, typed), "{typed}");
        }
        // Another order, letters left over, a start shorter than three, too short.
        for typed in [
            "projeliga",
            "ligaprojx",
            "liproje",
            "ligaenproj",
            "ligacoes",
            "lig",
            "",
        ] {
            assert!(!joins_words(title, typed), "{typed}");
        }
        // A short word counts when it is whole.
        assert!(joins_words("troca de fornecedor", "trocadeforn"));
        assert!(!joins_words("troca dentro", "trocadexx"));
        assert!(!joins_words("ligacao entre", "ligaliga"));
        // The first start that fits is not always the one that leads to the end.
        assert!(joins_words("conta contagem mensal", "contagemmen"));
        assert!(joins_words("abc abcabd xyz", "abcabdx"));
        // Nor is the longest: "cas" and "alt", not "casa".
        assert!(joins_words("casa alta", "casalt"));
        // As long as it goes, and past it, without a panic.
        let long = format!("{} {}", "a".repeat(40), "b".repeat(40));
        let typed = |b: usize| format!("{}{}", "a".repeat(40), "b".repeat(b));
        assert!(joins_words(&long, &typed(JOINED_MAX - 40)));
        assert!(!joins_words(&long, &typed(JOINED_MAX - 39)));
        assert!(joins_words("東京都 記録簿", "東京都記"));
    }
}
