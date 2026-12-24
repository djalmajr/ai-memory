//! Find projects and pages by name while the person is still typing.
//!
//! Every word typed has to be the start of a word of the title, the path, the
//! project or the workspace. This reads the names and compares them here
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

/// Whether a word of `folded` starts with `word`.
fn has_word(folded: &str, word: &str) -> bool {
    folded.split(' ').any(|own| own.starts_with(word))
}

/// The order of the page groups; a lower one comes first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PageGroup {
    TitleStart,
    Title,
    TitleAndPath,
    WithScope,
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
    /// Whether the project or the workspace has each word of the query.
    has: Vec<bool>,
}

impl ReaderPool {
    /// The first `limit` projects and the first `limit` current pages whose
    /// names match `query`. Page bodies are never read.
    ///
    /// Pages come in groups: the title starts with the text, the title has
    /// every word, the title and the path have them, and the rest, which need
    /// the project or workspace name. In a group, session pages come last and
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
        let place = self.names_place().await?;
        self.with_conn(move |conn| {
            // Held until the read ends, also when the caller has gone away.
            let _place = place;
            // One snapshot, so the pages are read under the grants just checked.
            let snapshot = conn.unchecked_transaction()?;
            find_names(&snapshot, &query, limit, viewer)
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
        if scope.has.iter().all(|has| *has) {
            let (observed, started): (Option<i64>, Option<i64>) = activity_of
                .query_row(params![scope.workspace_id, scope.project_id], |row| {
                    Ok((row.get(0)?, row.get(1)?))
                })?;
            projects.push((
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
            .map(|(_, _, index)| NamedProject {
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
/// `in_scope` tells, for each word, whether the project or workspace has it.
fn page_group(query: &NameQuery, title: &str, path: &str, in_scope: &[bool]) -> Option<PageGroup> {
    let mut group = PageGroup::Title;
    for (word, in_scope) in query.words.iter().zip(in_scope) {
        if has_word(title, word) {
            continue;
        }
        group = group.max(if has_word(path, word) {
            PageGroup::TitleAndPath
        } else if *in_scope {
            PageGroup::WithScope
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
                .map(|word| has_word(&folded_project, word) || has_word(&folded_workspace, word))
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
}
