//! Finds the text of a page inside a text that is kept.
//!
//! A model that answers may repeat a page whole. The two are compared by their
//! letters and digits alone, so that other spaces, line ends, quotes or list
//! marks do not hide a copy.

use std::collections::HashSet;

/// Letters that have to match in a row before anything is taken for a copy.
const WINDOW: usize = 32;
/// Letters between two copies that belong to one: a word that was changed.
const GAP: usize = 24;
/// A copy shorter than this is a quote, and stays.
pub(super) const QUOTE_LETTERS: usize = 200;

/// The mark in the place of a text that was left out.
#[must_use]
pub fn left_out(characters: usize) -> String {
    format!("[{characters} characters left out]")
}

/// The letters and digits of a text, each with where it starts and ends.
fn letters(text: &str) -> Vec<(usize, usize, char)> {
    text.char_indices()
        .filter(|(_, letter)| letter.is_alphanumeric())
        .map(|(at, letter)| {
            let lower = letter.to_lowercase().next().unwrap_or(letter);
            (at, at + letter.len_utf8(), lower)
        })
        .collect()
}

/// One hash for each [`WINDOW`] letters in a row, in order.
fn windows(letters: &[(usize, usize, char)]) -> impl Iterator<Item = u64> + '_ {
    const BASE: u64 = 0x0100_0000_01b3;
    let oldest = (0..WINDOW).fold(1_u64, |power, _| power.wrapping_mul(BASE));
    let mut hash = 0_u64;
    letters
        .iter()
        .enumerate()
        .filter_map(move |(at, (.., letter))| {
            hash = hash.wrapping_mul(BASE).wrapping_add(u64::from(*letter) + 1);
            if at >= WINDOW {
                let gone = u64::from(letters[at - WINDOW].2) + 1;
                hash = hash.wrapping_sub(gone.wrapping_mul(oldest));
            }
            (at + 1 >= WINDOW).then_some(hash)
        })
}

/// The pages of a turn, to compare a text with.
#[derive(Default)]
pub(super) struct Pages(HashSet<u64>);

impl Pages {
    pub(super) fn of(texts: &[String]) -> Self {
        let mut known = HashSet::new();
        for text in texts {
            known.extend(windows(&letters(text)));
        }
        Self(known)
    }

    /// `text` with every copy of a page in it replaced by its size.
    pub(super) fn left_out_of(&self, text: String) -> String {
        if self.0.is_empty() {
            return text;
        }
        let letters = letters(&text);
        let mut copies: Vec<(usize, usize)> = Vec::new();
        for (start, hash) in windows(&letters).enumerate() {
            if !self.0.contains(&hash) {
                continue;
            }
            let end = start + WINDOW;
            match copies.last_mut() {
                Some((_, last)) if start <= *last + GAP => *last = end,
                _ => copies.push((start, end)),
            }
        }
        let mut kept = String::with_capacity(text.len());
        let mut from = 0;
        for (start, end) in copies {
            if end - start < QUOTE_LETTERS {
                continue;
            }
            let (start, end) = (letters[start].0, letters[end - 1].1);
            kept.push_str(&text[from..start]);
            kept.push_str(&left_out(text[start..end].chars().count()));
            from = end;
        }
        kept.push_str(&text[from..]);
        kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page() -> String {
        (0..60)
            .map(|line| format!("- Line {line} says that value{line} is kept in place {line}.\n"))
            .collect()
    }

    #[test]
    fn a_copy_goes_whatever_its_spaces_and_a_quote_stays() {
        let pages = Pages::of(&[page()]);
        let copies = [
            page(),
            page().replace('\n', "  \n\n> "),
            page().to_uppercase(),
            page().replace("value30", "another"),
        ];
        for copy in copies {
            let kept = pages.left_out_of(format!("Here it is: {copy} Anything else?"));
            assert!(kept.starts_with("Here it is: "), "{kept}");
            assert!(kept.ends_with(" Anything else?"), "{kept}");
            assert!(kept.contains("characters left out]"), "{kept}");
            assert!(!kept.to_lowercase().contains("is kept in place"), "{kept}");
        }
        let quote = format!("It says \"{}\".", &page()[..120]);
        assert_eq!(pages.left_out_of(quote.clone()), quote);
        let other = "Nothing of this text is in the page at all. ".repeat(20);
        assert_eq!(pages.left_out_of(other.clone()), other);
        assert_eq!(Pages::default().left_out_of(page()), page());
    }

    #[test]
    fn a_copy_in_a_script_without_spaces_goes_too() {
        let page: String = ('\u{4e00}'..'\u{4f00}').collect();
        let kept = Pages::of(std::slice::from_ref(&page)).left_out_of(format!("é {page} ü"));
        assert_eq!(kept, "é [256 characters left out] ü");
    }
}
