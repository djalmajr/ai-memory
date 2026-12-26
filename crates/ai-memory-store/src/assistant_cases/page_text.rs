//! Finds the text of a page inside a text that is kept.
//!
//! A model that answers may repeat a page whole. The two are compared by their
//! letters and digits alone, so that other spaces, line ends, quotes or list
//! marks do not hide a copy.

use std::collections::HashSet;

use icu_normalizer::properties::CanonicalCombiningClassMap;
use icu_normalizer::{ComposingNormalizer, DecomposingNormalizer};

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

/// The letters and digits of a text, each with where it starts and ends. They are
/// in the decomposed form of Unicode without its marks, which is the same for an
/// accent that is part of its letter and for one that comes after it.
fn letters(text: &str) -> Vec<(usize, usize, char)> {
    let decomposed = DecomposingNormalizer::new_nfd();
    let classes = CanonicalCombiningClassMap::new();
    let mut letters: Vec<(usize, usize, char)> = Vec::new();
    for (at, letter) in text.char_indices() {
        let end = at + letter.len_utf8();
        if letter.is_ascii() {
            if letter.is_alphanumeric() {
                letters.push((at, end, letter.to_ascii_lowercase()));
            }
        } else if classes.get_u8(letter) != 0 {
            // A mark leaves with its letter.
            if let Some((_, last, _)) = letters.last_mut()
                && *last == at
            {
                *last = end;
            }
        } else {
            let parts = decomposed.normalize_iter(std::iter::once(letter));
            letters.extend(
                parts
                    .filter(|part| part.is_alphanumeric() && classes.get_u8(*part) == 0)
                    .map(|part| (at, end, part.to_lowercase().next().unwrap_or(part))),
            );
        }
    }
    letters
}

/// How many letters and digits a person would count, whichever form it is in.
fn length(text: &str) -> usize {
    ComposingNormalizer::new_nfc()
        .normalize_iter(text.chars())
        .filter(|letter| letter.is_alphanumeric())
        .count()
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
            let (start, end) = (letters[start].0, letters[end - 1].1);
            if length(&text[start..end]) < QUOTE_LETTERS {
                continue;
            }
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

    /// Two forms of the same text: the accents in their letters, and after them.
    fn forms(text: &str) -> [String; 2] {
        [
            ComposingNormalizer::new_nfc().normalize(text).into_owned(),
            DecomposingNormalizer::new_nfd()
                .normalize(text)
                .into_owned(),
        ]
    }

    #[test]
    fn a_copy_in_the_other_form_of_unicode_goes_and_the_rest_keeps_its_form() {
        let accents: String = (0..30)
            .map(|line| {
                format!("- A função {line} já não é única: põe à mão o pão da avó {line}é\n")
            })
            .collect();
        // Vowels in the syllable or after it, marks in two orders, and points.
        let korean: String = ('\u{ac00}'..'\u{ad00}').collect();
        let marks: String = (0..30)
            .map(|line| format!("ệ{line} ḍ̇x{line} ổ{line} שָּׁ{line} কো{line} "))
            .collect();
        for page in [accents, korean, marks] {
            let forms = forms(&page);
            assert_ne!(forms[0], forms[1]);
            for (kept_page, copy) in [(0, 1), (1, 0), (0, 0), (1, 1)] {
                let pages = Pages::of(&forms[kept_page..=kept_page]);
                let copy = &forms[copy];
                let [before, after] = ["Não é e\u{301} isto: ", " Só isto."];
                let kept = pages.left_out_of(format!("{before}{copy}{after}"));
                let middle = kept
                    .strip_prefix(before)
                    .and_then(|kept| kept.strip_suffix(after));
                let middle = middle.unwrap_or_else(|| panic!("{kept}"));
                assert!(middle.contains("characters left out]"), "{kept}");
                assert!(middle.chars().count() < 40, "{kept}");
                // The accent of the last letter leaves with it.
                assert!(!middle.contains('\u{301}'), "{kept}");
            }
        }
    }

    #[test]
    fn a_quote_has_the_same_length_in_both_forms() {
        let page: String = ('\u{ac00}'..'\u{ad00}').collect();
        for page in forms(&page) {
            let pages = Pages::of(std::slice::from_ref(&page));
            for quote in forms(&('\u{ac00}'..'\u{ac90}').collect::<String>()) {
                assert_eq!(pages.left_out_of(quote.clone()), quote);
            }
        }
    }
}
