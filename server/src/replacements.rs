//! Session replacement pairs applied to recognized text.
//!
//! A client supplies pairs of a heard form and the written form it stands
//! for. The session rewrites every preview and committed segment before
//! proofreading, and rejects a correction that changes how often a written
//! form appears.
//!
//! Matching is case-insensitive, treats any run of whitespace as one space and
//! only fires on whole words. Each segment is rewritten once, so a heard form
//! split by a segment boundary is left unchanged.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    error::Error,
    fmt,
};

use icu_normalizer::ComposingNormalizer;
use lexis_protocol::{MAX_REPLACEMENTS, is_valid_term};
use serde::Deserialize;

use crate::text::{casefold_cow, is_decimal, is_letter, is_mark, is_word};

/// One client-supplied pair.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Replacement {
    /// Text the recognizer writes.
    pub heard: String,
    /// Text the speaker wants in its place.
    pub written: String,
}

/// Why a set of replacement pairs was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReplacementError {
    /// More than [`MAX_REPLACEMENTS`] pairs.
    TooMany,
    /// A form is not a valid dictionary term, or a heard form contains no
    /// letter or digit.
    InvalidForm,
    /// Two pairs share a heard form once case and spacing are ignored.
    DuplicateHeard,
}

impl fmt::Display for ReplacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::TooMany => "too many replacement pairs",
            Self::InvalidForm => "invalid replacement form",
            Self::DuplicateHeard => "duplicate heard form",
        })
    }
}

impl Error for ReplacementError {}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Rule {
    pattern: Vec<char>,
    written: String,
}

/// One case-folded character of the searched text with its source byte range.
#[derive(Debug, Clone, Copy)]
struct Unit {
    ch: char,
    start: usize,
    end: usize,
    /// First folded character of its source character or whitespace run.
    head: bool,
}

/// Validated replacement pairs for one session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Replacements {
    rules: Vec<Rule>,
    buckets: HashMap<char, Vec<usize>>,
}

/// Fold `text` for matching: NFC-normalized and case-folded clusters, curly
/// apostrophes folded to ASCII, with each run of whitespace reduced to one
/// space spanning the whole run.
fn units(text: &str) -> Vec<Unit> {
    let normalizer = ComposingNormalizer::new_nfc();
    let mut units: Vec<Unit> = Vec::with_capacity(text.len());
    let mut iter = text.char_indices().peekable();
    while let Some((start, ch)) = iter.next() {
        let mut end = start + ch.len_utf8();
        if ch.is_whitespace() {
            match units.last_mut() {
                Some(run) if run.ch == ' ' => run.end = end,
                _ => units.push(Unit {
                    ch: ' ',
                    start,
                    end,
                    head: true,
                }),
            }
            continue;
        }
        while let Some(&(mark_start, mark_ch)) = iter.peek() {
            if is_mark(mark_ch) {
                end = mark_start + mark_ch.len_utf8();
                iter.next();
            } else {
                break;
            }
        }
        let Some(cluster) = text.get(start..end) else {
            continue;
        };
        let normalized = normalizer.normalize(cluster);
        let folded = casefold_cow(normalized.as_ref());
        units.extend(folded.chars().enumerate().map(|(index, ch)| Unit {
            ch: if ch == '\u{2019}' { '\'' } else { ch },
            start,
            end,
            head: index == 0,
        }));
    }
    units
}

/// A combining mark belongs to the word of the character it follows.
fn is_word_part(ch: char) -> bool {
    is_word(ch) || is_mark(ch)
}

fn is_compound_edge(ch: char) -> bool {
    matches!(
        ch,
        '+' | '-' | '/' | '@' | '#' | '$' | '*' | '=' | '~' | '_' | ':'
    )
}

fn blocked_left(text: &str, offset: usize, first: char) -> bool {
    text.get(..offset)
        .and_then(|head| head.chars().next_back())
        .is_some_and(|ch| is_word_part(ch) || (is_compound_edge(first) && ch == first))
}

fn blocked_right(text: &str, offset: usize, last: char) -> bool {
    text.get(offset..)
        .and_then(|tail| tail.chars().next())
        .is_some_and(|ch| is_word_part(ch) || (is_compound_edge(last) && ch == last))
}

fn composed(text: &str) -> Cow<'_, str> {
    ComposingNormalizer::new_nfc().normalize(text)
}

/// Whether `written` spells something, unlike a lone punctuation mark.
fn is_spelled(written: &str) -> bool {
    written.chars().any(is_word)
}

/// Count disjoint occurrences of `written` in NFC `text`. A spelled form counts
/// between word boundaries. Punctuation attaches to words, so it counts anywhere.
fn occurrences(text: &str, written: &str) -> usize {
    let mut edges = written.chars();
    let Some(first) = edges.next() else {
        return 0;
    };
    if !is_spelled(written) {
        return text.matches(written).count();
    }
    let last = edges.next_back().unwrap_or(first);
    let mut count = 0;
    let mut cursor = 0;
    while let Some(offset) = text.get(cursor..).and_then(|tail| tail.find(written)) {
        let start = cursor + offset;
        let end = start + written.len();
        if blocked_left(text, start, first) || blocked_right(text, end, last) {
            // A rejected substring can overlap a whole word later in the text.
            cursor = start + first.len_utf8();
        } else {
            count += 1;
            cursor = end;
        }
    }
    count
}

impl Replacements {
    /// Validate client pairs. Forms are trimmed of surrounding whitespace and
    /// normalized to NFC.
    ///
    /// # Errors
    ///
    /// Returns [`ReplacementError`] when there are too many pairs, a form is
    /// invalid or two pairs share a heard form.
    pub fn new<'a>(
        pairs: impl IntoIterator<Item = &'a Replacement>,
    ) -> Result<Self, ReplacementError> {
        let normalizer = ComposingNormalizer::new_nfc();
        let mut seen = HashSet::new();
        let mut rules = Vec::new();
        let mut buckets: HashMap<char, Vec<usize>> = HashMap::new();
        for pair in pairs {
            if rules.len() == MAX_REPLACEMENTS {
                return Err(ReplacementError::TooMany);
            }
            let heard = normalizer.normalize(pair.heard.trim());
            let written = normalizer.normalize(pair.written.trim());
            if !is_valid_term(heard.as_ref())
                || !is_valid_term(written.as_ref())
                || !heard.chars().any(|ch| is_letter(ch) || is_decimal(ch))
            {
                return Err(ReplacementError::InvalidForm);
            }
            let pattern: Vec<char> = units(heard.as_ref()).iter().map(|unit| unit.ch).collect();
            let Some(&first) = pattern.first() else {
                return Err(ReplacementError::InvalidForm);
            };
            if !seen.insert(pattern.clone()) {
                return Err(ReplacementError::DuplicateHeard);
            }
            let index = rules.len();
            rules.push(Rule {
                pattern,
                written: written.into_owned(),
            });
            buckets.entry(first).or_default().push(index);
        }
        for indices in buckets.values_mut() {
            indices.sort_by(|&a, &b| {
                let len_a = rules.get(a).map_or(0, |rule| rule.pattern.len());
                let len_b = rules.get(b).map_or(0, |rule| rule.pattern.len());
                len_b.cmp(&len_a).then_with(|| a.cmp(&b))
            });
        }
        Ok(Self { rules, buckets })
    }

    /// Number of pairs in this session.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.rules.len()
    }

    /// Whether this session has no pairs.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    fn match_at(&self, text: &str, units: &[Unit], at: usize) -> Option<(usize, &str)> {
        let first = units.get(at)?;
        if !first.head {
            return None;
        }
        let bucket = self.buckets.get(&first.ch)?;
        for &rule_index in bucket {
            let Some(rule) = self.rules.get(rule_index) else {
                continue;
            };
            let next = at + rule.pattern.len();
            let Some(window) = units.get(at..next) else {
                continue;
            };
            let Some(last) = window.last() else {
                continue;
            };
            let Some(last_ch) = rule.pattern.last().copied() else {
                continue;
            };
            if units.get(next).is_some_and(|unit| !unit.head)
                || !window
                    .iter()
                    .zip(&rule.pattern)
                    .all(|(unit, ch)| unit.ch == *ch)
                || blocked_left(text, first.start, first.ch)
                || blocked_right(text, last.end, last_ch)
            {
                continue;
            }
            // Buckets are sorted by descending pattern length, so the first hit is longest.
            return Some((next, rule.written.as_str()));
        }
        None
    }

    /// Replace every heard form in `text` with its written form.
    ///
    /// The longest heard form wins where several start at the same position.
    /// Returns the input unchanged when nothing matches.
    #[must_use]
    pub fn apply<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let Ok(result) = self.try_apply(text, |_| Ok::<_, std::convert::Infallible>(()));
        result
    }

    /// Charge each output byte once, before copying it into the expanded text.
    pub(crate) fn try_apply<'a, E>(
        &self,
        text: &'a str,
        mut charge: impl FnMut(usize) -> Result<(), E>,
    ) -> Result<Cow<'a, str>, E> {
        if self.rules.is_empty() || text.is_empty() {
            charge(text.len())?;
            return Ok(Cow::Borrowed(text));
        }
        let units = units(text);
        let mut output: Option<String> = None;
        let mut copied = 0;
        let mut at = 0;
        while let Some(unit) = units.get(at) {
            let Some((next, written)) = self.match_at(text, &units, at) else {
                at += 1;
                continue;
            };
            let end = units
                .get(next.saturating_sub(1))
                .map_or(unit.end, |last| last.end);
            let prefix = text.get(copied..unit.start).unwrap_or_default();
            charge(prefix.len())?;
            charge(written.len())?;
            let buffer = output.get_or_insert_with(|| String::with_capacity(text.len()));
            buffer.push_str(prefix);
            buffer.push_str(written);
            copied = end;
            at = next;
        }
        let tail = text.get(copied..).unwrap_or_default();
        charge(tail.len())?;
        Ok(match output {
            Some(mut buffer) => {
                buffer.push_str(tail);
                Cow::Owned(buffer)
            }
            None => Cow::Borrowed(text),
        })
    }

    /// Whether `corrected` contains each written form as often as `raw` does.
    ///
    /// Spelled forms are compared exactly, including case, as whole words.
    /// A correction may add punctuation, but not remove a dictated mark.
    #[must_use]
    pub fn preserved(&self, raw: &str, corrected: &str) -> bool {
        if self.rules.is_empty() {
            return true;
        }
        let (raw, corrected) = (composed(raw), composed(corrected));
        self.rules.iter().all(|rule| {
            let before = occurrences(&raw, &rule.written);
            let after = occurrences(&corrected, &rule.written);
            before == after || (before < after && !is_spelled(&rule.written))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(items: &[(&str, &str)]) -> Vec<Replacement> {
        items
            .iter()
            .map(|(heard, written)| Replacement {
                heard: (*heard).to_owned(),
                written: (*written).to_owned(),
            })
            .collect()
    }

    fn rules(items: &[(&str, &str)]) -> Replacements {
        Replacements::new(&pairs(items)).unwrap()
    }

    #[test]
    fn whole_words_are_replaced_whatever_their_case_or_spacing() {
        let rules = rules(&[
            ("Zorka", "Zorca"),
            ("alpha et beta", "AlphaBeta"),
            ("tango delta", "TangoDelta"),
        ]);
        for (text, expected) in [
            ("In zorka, see o'Zorka.", "In Zorca, see o'Zorca."),
            ("Two Alpha  et\u{a0}beta here", "Two AlphaBeta here"),
            ("Note in Tango Delta.", "Note in TangoDelta."),
            ("Zorka", "Zorca"),
        ] {
            assert_eq!(rules.apply(text), expected);
        }
    }

    #[test]
    fn text_without_a_whole_word_match_is_borrowed_unchanged() {
        let rules = rules(&[("Zorka", "Zorca"), ("XI", "eleven")]);
        for text in ["Zorkadev and Dzorka", "taxi, maxi, XIV", "zorka_dev", ""] {
            assert!(matches!(rules.apply(text), Cow::Borrowed(same) if same == text));
        }
        assert!(matches!(
            Replacements::default().apply("Zorka"),
            Cow::Borrowed("Zorka")
        ));
    }

    #[test]
    fn the_longest_heard_form_wins_and_output_is_not_rescanned() {
        let rules = rules(&[
            ("Tail", "Long Tail"),
            ("zorka", "Zorca"),
            ("zorka dev", "ZorkaDev"),
        ]);
        assert_eq!(rules.apply("zorka dev on Tail"), "ZorkaDev on Long Tail");
        assert_eq!(rules.apply("zorka. dev"), "Zorca. dev");
    }

    #[test]
    fn punctuation_in_a_heard_form_must_match_exactly() {
        let rules = rules(&[("lib.rs", "Lib.rs"), ("slash help", "/help")]);
        assert_eq!(rules.apply("with LIB.rs here"), "with Lib.rs here");
        assert_eq!(rules.apply("lib rs"), "lib rs");
        assert_eq!(rules.apply("type slash help."), "type /help.");
    }

    #[test]
    fn folded_characters_keep_their_source_boundaries() {
        let rules = rules(&[("strasse", "Straße"), ("éCOLE", "École")]);
        assert_eq!(rules.apply("la STRASSE et l'école"), "la Straße et l'École");
        assert_eq!(rules.apply("la straße"), "la Straße");
        assert_eq!(rules.apply("strasses"), "strasses");
    }

    #[test]
    fn combining_marks_belong_to_the_word() {
        let rules = rules(&[("cafe", "coffee"), ("ole\u{301}", "olé")]);
        for text in ["cafe\u{301}", "e\u{301}cafe", "ole\u{301}ate"] {
            assert_eq!(rules.apply(text), text);
        }
        assert_eq!(rules.apply("cafe, ole\u{301} !"), "coffee, olé !");
        assert!(!rules.preserved("coffee", "coffee\u{301}"));
    }

    #[test]
    fn heard_forms_require_a_unicode_letter_or_decimal_digit() {
        for heard in ["_", "__", "_-!", "\u{301}", "²", "Ⅳ"] {
            assert_eq!(
                Replacements::new(&pairs(&[(heard, "word")])),
                Err(ReplacementError::InvalidForm),
                "{heard:?}"
            );
        }
        let rules = rules(&[("_字", "letter"), ("٢_", "digit"), ("mark", "_")]);
        assert_eq!(rules.apply("_字 ٢_ mark"), "letter digit _");
        assert_eq!(rules.apply("a_字 ٢_b"), "a_字 ٢_b");
    }

    #[test]
    fn invalid_sets_are_rejected() {
        for (items, error) in [
            (vec![("", "x")], ReplacementError::InvalidForm),
            (vec![("x", "  ")], ReplacementError::InvalidForm),
            (vec![("...", "x")], ReplacementError::InvalidForm),
            (vec![("a\nb", "x")], ReplacementError::InvalidForm),
            (
                vec![("Zorka", "Zorca"), (" zorka ", "Other")],
                ReplacementError::DuplicateHeard,
            ),
            (
                vec![("tango  delta", "a"), ("Tango Delta", "b")],
                ReplacementError::DuplicateHeard,
            ),
        ] {
            assert_eq!(Replacements::new(&pairs(&items)), Err(error));
        }
        let long = "é".repeat(lexis_protocol::MAX_TERM_BYTES / 2 + 1);
        assert_eq!(
            Replacements::new(&pairs(&[(long.as_str(), "x")])),
            Err(ReplacementError::InvalidForm)
        );
        let many: Vec<Replacement> = (0..=MAX_REPLACEMENTS)
            .map(|index| Replacement {
                heard: format!("mot{index}"),
                written: "x".to_owned(),
            })
            .collect();
        assert_eq!(Replacements::new(&many), Err(ReplacementError::TooMany));
        assert_eq!(
            Replacements::new(&many[..MAX_REPLACEMENTS]).map(|set| set.len()),
            Ok(MAX_REPLACEMENTS)
        );
    }

    #[test]
    fn a_correction_must_keep_every_written_form() {
        let rules = rules(&[("Zorka", "Zorca"), ("xi", "eleven")]);
        let raw = "In Zorca at eleven, then Zorca.";
        for (corrected, kept) in [
            ("In Zorca, at eleven, then Zorca.", true),
            ("In Zorca at eleven, then zorca.", false),
            ("In Zorca at Eleven, then Zorca.", false),
            ("In Zorca at eleven.", false),
            ("In Zorca at eleven, then Zorca and Zorca.", false),
            ("In Zorcas at eleven, then Zorca.", false),
        ] {
            assert_eq!(rules.preserved(raw, corrected), kept, "{corrected}");
        }
        assert!(Replacements::default().preserved("a", "b"));
        assert!(rules.preserved("nothing", "something else"));
    }

    #[test]
    fn a_partial_word_match_cannot_hide_an_overlapping_written_form() {
        let repeated = rules(&[("double go", "go go"), ("twice", "é é")]);
        assert!(!repeated.preserved("Hugo go go", "Hugo go"));
        assert!(!repeated.preserved("Hugo go", "Hugo go go"));
        assert!(repeated.preserved("Hugo go go", "Hugo, go go!"));
        assert!(!repeated.preserved("cafe\u{301} é é", "café é"));
        assert_eq!(occurrences("go go go", "go go"), 1);
        assert_eq!(occurrences("Hugo go go go go", "go go"), 2);
    }

    #[test]
    fn nfc_nfd_and_apostrophe_variants_match_with_exact_spans() {
        let nfc_rule = rules(&[("café", "CAFÉ")]);
        assert_eq!(nfc_rule.apply("un cafe\u{0301} chaud"), "un CAFÉ chaud");
        assert!(nfc_rule.preserved("un CAFÉ", "un CAFE\u{0301}"));

        let nfd_rule = rules(&[("cafe\u{0301}", "caf\u{00e9}")]);
        assert_eq!(nfd_rule.apply("un café chaud"), "un café chaud");
        assert!(nfd_rule.preserved("un café", "un cafe\u{0301}"));

        let apos_rule = rules(&[("l'ami", "l’ami")]);
        assert_eq!(apos_rule.apply("bonjour l\u{2019}ami"), "bonjour l’ami");
        assert_eq!(apos_rule.apply("bonjour l'ami"), "bonjour l’ami");
        assert_eq!(
            Replacements::new(&pairs(&[("l'ami", "a"), ("l\u{2019}ami", "b")])),
            Err(ReplacementError::DuplicateHeard)
        );
    }

    #[test]
    fn punctuation_edged_written_forms_require_clean_boundaries() {
        let written_rules = rules(&[
            ("see plus plus", "C++"),
            ("at user", "@user"),
            ("c.-à-d.", "c.-à-d."),
            ("foo()", "foo()"),
        ]);
        assert!(written_rules.preserved("Use C++.", "Use C++, please."));
        assert!(!written_rules.preserved("Use C++.", "Use C++x."));
        assert!(!written_rules.preserved("Use C++.", "Use C+++."));
        assert!(written_rules.preserved("Ping @user.", "Ping (@user)."));
        assert!(!written_rules.preserved("Ping @user.", "Ping foo@user."));
        assert!(!written_rules.preserved("Ping @user.", "Ping @@user."));
        assert!(written_rules.preserved("Il part c.-à-d..", "Il part c.-à-d."));
        assert!(written_rules.preserved("(voir foo())", "(voir foo())"));

        let sym_rules = rules(&[("@user", "USER"), ("/help", "HELP"), ("C++", "Cpp")]);
        assert_eq!(sym_rules.apply("foo@user"), "foo@user");
        assert_eq!(sym_rules.apply("a/help"), "a/help");
        assert_eq!(sym_rules.apply("C++x"), "C++x");
        assert_eq!(sym_rules.apply("C+++"), "C+++");
        assert_eq!(sym_rules.apply("type /help."), "type HELP.");
    }

    #[test]
    fn full_bucketed_rule_set_matches_longest_and_preserves_order() {
        let many: Vec<Replacement> = (0..MAX_REPLACEMENTS)
            .map(|index| Replacement {
                heard: format!("mot{index}"),
                written: format!("W{index}"),
            })
            .collect();
        let set = Replacements::new(&many).expect("valid 512-rule set");
        assert_eq!(set.len(), MAX_REPLACEMENTS);
        assert_eq!(set.apply("mot0 mot255 mot511"), "W0 W255 W511");
    }

    #[test]
    fn a_correction_may_attach_or_add_punctuation_but_not_drop_it() {
        for (written, raw, corrected) in [
            (",", "bonjour , paul", "Bonjour, Paul."),
            ("?", "tu viens ?", "Tu viens?"),
            (":", "voici : la liste", "Voici: la liste"),
            ("%", "dix %", "10%"),
            ("€", "10 €", "10€"),
            ("-", "peut - être", "Peut-être"),
            ("(", "foo ( bar", "foo(bar"),
            ("/", "src / main", "src/main"),
        ] {
            let rules = rules(&[("mark", written)]);
            assert!(rules.preserved(raw, corrected), "{written}");
            assert!(rules.preserved("a b", corrected), "{written}");
            assert!(!rules.preserved(raw, "a b"), "{written}");
        }
    }
}
