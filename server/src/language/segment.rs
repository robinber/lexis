//! Unicode sentence candidates with conservative guards for early proofreading.

use icu_properties::{
    CodePointMapData, CodePointSetData,
    props::{Cased, QuotationMark, SentenceBreak},
};
use icu_segmenter::SentenceSegmenter;

use super::{JoinPolicy, LanguagePack};
use crate::{
    literals::match_standalone_command,
    text::{casefold_cow, is_decimal, is_letter, is_word},
};

/// Three slices of the original input. The separator may contain zero or
/// multiple Unicode whitespace characters, independently of the join policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Split<'a> {
    /// The first complete sentence, without trailing whitespace.
    pub prefix: &'a str,
    /// The whitespace between the sentence and what follows.
    pub separator: &'a str,
    /// Everything after the separator.
    pub rest: &'a str,
}

pub(crate) fn terminal(ch: char) -> bool {
    matches!(
        CodePointMapData::<SentenceBreak>::new().get(ch),
        SentenceBreak::ATerm | SentenceBreak::STerm
    )
}

fn is_complete_word(word: &str) -> bool {
    let mut letters = 0usize;
    let mut prev_letter = false;
    let mut chars = word.chars().peekable();
    while let Some(ch) = chars.next() {
        if is_letter(ch) {
            letters += 1;
            prev_letter = true;
        } else if matches!(ch, '\'' | '\u{2019}' | '-')
            && prev_letter
            && chars.peek().copied().is_some_and(is_letter)
        {
            prev_letter = false;
        } else {
            return false;
        }
    }
    letters >= 3
}

/// Whether `text` ends with a complete sentence.
///
/// The segmenter also reports a boundary at the end of an unfinished buffer,
/// so this requires an actual stop and rejects ambiguous punctuation.
#[must_use]
pub fn complete(pack: &LanguagePack, text: &str) -> bool {
    let mut chars = text.chars();
    let Some(stop) = chars.next_back().filter(|&ch| terminal(ch)) else {
        return false;
    };
    let body = chars.as_str();
    if chars
        .next_back()
        .is_some_and(|ch| terminal(ch) || ch == '\u{2026}')
    {
        return false;
    }
    let trimmed = body.trim_end_matches(char::is_whitespace);
    if trimmed.is_empty()
        || trimmed
            .chars()
            .next_back()
            .is_some_and(|ch| terminal(ch) || ch == '\u{2026}')
    {
        return false;
    }
    // ATerm covers stops that may instead introduce a decimal or abbreviation.
    if CodePointMapData::<SentenceBreak>::new().get(stop) != SentenceBreak::ATerm {
        return true;
    }
    let last_word = trimmed
        .rsplit_once(char::is_whitespace)
        .map_or(trimmed, |(_, word)| word);
    is_complete_word(last_word)
        && !pack
            .abbreviations()
            .contains(casefold_cow(last_word).as_ref())
}

/// Whether `side` holds quoted material, a path, an email address or a dotted
/// name. An apostrophe inside a word is an ordinary part of the text.
#[must_use]
pub fn has_boundary_literal(side: &str) -> bool {
    has_literal(side, true)
}

/// A space between segments terminates a path, address or dotted name.
/// A quote or backtick can still enclose later sentences. Keep the whole
/// block together in that case, even if some delimiters appear paired.
pub(crate) fn blocks_later_boundary(pack: &LanguagePack, side: &str) -> bool {
    has_literal(side, pack.join() == JoinPolicy::Compact)
}

fn has_literal(side: &str, include_tokens: bool) -> bool {
    let quotes = CodePointSetData::new::<QuotationMark>();
    let mut rest = side;
    let mut prev: Option<char> = None;
    loop {
        let mut iter = rest.chars();
        let Some(ch) = iter.next() else {
            return false;
        };
        let after = iter.as_str();
        let next = iter.next();
        // Only a standalone slash command followed by whitespace is safe.
        if include_tokens
            && ch == '/'
            && prev.is_none_or(char::is_whitespace)
            && let Some(end) = match_standalone_command(rest)
            && let Some(tail) = rest.get(end..)
        {
            let mut tail_chars = tail.chars();
            if let Some(ws) = tail_chars.next().filter(|&c| char::is_whitespace(c)) {
                prev = Some(ws);
                rest = tail_chars.as_str();
                continue;
            }
        }
        let protected = match ch {
            '\'' | '\u{2019}' => !prev.is_some_and(is_word) || !next.is_some_and(is_word),
            '.' => {
                include_tokens
                    && prev.is_some_and(is_word)
                    && next.is_some_and(|c| is_word(c) && !is_decimal(c) && c != '_')
            }
            '/' | '@' => include_tokens,
            '`' => true,
            _ => quotes.contains(ch),
        };
        if protected {
            return true;
        }
        prev = Some(ch);
        rest = after;
    }
}

fn uncased_letter(ch: char) -> bool {
    is_letter(ch) && !CodePointSetData::new::<Cased>().contains(ch)
}

// Compact writing need not have whitespace between words. Require at least
// two uncased letters in this sentence, never counting the next sentence.
fn compact_context(pack: &LanguagePack, text: &str) -> bool {
    pack.join() == JoinPolicy::Compact
        && text
            .chars()
            .take_while(|&ch| !terminal(ch))
            .filter(|&ch| uncased_letter(ch))
            .nth(1)
            .is_some()
}

fn safe_pair(pack: &LanguagePack, left: &str, right: &str, committed: bool) -> bool {
    // Inverted question and exclamation marks precede the initial letter.
    let start = right
        .strip_prefix(['\u{00bf}', '\u{00a1}'])
        .unwrap_or(right);
    if !start
        .chars()
        .next()
        .is_some_and(|ch| ch.is_uppercase() || uncased_letter(ch))
        || !complete(pack, left)
        || has_boundary_literal(left)
        || has_boundary_literal(right)
    {
        return false;
    }
    // A space after a one-character sentence must not let the next sentence
    // satisfy the compact preview's minimum context.
    let first = if pack.join() == JoinPolicy::Compact {
        right.split_inclusive(terminal).next().unwrap_or(right)
    } else {
        right
    };
    let mut words = first.split_whitespace();
    let _first_word = words.next();
    if words.any(|word| word.chars().any(is_letter)) {
        true
    } else {
        compact_context(pack, first) || (committed && complete(pack, first))
    }
}

/// Whether two independently recognized chunks can be proofread separately.
#[must_use]
pub fn boundary(pack: &LanguagePack, left: &str, right: &str, committed: bool) -> bool {
    if !safe_pair(pack, left, right, committed) {
        return false;
    }
    let separator = pack.join().separator();
    let text = [left, separator, right].concat();
    SentenceSegmenter::new(Default::default())
        .segment_str(&text)
        .any(|offset| offset == left.len() + separator.len())
}

fn interior_breaks(text: &str) -> impl Iterator<Item = usize> {
    SentenceSegmenter::new(Default::default())
        .segment_str(text)
        .skip(1)
        .take_while(move |&offset| offset < text.len())
}

fn split_at<'a>(pack: &LanguagePack, text: &'a str, offset: usize) -> Option<Split<'a>> {
    let (before, rest) = text.split_at_checked(offset)?;
    let prefix = before.trim_end_matches(char::is_whitespace);
    let mut chars = prefix.chars();
    chars.next_back()?;
    let body = chars.as_str();
    let enough = body.split_whitespace().nth(1).is_some() || compact_context(pack, body);
    (enough && safe_pair(pack, prefix, rest, false)).then_some(Split {
        prefix,
        separator: before.strip_prefix(prefix)?,
        rest,
    })
}

/// Find the first interior sentence break with enough context on both sides.
#[must_use]
pub fn split<'a>(pack: &LanguagePack, text: &'a str) -> Option<Split<'a>> {
    interior_breaks(text).find_map(|offset| split_at(pack, text, offset))
}

/// Check only the break closest to the byte midpoint of a confirmed block.
/// This scans the full sides once even when many sentences are ambiguous.
pub(crate) fn retry_split<'a>(pack: &LanguagePack, text: &'a str) -> Option<Split<'a>> {
    let offset = interior_breaks(text).min_by_key(|&offset| offset.abs_diff(text.len() / 2))?;
    split_at(pack, text, offset)
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

    #[test]
    fn oversized_blocks_keep_ambiguous_and_protected_text_together() {
        let pack = crate::language::french();
        for text in [
            "One unfinished sentence",
            "The name is Mme. Next sentence.",
            "First sentence. lower case.",
            "He said «one. Next sentence.",
            "He said «one “two” here. Next sentence.",
            "Use `this code. Next sentence.",
            "Open src/main.rs here. Next sentence.",
            "First sentence. Contact user@example.org here.",
        ] {
            assert_eq!(retry_split(&pack, text), None, "{text}");
        }
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Cases {
        code: String,
        join: String,
        abbreviations: Vec<String>,
        accept: Vec<[String; 3]>,
        reject: Vec<[String; 2]>,
    }

    #[test]
    fn multilingual_lookahead_preserves_exact_source_slices() -> anyhow::Result<()> {
        let cases: Vec<Cases> =
            serde_json::from_str(include_str!("../../tests/fixtures/segments.json"))?;
        assert!(!cases.is_empty());
        for case in cases {
            let mut resource = crate::language::test_pack();
            resource["code"] = case.code.into();
            resource["join"] = case.join.into();
            resource["abbreviations"] = case.abbreviations.into();
            let pack = LanguagePack::parse(&serde_json::to_vec(&resource)?)?;
            for [prefix, separator, rest] in case.accept {
                let text = format!("{prefix}{separator}{rest}");
                let parts = split(&pack, &text).expect("safe interior break");
                assert_eq!(parts.prefix, prefix);
                assert_eq!(parts.separator, separator);
                assert_eq!(parts.rest, rest);
                assert!(complete(&pack, &prefix));
                assert!(boundary(&pack, &prefix, &rest, false));
                assert!(boundary(&pack, &prefix, &rest, true));
                assert!(split(&pack, &prefix).is_none());
            }
            for [left, right] in case.reject {
                let text = format!("{left}{}{right}", pack.join().separator());
                assert!(!boundary(&pack, &left, &right, false), "{text}");
                assert!(split(&pack, &text).is_none(), "{text}");
            }
        }
        Ok(())
    }

    #[test]
    fn has_boundary_literal_handles_slash_commands_and_all_boundary_tokens() {
        for safe in [
            "bonjour tout le monde",
            "/cmd next",
            "run /team.service:sync ok",
            "/one /two\tthree",
            "/e\u{0301} ok",
            "/e\u{0301}.a ok",
            "l'arbre et l\u{2019}eau",
            "version 1.2 et foo._bar",
            "fin de phrase.",
        ] {
            assert!(!has_boundary_literal(safe), "expected safe: {safe:?}");
        }
        for protected in [
            "/cmd",
            "run /cmd",
            "/cmd. next",
            "/cmd/sub next",
            "a/b next",
            "/\u{0301} next",
            "/e\u{0301}.\u{0301} next",
            "'quoted",
            "quoted'",
            "\u{2019}quoted",
            "quoted\u{2019}",
            "foo.bar",
            "`code`",
            "user@example",
            "\"quote\"",
            "\u{00ab}citation\u{00bb}",
        ] {
            assert!(
                has_boundary_literal(protected),
                "expected protected: {protected:?}"
            );
        }
    }

    #[test]
    fn a_space_ends_a_token_but_cannot_close_a_quote() -> anyhow::Result<()> {
        let spaced = crate::language::french();
        let mut data = crate::language::test_pack();
        data["join"] = "compact".into();
        let compact = LanguagePack::parse(&serde_json::to_vec(&data)?)?;
        for token in [
            "src/main.rs",
            "user@example.org",
            "/team.service:sync",
            "a/b",
        ] {
            assert!(has_boundary_literal(token));
            assert!(!blocks_later_boundary(&spaced, token));
            assert!(blocks_later_boundary(&compact, token));
        }
        for pack in [&*spaced, &compact] {
            assert!(!blocks_later_boundary(pack, "l’arbre"));
            assert!(!blocks_later_boundary(pack, "Run /cmd now."));
            for quoted in ["'word", "a/b and `code", "a@b then «one “two”"] {
                assert!(blocks_later_boundary(pack, quoted));
            }
        }
        Ok(())
    }

    #[test]
    fn complete_handles_trailing_whitespace_single_word_and_uppercase_abbreviations()
    -> anyhow::Result<()> {
        let mut resource = crate::language::test_pack();
        resource["abbreviations"] = serde_json::json!(["etc", "env"]);
        let pack = LanguagePack::parse(&serde_json::to_vec(&resource)?)?;

        assert!(complete(&pack, "Bonjour."));
        assert!(complete(&pack, "Bonjour   ."));
        assert!(complete(&pack, "Un mot?"));
        assert!(complete(&pack, "Un mot !"));
        assert!(complete(&pack, "C'est aujourd'hui."));
        assert!(complete(&pack, "C'est l'école."));
        assert!(complete(&pack, "C'est peut-être."));
        assert!(complete(&pack, "Cet après-midi."));
        assert!(!complete(&pack, "."));
        assert!(!complete(&pack, "   ."));
        assert!(!complete(&pack, " ?"));
        assert!(!complete(&pack, "Bonjour.."));
        assert!(!complete(&pack, "Bonjour ? !"));
        assert!(!complete(&pack, "Bonjour\u{2026}."));
        assert!(!complete(&pack, "Un instant\u{2026} !"));
        assert!(!complete(&pack, "etc."));
        assert!(!complete(&pack, "ETC."));
        assert!(!complete(&pack, "Voir ETC  ."));
        assert!(!complete(&pack, "Env."));
        assert!(!complete(&pack, "ab."));
        assert!(!complete(&pack, "a-b."));
        assert!(!complete(&pack, "-abc."));
        assert!(!complete(&pack, "abc-."));
        assert!(!complete(&pack, "a--b."));
        Ok(())
    }

    #[test]
    fn boundary_accepts_numeric_second_token_and_committed_spaced_punctuation() -> anyhow::Result<()>
    {
        let pack = crate::language::french();
        assert!(boundary(
            &pack,
            "Premier point.",
            "Dans 5 minutes je pars.",
            false
        ));
        assert!(!boundary(&pack, "Première phrase.", "Merci !", false));
        assert!(boundary(&pack, "Première phrase.", "Merci !", true));
        assert!(!boundary(&pack, "Bonjour ? !", "Nous partons.", true));
        Ok(())
    }
}
