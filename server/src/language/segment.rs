//! Unicode sentence candidates with conservative guards for early proofreading.

use icu_properties::{
    CodePointMapData, CodePointSetData,
    props::{Cased, QuotationMark, SentenceBreak},
};
use icu_segmenter::SentenceSegmenter;

use super::{JoinPolicy, LanguagePack};
use crate::literals::{
    is_py_alpha, is_py_decimal, is_py_whitespace, is_py_word, match_standalone_command,
    py_casefold_cow, py_split_whitespace,
};

/// Three slices of the original input. The separator may contain zero or
/// multiple Unicode whitespace characters, independently of the join policy.
pub(crate) struct Split<'a> {
    pub(crate) prefix: &'a str,
    pub(crate) separator: &'a str,
    pub(crate) rest: &'a str,
}

fn terminal(ch: char) -> bool {
    matches!(
        CodePointMapData::<SentenceBreak>::new().get(ch),
        SentenceBreak::ATerm | SentenceBreak::STerm
    )
}

/// ICU also emits a boundary at the end of an unfinished buffer. Require
/// an actual stop and reject ambiguous punctuation before speculating.
pub(crate) fn complete(pack: &LanguagePack, text: &str) -> bool {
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
    let trimmed = body.trim_end_matches(is_py_whitespace);
    if trimmed.is_empty() {
        return false;
    }
    // ATerm covers stops that may instead introduce a decimal or abbreviation.
    if CodePointMapData::<SentenceBreak>::new().get(stop) != SentenceBreak::ATerm {
        return true;
    }
    let last_word = trimmed
        .rsplit_once(is_py_whitespace)
        .map_or(trimmed, |(_, word)| word);
    last_word.chars().count() >= 3
        && last_word.chars().all(is_py_alpha)
        && !pack
            .abbreviations()
            .contains(py_casefold_cow(last_word).as_ref())
}

// Protect quoted material, paths, email addresses and dotted names. An
// apostrophe inside a word is an ordinary part of the text.
pub(crate) fn has_boundary_literal(side: &str) -> bool {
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
        if ch == '/'
            && prev.is_none_or(is_py_whitespace)
            && let Some(end) = match_standalone_command(rest)
            && let Some(tail) = rest.get(end..)
        {
            let mut tail_chars = tail.chars();
            if let Some(ws) = tail_chars.next().filter(|&c| is_py_whitespace(c)) {
                prev = Some(ws);
                rest = tail_chars.as_str();
                continue;
            }
        }
        let protected = match ch {
            '\'' | '\u{2019}' => !prev.is_some_and(is_py_word) || !next.is_some_and(is_py_word),
            '.' => {
                prev.is_some_and(is_py_word)
                    && next.is_some_and(|c| is_py_word(c) && !is_py_decimal(c) && c != '_')
            }
            '/' | '`' | '@' => true,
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
    is_py_alpha(ch) && !CodePointSetData::new::<Cased>().contains(ch)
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
    match py_split_whitespace(first).nth(1) {
        Some(second) => second.chars().any(is_py_alpha),
        None => compact_context(pack, first) || (committed && complete(pack, first)),
    }
}

/// Check the actual join between two independently recognized chunks.
pub(crate) fn boundary(pack: &LanguagePack, left: &str, right: &str, committed: bool) -> bool {
    if !safe_pair(pack, left, right, committed) {
        return false;
    }
    let separator = pack.join().separator();
    let text = [left, separator, right].concat();
    SentenceSegmenter::new(Default::default())
        .segment_str(&text)
        .any(|offset| offset == left.len() + separator.len())
}

/// Find the first interior break with enough context on both sides.
pub(crate) fn split<'a>(pack: &LanguagePack, text: &'a str) -> Option<Split<'a>> {
    SentenceSegmenter::new(Default::default())
        .segment_str(text)
        .skip(1)
        .take_while(|&offset| offset < text.len())
        .find_map(|offset| {
            let (before, rest) = text.split_at_checked(offset)?;
            let prefix = before.trim_end_matches(is_py_whitespace);
            let mut chars = prefix.chars();
            chars.next_back()?;
            let body = chars.as_str();
            let enough = py_split_whitespace(body).nth(1).is_some() || compact_context(pack, body);
            (enough && safe_pair(pack, prefix, rest, false)).then_some(Split {
                prefix,
                separator: before.strip_prefix(prefix)?,
                rest,
            })
        })
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::*;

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
    fn complete_handles_trailing_whitespace_single_word_and_uppercase_abbreviations()
    -> anyhow::Result<()> {
        let mut resource = crate::language::test_pack();
        resource["abbreviations"] = serde_json::json!(["etc", "env"]);
        let pack = LanguagePack::parse(&serde_json::to_vec(&resource)?)?;

        assert!(complete(&pack, "Bonjour."));
        assert!(complete(&pack, "Bonjour   ."));
        assert!(complete(&pack, "Un mot?"));
        assert!(complete(&pack, "Un mot !"));
        assert!(!complete(&pack, "."));
        assert!(!complete(&pack, "   ."));
        assert!(!complete(&pack, " ?"));
        assert!(!complete(&pack, "Bonjour.."));
        assert!(!complete(&pack, "Bonjour\u{2026}."));
        assert!(!complete(&pack, "etc."));
        assert!(!complete(&pack, "ETC."));
        assert!(!complete(&pack, "Voir ETC  ."));
        assert!(!complete(&pack, "Env."));
        assert!(!complete(&pack, "ab."));
        Ok(())
    }
}
