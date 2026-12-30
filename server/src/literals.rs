//! Ordered literal values that proofreading must leave unchanged.
//!
//! Compare numbers, versions, commands, paths and addresses in their original
//! spelling and order.

use icu_properties::{CodePointMapData, props::LineBreak};

use crate::text::{is_decimal, is_letter, is_mark, is_word};

/// Extract all protected literals from `text` in left-to-right non-overlapping
/// order.
///
/// Recognized categories, in exact alternation priority order:
/// 1. Explicit paths, addresses and slash commands (longest span first)
/// 2. Pre-release or build-tagged versions
/// 3. Versions prefixed with `v` or `V`
/// 4. Signed, decimal, or scientific numbers, including Arabic separators
#[must_use]
pub fn extract_literals(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let has_paths_or_addresses = text.contains(['/', '\\', '@']);
    let mut results = Vec::new();
    let mut index = 0;

    while index < chars.len() {
        let prev_is_word = index
            .checked_sub(1)
            .and_then(|prev| chars.get(prev))
            .is_some_and(|&(_, ch)| is_literal_neighbor(ch));

        let technical = if has_paths_or_addresses {
            match_path_or_address(text, &chars, index)
        } else {
            None
        };
        let matched_end = match_command_chain(&chars, index, prev_is_word)
            .max(technical)
            .or_else(|| match_tagged_version(&chars, index, prev_is_word))
            .or_else(|| match_prefixed_version(&chars, index, prev_is_word))
            .or_else(|| match_number(&chars, index, prev_is_word));

        if let Some(end) = matched_end {
            let start_byte = byte_offset(text, &chars, index);
            let end_byte = byte_offset(text, &chars, end);
            if let Some(slice) = text.get(start_byte..end_byte) {
                results.push(slice);
            }
            index = end;
        } else {
            index += 1;
        }
    }

    results
}

/// Compare protected values in their original spelling and order.
#[must_use]
pub fn preserves_literals(raw: &str, text: &str) -> bool {
    extract_literals(raw) == extract_literals(text)
}

#[inline]
fn char_at(chars: &[(usize, char)], index: usize) -> Option<char> {
    chars.get(index).map(|&(_, ch)| ch)
}

#[inline]
fn byte_offset(text: &str, chars: &[(usize, char)], index: usize) -> usize {
    chars.get(index).map_or(text.len(), |&(offset, _)| offset)
}

// A command or version can touch running text in scripts that allow breaks
// without spaces. Keep these boundaries local to literal recognition.
fn compact_letter(ch: char) -> bool {
    !ch.is_ascii()
        && is_letter(ch)
        && matches!(
            CodePointMapData::<LineBreak>::new().get(ch),
            LineBreak::Ideographic
                | LineBreak::ConditionalJapaneseStarter
                | LineBreak::ComplexContext
                | LineBreak::H2
                | LineBreak::H3
                | LineBreak::JL
                | LineBreak::JV
                | LineBreak::JT
        )
}

fn is_literal_neighbor(ch: char) -> bool {
    is_word(ch) && !compact_letter(ch)
}

fn follows_compact_text(chars: &[(usize, char)], start: usize) -> bool {
    start
        .checked_sub(1)
        .and_then(|i| char_at(chars, i))
        .is_some_and(compact_letter)
}

fn token_char(ch: char) -> bool {
    is_word(ch) || is_mark(ch) || matches!(ch, '-' | '+' | '.' | '@' | '%' | '~' | '/' | '\\')
}

fn email_address(token: &str) -> bool {
    let Some((local, domain)) = token.split_once('@') else {
        return false;
    };
    let Some((_, suffix)) = domain.rsplit_once('.') else {
        return false;
    };
    !local.contains(['/', '\\'])
        && local.split('.').all(|part| part.chars().any(is_word))
        && suffix.chars().any(is_letter)
        && domain.split('.').all(|label| {
            !label.is_empty()
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .chars()
                    .all(|ch| is_letter(ch) || is_decimal(ch) || is_mark(ch) || ch == '-')
        })
}

fn explicit_path(token: &str) -> bool {
    // Test the final component while keeping any directory separator in the span.
    let Some((parent, name)) = token.trim_end_matches(['/', '\\']).rsplit_once(['/', '\\']) else {
        return false;
    };
    // Keep commands embedded in compact text under the existing command rules.
    if token.starts_with(compact_letter) || token.contains("//") || !name.chars().any(is_word) {
        return false;
    }
    if token.starts_with('/') || matches!(token.split(['/', '\\']).next(), Some("." | ".." | "~")) {
        return true;
    }
    // A bare slash between words or digits can be ordinary prose or a ratio.
    !parent.is_empty()
        && name
            .rsplit_once('.')
            .is_some_and(|(_, ext)| ext.chars().any(is_letter))
}

// Inspect each candidate only at its left edge. Embedded numbers and versions
// belong to a recognized token. Otherwise the ordinary matchers still see them.
fn match_path_or_address(text: &str, chars: &[(usize, char)], start: usize) -> Option<usize> {
    let first = char_at(chars, start)?;
    if !token_char(first)
        || start
            .checked_sub(1)
            .and_then(|i| char_at(chars, i))
            .is_some_and(token_char)
    {
        return None;
    }
    let begin = byte_offset(text, chars, start);
    let rest = text.get(begin..)?;
    let scheme = ["https://", "http://"].into_iter().find(|scheme| {
        rest.get(..scheme.len())
            .is_some_and(|s| s.eq_ignore_ascii_case(scheme))
    });
    let drive = first.is_ascii_alphabetic()
        && char_at(chars, start + 1) == Some(':')
        && matches!(char_at(chars, start + 2), Some('/' | '\\'));
    // Both prefixes are ASCII, so their byte lengths are character counts.
    let mut end = if let Some(scheme) = scheme {
        let host = start + scheme.len();
        char_at(chars, host).filter(|&ch| is_word(ch) || ch == '[')?;
        host
    } else if drive {
        start + 3
    } else {
        start
    };
    let mut parentheses = 0_usize;
    let mut brackets = 0_usize;
    while let Some(ch) = char_at(chars, end) {
        if scheme.is_some() {
            match ch {
                '(' => parentheses += 1,
                ')' if parentheses > 0 => parentheses -= 1,
                '[' => brackets += 1,
                ']' if brackets > 0 => brackets -= 1,
                ':' | '?' | '&' | '=' | '#' | '!' | '$' | '\'' | '*' | ',' | ';' => {}
                _ if !token_char(ch) => break,
                _ => {}
            }
        } else if !token_char(ch) {
            break;
        }
        end += 1;
    }
    // Keep punctuation inside a URL, but leave sentence punctuation editable.
    while end > start
        && matches!(
            char_at(chars, end - 1),
            Some('.' | '?' | ':' | ',' | ';' | '!' | '\'')
        )
    {
        end -= 1;
    }
    let token = text.get(begin..byte_offset(text, chars, end))?;
    if scheme.is_some() || email_address(token) {
        return Some(end);
    }
    if (drive && end > start + 3) || explicit_path(token) {
        // A path prefix must not hide a command suffix such as ./agent:sync.
        if char_at(chars, end) == Some(':')
            && let Some(suffix) = identifier_end(chars, end + 1, false, is_command_char, ":./")
        {
            end = suffix;
        }
        return Some(end);
    }
    None
}

// Keep marks attached without normalization. Only a marker embedded in
// compact text can have a trailing run of prose. A further component or
// identifier character makes an internal run part of the protected spelling.
fn identifier_end(
    chars: &[(usize, char)],
    start: usize,
    embedded: bool,
    allowed: impl Fn(char) -> bool,
    separators: &str,
) -> Option<usize> {
    let mut cursor = start;
    loop {
        let first = char_at(chars, cursor).filter(|&ch| allowed(ch))?;
        let mut trim = embedded && !compact_letter(first);
        let mut suffix = None;
        cursor += 1;
        while let Some(ch) = char_at(chars, cursor) {
            if allowed(ch) {
                if trim && compact_letter(ch) {
                    // An explicit identifier joiner binds the following script
                    // to the same component even inside continuous text.
                    if matches!(char_at(chars, cursor - 1), Some('-' | '_' | '+')) {
                        trim = false;
                    } else {
                        suffix.get_or_insert(cursor);
                    }
                } else if suffix.is_some()
                    && matches!(ch, 'v' | 'V')
                    && char_at(chars, cursor + 1).is_some_and(is_decimal)
                {
                    // The prose introduces another protected value.
                    return suffix;
                } else {
                    suffix = None;
                }
            } else if !is_mark(ch) {
                break;
            }
            cursor += 1;
        }
        if suffix.is_some() && char_at(chars, cursor) == Some('/') {
            // Embedded prose can separate two commands.
            return suffix;
        }
        if char_at(chars, cursor).is_some_and(|ch| separators.contains(ch))
            && char_at(chars, cursor + 1).is_some_and(&allowed)
        {
            cursor += 1;
            continue;
        }
        return Some(suffix.unwrap_or(cursor));
    }
}

#[inline]
fn is_command_char(ch: char) -> bool {
    is_word(ch) || ch == '-'
}

#[inline]
fn is_semver_tail_char(ch: char) -> bool {
    is_word(ch) || ch == '+' || ch == '-'
}

#[inline]
fn is_number_sign(ch: char) -> bool {
    matches!(ch, '+' | '\u{2212}' | '-')
}

/// Match a standalone slash command (`prev` is start-of-string or whitespace, so
/// never embedded in compact text) with optional colon- or dot-separated
/// components.
///
/// Returns the byte offset immediately after the matched command.
pub(crate) fn match_standalone_command(text: &str) -> Option<usize> {
    let mut rest = text.strip_prefix('/')?;
    loop {
        let mut chars = rest.chars();
        chars.next().filter(|&ch| is_command_char(ch))?;
        rest = chars.as_str();
        loop {
            let mut next_chars = rest.chars();
            match next_chars.next() {
                Some(ch) if is_command_char(ch) || is_mark(ch) => {
                    rest = next_chars.as_str();
                }
                _ => break,
            }
        }
        let mut sep_chars = rest.chars();
        if let Some(':' | '.') = sep_chars.next()
            && sep_chars.clone().next().is_some_and(is_command_char)
        {
            rest = sep_chars.as_str();
            continue;
        }
        return Some(text.len() - rest.len());
    }
}

/// Match consecutive commands as a single path.
fn match_command_chain(chars: &[(usize, char)], start: usize, prev_is_word: bool) -> Option<usize> {
    if prev_is_word {
        return None;
    }
    if char_at(chars, start) != Some('/') {
        return None;
    }
    identifier_end(
        chars,
        start + 1,
        follows_compact_text(chars, start),
        is_command_char,
        ":./",
    )
}

/// Match a dotted version and its complete pre-release or build tag.
fn match_tagged_version(
    chars: &[(usize, char)],
    start: usize,
    prev_is_word: bool,
) -> Option<usize> {
    if prev_is_word {
        return None;
    }
    let mut cursor = start;
    if matches!(char_at(chars, cursor), Some('v' | 'V')) {
        cursor += 1;
    }
    let first_digits_start = cursor;
    while char_at(chars, cursor).is_some_and(is_decimal) {
        cursor += 1;
    }
    if cursor == first_digits_start {
        return None;
    }
    let mut dot_groups = 0usize;
    while char_at(chars, cursor) == Some('.') {
        if !char_at(chars, cursor + 1).is_some_and(is_decimal) {
            break;
        }
        cursor += 1;
        while char_at(chars, cursor).is_some_and(is_decimal) {
            cursor += 1;
        }
        dot_groups += 1;
    }
    if dot_groups == 0 {
        return None;
    }
    if !matches!(char_at(chars, cursor), Some('-' | '+')) {
        return None;
    }
    identifier_end(
        chars,
        cursor + 1,
        follows_compact_text(chars, start),
        is_semver_tail_char,
        ".",
    )
}

/// Backtracks across dotted `\d+` groups from longest to shortest so that
/// inputs like `v1.2a` yield `v1` before falling through on `2`.
fn match_prefixed_version(
    chars: &[(usize, char)],
    start: usize,
    prev_is_word: bool,
) -> Option<usize> {
    if prev_is_word || !matches!(char_at(chars, start), Some('v' | 'V')) {
        return None;
    }
    let mut cursor = start + 1;
    let digits_start = cursor;
    while char_at(chars, cursor).is_some_and(is_decimal) {
        cursor += 1;
    }
    if cursor == digits_start {
        return None;
    }
    // Backtracking inside a `\d+` group would leave a digit (`\w`) immediately
    // after the end, failing `(?!\w)`. Only full group endpoints can succeed.
    let mut best = (!char_at(chars, cursor).is_some_and(is_literal_neighbor)).then_some(cursor);
    while char_at(chars, cursor) == Some('.') {
        if !char_at(chars, cursor + 1).is_some_and(is_decimal) {
            break;
        }
        cursor += 1;
        while char_at(chars, cursor).is_some_and(is_decimal) {
            cursor += 1;
        }
        if !char_at(chars, cursor).is_some_and(is_literal_neighbor) {
            best = Some(cursor);
        }
    }
    best
}

/// Include any leading sign and the optional scientific exponent.
fn match_number(chars: &[(usize, char)], start: usize, prev_is_word: bool) -> Option<usize> {
    let first = char_at(chars, start)?;
    // Keep an explicit minus or signed non-ASCII digits adjacent to letters.
    // An ASCII hyphen in a word or between numbers is still a separator.
    let signed = is_number_sign(first)
        && (!prev_is_word
            || (first == '\u{2212}'
                || char_at(chars, start + 1).is_some_and(|ch| !ch.is_ascii() && is_decimal(ch)))
                && start
                    .checked_sub(1)
                    .and_then(|i| char_at(chars, i))
                    .is_some_and(is_letter));
    let (core_start, core_prev_is_word) = if signed {
        (start + 1, false)
    } else {
        (start, prev_is_word)
    };

    let mut cursor = match_number_core(chars, core_start, core_prev_is_word)?;

    // Optional exponent `(?:[eE][+−-]?\d+)?`.
    if matches!(char_at(chars, cursor), Some('e' | 'E')) {
        let mut exp_cursor = cursor + 1;
        if char_at(chars, exp_cursor).is_some_and(is_number_sign) {
            exp_cursor += 1;
        }
        let exp_digits_start = exp_cursor;
        while char_at(chars, exp_cursor).is_some_and(is_decimal) {
            exp_cursor += 1;
        }
        if exp_cursor > exp_digits_start {
            cursor = exp_cursor;
        }
    }

    Some(cursor)
}

fn match_number_core(chars: &[(usize, char)], start: usize, prev_is_word: bool) -> Option<usize> {
    let ch = char_at(chars, start)?;
    if is_decimal(ch) {
        let mut cursor = start + 1;
        while char_at(chars, cursor).is_some_and(is_decimal) {
            cursor += 1;
        }
        // U+066B separates the fraction and U+066C groups digits.
        while matches!(
            char_at(chars, cursor),
            Some('.' | ',' | '\u{066b}' | '\u{066c}')
        ) {
            if !char_at(chars, cursor + 1).is_some_and(is_decimal) {
                break;
            }
            cursor += 1;
            while char_at(chars, cursor).is_some_and(is_decimal) {
                cursor += 1;
            }
        }
        return Some(cursor);
    }
    if !prev_is_word
        && matches!(ch, '.' | ',' | '\u{066b}')
        && char_at(chars, start + 1).is_some_and(is_decimal)
    {
        let mut cursor = start + 2;
        while char_at(chars, cursor).is_some_and(is_decimal) {
            cursor += 1;
        }
        return Some(cursor);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multilingual_literals_keep_exact_spelling_and_allow_edits_around_them()
    -> Result<(), serde_json::Error> {
        #[derive(serde::Deserialize)]
        struct Case {
            raw: String,
            literals: Vec<String>,
            accepted: String,
            rejected: Vec<String>,
        }

        let cases: Vec<Case> =
            serde_json::from_str(include_str!("../tests/fixtures/protected.json"))?;
        assert!(!cases.is_empty());
        for case in cases {
            assert_eq!(extract_literals(&case.raw), case.literals, "{}", case.raw);
            assert!(
                preserves_literals(&case.raw, &case.accepted),
                "{}",
                case.accepted
            );
            assert!(!case.rejected.is_empty());
            for changed in case.rejected {
                assert!(!preserves_literals(&case.raw, &changed), "{changed}");
            }
        }
        Ok(())
    }

    #[test]
    fn words_are_editable() {
        assert!(preserves_literals("High or low?", "Medium?"));
        assert!(preserves_literals("Set xhigh.", "Use the default."));
    }

    #[test]
    fn punctuation_and_text_around_literals_can_change() {
        assert!(preserves_literals(
            "try /\u{0394}elta-2 on 4.6.1",
            "Try /\u{0394}elta-2 with version 4.6.1."
        ));
        assert!(preserves_literals("tool-2: -1.5e+4", "Tool 2 (-1.5e+4)."));
        assert!(preserves_literals("steps 1-3", "Steps 1 to 3."));
    }

    #[test]
    fn numeric_signs_and_exponents_are_part_of_the_value() {
        for (raw, text) in [
            ("\u{2212}12,5", "+12,5"),
            ("-12.5", "12.5"),
            ("12", "+12"),
            ("x=-.5", "x=+.5"),
            ("1e-3", "1e+3"),
            ("+2.5E\u{2212}4", "+2.5E4"),
            ("1e3", "1 3"),
        ] {
            assert!(!preserves_literals(raw, text), "{raw} vs {text}");
        }
    }

    #[test]
    fn values_cannot_change_or_disappear() {
        for (raw, text) in [
            ("/agent:explain", "/agent:deploy"),
            ("/team.service:sync", "/team.service:stop"),
            ("/folder/file.txt", "/folder/file.log"),
            ("v1.2.3-beta.1", "v1.2.3-rc.1"),
            ("v1.2", "1.2"),
            ("1.2.3+linux", "1.2.3+mac"),
            ("0,5", "0.5"),
            ("04", "4"),
            ("4.6", "4.6.1"),
            ("/Apply", "/apply"),
            ("/run-all", "/run"),
            ("/run", "run"),
            ("run", "/run"),
            ("/run /run", "/run"),
            ("3 /run", "/run 3"),
        ] {
            assert!(!preserves_literals(raw, text), "{raw} vs {text}");
        }
    }

    #[test]
    fn backtracking_and_unicode_edge_cases() {
        assert_eq!(extract_literals("v1.2a"), vec!["v1", "2"]);
        assert_eq!(extract_literals("v1.2.3a"), vec!["v1.2", "3"]);
        assert_eq!(extract_literals("v1.2.3"), vec!["v1.2.3"]);
        assert_eq!(extract_literals("v1.2.3.4a"), vec!["v1.2.3", "4"]);
        assert_eq!(extract_literals("v12a"), vec!["12"]);
        assert_eq!(extract_literals("v1.2_3"), vec!["v1", "2", "3"]);
        assert_eq!(extract_literals("1.2."), vec!["1.2"]);
        assert_eq!(extract_literals("1e+a"), vec!["1"]);
        assert_eq!(extract_literals("/a:b."), vec!["/a:b"]);
        assert_eq!(extract_literals("steps 1-3"), vec!["1", "3"]);
        assert_eq!(extract_literals("x=-.5"), vec!["-.5"]);
        assert_eq!(extract_literals("+2.5E\u{2212}4"), vec!["+2.5E\u{2212}4"]);
        assert_eq!(extract_literals("/\u{0394}elta-2"), vec!["/\u{0394}elta-2"]);
        assert_eq!(extract_literals("10 m\u{00B2}"), vec!["10"]);
        assert_eq!(extract_literals("1.2\u{2212}3"), vec!["1.2", "3"]);
        assert_eq!(extract_literals("1.2-3"), vec!["1.2-3"]);
        assert_eq!(extract_literals("1.2e3.4"), vec!["1.2e3", "4"]);
    }
}
