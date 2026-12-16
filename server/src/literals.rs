//! Ordered literal values that proofreading must leave unchanged.
//!
//! Implements protected-value checks in safe Rust with
//! Python-compatible Unicode character classification (`Nd` decimal digits,
//! `L*` alphabetic characters, `\w`, whitespace, printability, and full Unicode
//! casefolding).
//!
//! # Dependency justification
//!
//! Unicode general categories, `Lowercase`, and full case folding are backed by
//! `icu_properties = "2.4.0"` and `icu_casemap = "2.4.0"` (**23 total production
//! packages** added to `Cargo.lock`: 2 direct crates plus 21 transitive
//! packages; `Unicode-3.0`, `Apache-2.0`, and `MIT` licenses verified by
//! `cargo deny check`). Unit tests additionally use test-only
//! `[dev-dependencies]` `sha2 = "0.10"` (resolving to `0.10.9` in `Cargo.lock`,
//! +1 lockfile package, `MIT OR Apache-2.0`, excluded from production binaries,
//! containing SIMD assembly `unsafe`). While `lexis-server` itself enforces
//! `#![forbid(unsafe_code)]`, the 23 added production packages break down as:
//! - Runtime crates with `unsafe` blocks or `unsafe` traits/impls (13 crates):
//!   `icu_casemap` (including `src/provider/exceptions.rs:141`),
//!   `icu_collections`, `icu_locale_core`, `icu_provider`, `potential_utf`,
//!   `stable_deref_trait`, `tinystr`, `utf8_iter`, `utf_types`, `writeable`,
//!   `yoke`, `zerotrie`, and `zerovec`.
//! - Macro-related crates quoting `unsafe` tokens during expansion (3 crates):
//!   helper library `synstructure` plus proc-macro crates `yoke-derive` and
//!   `zerovec-derive`.
//! - Generated baked-data macro crates containing `unsafe` in `.rs.data` files
//!   (2 crates): `icu_casemap_data` (e.g. `data/case_map_v1.rs.data:25`) and
//!   `icu_properties_data` (e.g. `data/property_binary_lowercase_v1.rs.data:26`).
//! - Crates without explicit `unsafe` tokens (5 crates): `displaydoc`,
//!   `icu_properties`, `litemap`, `zerofrom`, and `zerofrom-derive`.
//!
//! Compiled zero-copy ICU4X tries replace ~580 lines of hand-maintained lookup
//! tables while fixing unassigned-codepoint drift and Cherokee casefolding
//! parity.
//!
//! # Unicode parity scope
//!
//! [`is_py_decimal`], [`is_py_alpha`], [`is_py_alnum`], [`is_py_word`],
//! [`is_py_lower`], [`is_py_whitespace`], [`is_py_printable`], and
//! [`py_casefold`] match Python's `str.isdecimal()`, `str.isalpha()`,
//! `str.isalnum()`, `re.UNICODE` `\w`, `str.islower()`, `str.isspace()`,
//! `str.isprintable()`, and `str.casefold()` code-point-by-code-point across
//! all Unicode scalar values assigned (`GeneralCategory != Unassigned` /
//! `unicodedata.category(ch) != "Cn"`) in both ICU4X 2.4.0 (Unicode 18.0) and
//! the host Python runtime's Unicode database, with one Unicode-standard
//! reclassification note: `U+0295` (`LATIN LETTER PHARYNGEAL VOICED FRICATIVE`)
//! was reclassified in Unicode 17.0 (UAX #44 Revision 36) from `Ll`
//! (`islower() == True` in Python 3.12 / Unicode 15.0) to `Lo`
//! (`islower() == False` in Python 3.15 / Unicode 17.0 and ICU4X 2.4.0 /
//! Unicode 18.0). Other divergences against older Python Unicode databases
//! (such as `U+0558`, `Cn` in Unicode 17.0 and assigned as a Letter in Unicode
//! 18.0) occur solely on scalar values that are `Cn` (`Unassigned`) in one of
//! those databases. Unassigned `Cn` scalar values in ICU4X 2.4.0
//! ([`GeneralCategory::Unassigned`], e.g. `U+0378`) return `false` in both
//! [`is_py_printable`] and [`is_py_word`].

use std::borrow::Cow;

use icu_casemap::CaseMapper;
use icu_properties::{
    CodePointMapData, CodePointSetData,
    props::{GeneralCategory, GeneralCategoryGroup, LineBreak, Lowercase},
};

/// Extract all protected literals from `text` in left-to-right non-overlapping
/// order.
///
/// Recognized categories, in exact alternation priority order:
/// 1. Slash commands and chained command paths
/// 2. Pre-release or build-tagged versions
/// 3. Versions prefixed with `v` or `V`
/// 4. Signed, decimal, or scientific numbers, including Arabic separators
#[must_use]
pub fn extract_literals(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut results = Vec::new();
    let mut index = 0;

    while index < chars.len() {
        let prev_is_word = index
            .checked_sub(1)
            .and_then(|prev| chars.get(prev))
            .is_some_and(|&(_, ch)| is_literal_neighbor(ch));

        let matched_end = match_command_chain(&chars, index, prev_is_word)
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

/// Compare numbers, versions, and slash commands in their original spelling and order.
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
        && is_py_alpha(ch)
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
    is_py_word(ch) && !compact_letter(ch)
}

fn follows_compact_text(chars: &[(usize, char)], start: usize) -> bool {
    start
        .checked_sub(1)
        .and_then(|i| char_at(chars, i))
        .is_some_and(compact_letter)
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
                    && char_at(chars, cursor + 1).is_some_and(is_py_decimal)
                {
                    // The prose introduces another protected value.
                    return suffix;
                } else {
                    suffix = None;
                }
            } else if !GeneralCategoryGroup::Mark.contains(category(ch)) {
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
    is_py_word(ch) || ch == '-'
}

#[inline]
fn is_semver_tail_char(ch: char) -> bool {
    is_py_word(ch) || ch == '+' || ch == '-'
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
                Some(ch)
                    if is_command_char(ch) || GeneralCategoryGroup::Mark.contains(category(ch)) =>
                {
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
    while char_at(chars, cursor).is_some_and(is_py_decimal) {
        cursor += 1;
    }
    if cursor == first_digits_start {
        return None;
    }
    let mut dot_groups = 0usize;
    while char_at(chars, cursor) == Some('.') {
        if !char_at(chars, cursor + 1).is_some_and(is_py_decimal) {
            break;
        }
        cursor += 1;
        while char_at(chars, cursor).is_some_and(is_py_decimal) {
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
    while char_at(chars, cursor).is_some_and(is_py_decimal) {
        cursor += 1;
    }
    if cursor == digits_start {
        return None;
    }
    // Backtracking inside a `\d+` group would leave a digit (`\w`) immediately
    // after the end, failing `(?!\w)`. Only full group endpoints can succeed.
    let mut best = (!char_at(chars, cursor).is_some_and(is_literal_neighbor)).then_some(cursor);
    while char_at(chars, cursor) == Some('.') {
        if !char_at(chars, cursor + 1).is_some_and(is_py_decimal) {
            break;
        }
        cursor += 1;
        while char_at(chars, cursor).is_some_and(is_py_decimal) {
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
                || char_at(chars, start + 1)
                    .is_some_and(|ch| !ch.is_ascii() && is_py_decimal(ch)))
                && start
                    .checked_sub(1)
                    .and_then(|i| char_at(chars, i))
                    .is_some_and(is_py_alpha));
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
        while char_at(chars, exp_cursor).is_some_and(is_py_decimal) {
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
    if is_py_decimal(ch) {
        let mut cursor = start + 1;
        while char_at(chars, cursor).is_some_and(is_py_decimal) {
            cursor += 1;
        }
        // U+066B separates the fraction and U+066C groups digits.
        while matches!(
            char_at(chars, cursor),
            Some('.' | ',' | '\u{066b}' | '\u{066c}')
        ) {
            if !char_at(chars, cursor + 1).is_some_and(is_py_decimal) {
                break;
            }
            cursor += 1;
            while char_at(chars, cursor).is_some_and(is_py_decimal) {
                cursor += 1;
            }
        }
        return Some(cursor);
    }
    if !prev_is_word
        && matches!(ch, '.' | ',' | '\u{066b}')
        && char_at(chars, start + 1).is_some_and(is_py_decimal)
    {
        let mut cursor = start + 2;
        while char_at(chars, cursor).is_some_and(is_py_decimal) {
            cursor += 1;
        }
        return Some(cursor);
    }
    None
}

// ---------------------------------------------------------------------------
// Python-compatible Unicode classification and case folding backed by ICU4X.
// ---------------------------------------------------------------------------

#[inline]
fn category(ch: char) -> GeneralCategory {
    CodePointMapData::<GeneralCategory>::new().get(ch)
}

/// Return `true` if `ch` is assigned in ICU4X 2.4.0 (`GeneralCategory != Unassigned`).
#[inline]
#[must_use]
pub fn is_unicode_assigned(ch: char) -> bool {
    category(ch) != GeneralCategory::Unassigned
}

/// Match Python's `str.isdecimal()` / `re` `\d` (Unicode General Category `Nd`).
#[inline]
#[must_use]
pub fn is_py_decimal(ch: char) -> bool {
    category(ch) == GeneralCategory::DecimalNumber
}

/// Return the numeric value (`0..=9`) of a Unicode `Nd` decimal digit, or `None`.
///
/// Every Unicode `Nd` script occupies a contiguous 10-code-point `0..=9` block,
/// so counting consecutive preceding `Nd` scalar values modulo 10 recovers the
/// exact decimal digit without maintaining a separate table.
#[inline]
pub(crate) fn py_decimal_value(ch: char) -> Option<u32> {
    if ch.is_ascii() {
        return ch.to_digit(10);
    }
    if !is_py_decimal(ch) {
        return None;
    }
    let mut offset = 0u32;
    let mut cursor = u32::from(ch);
    while let Some(prev_code) = cursor.checked_sub(1) {
        let Some(prev_ch) = char::from_u32(prev_code) else {
            break;
        };
        if !is_py_decimal(prev_ch) {
            break;
        }
        offset += 1;
        cursor = prev_code;
    }
    Some(offset % 10)
}

/// Match Python's `str.islower()` for a single code point (Unicode `Lowercase`).
#[inline]
#[must_use]
pub fn is_py_lower(ch: char) -> bool {
    CodePointSetData::new::<Lowercase>().contains(ch)
}

/// Match Python's `str.isalpha()` (Unicode General Categories `L*`).
#[inline]
#[must_use]
pub fn is_py_alpha(ch: char) -> bool {
    GeneralCategoryGroup::Letter.contains(category(ch))
}

/// Match Python's `str.isalnum()` (Unicode General Categories `L* | N*`).
#[inline]
#[must_use]
pub fn is_py_alnum(ch: char) -> bool {
    let kind = category(ch);
    GeneralCategoryGroup::Letter.contains(kind) || GeneralCategoryGroup::Number.contains(kind)
}

/// Match Python 3 `re.UNICODE` `\w` (`L* | N* | '_'`).
///
/// Unassigned (`Cn`) code points return `false`.
#[inline]
#[must_use]
pub fn is_py_word(ch: char) -> bool {
    ch == '_' || is_py_alnum(ch)
}

/// Match Python's `str.isspace()` / `re` `\s`.
#[inline]
#[must_use]
pub fn is_py_whitespace(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, '\x1c'..='\x1f')
}

/// Match Python's `str.strip()`.
#[inline]
pub(crate) fn py_strip(text: &str) -> &str {
    text.trim_matches(is_py_whitespace)
}

/// Split `text` on runs of Python whitespace, matching `str.split()`.
#[inline]
pub(crate) fn py_split_whitespace(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_py_whitespace).filter(|part| !part.is_empty())
}

/// Match Python's `str.isprintable()`.
///
/// Only ASCII space (`U+0020`) is printable among separator (`Z*`) categories;
/// all `C*` (`Cc`, `Cf`, `Cs`, `Co`, `Cn`) and other `Z*` code points return `false`.
#[inline]
#[must_use]
pub fn is_py_printable(ch: char) -> bool {
    let kind = category(ch);
    ch == ' '
        || !(GeneralCategoryGroup::Other.contains(kind)
            || GeneralCategoryGroup::Separator.contains(kind))
}

/// Return `true` when every character in `text` satisfies [`is_py_printable`].
#[inline]
pub(crate) fn is_py_printable_str(text: &str) -> bool {
    text.chars().all(is_py_printable)
}

/// Borrowed-or-owned full Unicode case folding matching Python 3's `str.casefold()`.
#[inline]
#[must_use]
pub(crate) fn py_casefold_cow(text: &str) -> Cow<'_, str> {
    CaseMapper::new().fold_string(text)
}

/// Full Unicode case folding matching Python 3's `str.casefold()`.
#[inline]
#[must_use]
pub fn py_casefold(text: &str) -> String {
    py_casefold_cow(text).into_owned()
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

    #[test]
    fn unicode_helpers_match_python_semantics() {
        assert!(is_py_decimal('0'));
        assert!(is_py_decimal('\u{0660}'));
        assert!(!is_py_decimal('\u{00B2}'));
        assert!(!is_py_decimal('\u{00BD}'));
        assert!(is_py_word('\u{00B2}'));
        assert!(!is_py_alpha('\u{0345}'));
        assert!(!is_py_alpha('\u{0363}'));
        assert!(!is_py_alpha('\u{2160}'));
        assert!(is_py_word('\u{2160}'));
        assert!(is_py_whitespace('\x1c'));
        assert!(is_py_printable(' '));
        assert!(!is_py_printable('\u{00A0}'));
        assert!(!is_py_printable('\u{202F}'));
        assert!(!is_py_printable('\n'));
        assert_eq!(py_casefold("Stra\u{00DF}e"), "strasse");
        assert_eq!(py_casefold("GRO\u{1E9E}"), "gross");
        assert_eq!(py_casefold("\u{03C2}"), "\u{03C3}");
        assert_eq!(py_casefold("\u{0130}"), "i\u{0307}");
        assert!(matches!(
            py_casefold_cow("bonjour"),
            Cow::Borrowed("bonjour")
        ));
        assert!(matches!(py_casefold_cow("etc"), Cow::Borrowed("etc")));
        assert!(matches!(
            py_casefold_cow("Stra\u{00DF}e"),
            Cow::Owned(ref s) if s == "strasse"
        ));
        assert!(matches!(
            py_casefold_cow("ETC"),
            Cow::Owned(ref s) if s == "etc"
        ));
    }
}
