//! Unicode character classes and case folding shared by the text rules.

use std::borrow::Cow;

use icu_casemap::CaseMapper;
use icu_properties::{
    CodePointMapData, CodePointSetData,
    props::{GeneralCategory, GeneralCategoryGroup, Lowercase},
};

fn category(ch: char) -> GeneralCategory {
    CodePointMapData::<GeneralCategory>::new().get(ch)
}

/// A decimal digit in any script (general category `Nd`).
#[must_use]
pub fn is_decimal(ch: char) -> bool {
    category(ch) == GeneralCategory::DecimalNumber
}

/// A letter in any script (general categories `L*`).
#[must_use]
pub fn is_letter(ch: char) -> bool {
    GeneralCategoryGroup::Letter.contains(category(ch))
}

/// A letter, a number of any kind or an underscore.
#[must_use]
pub fn is_word(ch: char) -> bool {
    let kind = category(ch);
    ch == '_'
        || GeneralCategoryGroup::Letter.contains(kind)
        || GeneralCategoryGroup::Number.contains(kind)
}

/// A combining mark (general categories `M*`).
#[must_use]
pub fn is_mark(ch: char) -> bool {
    GeneralCategoryGroup::Mark.contains(category(ch))
}

/// A character with the Unicode `Lowercase` property.
#[must_use]
pub fn is_lowercase(ch: char) -> bool {
    CodePointSetData::new::<Lowercase>().contains(ch)
}

/// Full Unicode case folding, borrowing text that is already folded.
#[must_use]
pub fn casefold_cow(text: &str) -> Cow<'_, str> {
    CaseMapper::new().fold_string(text)
}

/// Full Unicode case folding for caseless comparison.
#[must_use]
pub fn casefold(text: &str) -> String {
    casefold_cow(text).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_follow_unicode_general_categories() {
        assert!(is_decimal('0'));
        assert!(is_decimal('\u{0660}'));
        assert!(!is_decimal('\u{00B2}'));
        assert!(!is_decimal('\u{00BD}'));
        assert!(is_word('\u{00B2}'));
        assert!(is_word('\u{2160}'));
        assert!(is_word('_'));
        assert!(!is_letter('\u{2160}'));
        assert!(!is_letter('\u{0345}'));
        assert!(is_mark('\u{0345}'));
        assert!(!is_word('\u{0378}'));
        assert!(is_lowercase('a'));
        assert!(!is_lowercase('A'));
    }

    #[test]
    fn case_folding_is_full_and_borrows_folded_text() {
        assert_eq!(casefold("Stra\u{00DF}e"), "strasse");
        assert_eq!(casefold("GRO\u{1E9E}"), "gross");
        assert_eq!(casefold("\u{03C2}"), "\u{03C3}");
        assert_eq!(casefold("\u{0130}"), "i\u{0307}");
        assert_eq!(casefold("\u{13a0}"), casefold("\u{ab70}"));
        assert!(matches!(casefold_cow("bonjour"), Cow::Borrowed("bonjour")));
        assert!(matches!(casefold_cow("ETC"), Cow::Owned(ref s) if s == "etc"));
    }
}
