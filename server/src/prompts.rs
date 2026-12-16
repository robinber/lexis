//! Model inputs and profile vocabularies shared by dictation and proofreading.

use std::{
    collections::{BTreeMap, HashSet},
    error::Error,
    fmt, io,
    path::{Path, PathBuf},
    str::FromStr,
};

use serde::{
    Deserialize, Deserializer,
    de::{self, MapAccess, SeqAccess, Visitor},
};

use crate::{
    input::read_regular,
    language::{LanguagePack, LanguagePackError},
    text::casefold,
};

pub use lexis_protocol::{
    MAX_DICTIONARY_TERMS, MAX_TERM_BYTES, TranscriptionMode, WritingProfile, is_valid_dictionary,
    is_valid_term,
};

/// Maximum UTF-8 byte length of a profile vocabulary JSON file (1 MiB).
pub const MAX_PROFILES_BYTES: usize = 1024 * 1024;

/// Error returned when a session dictionary and optional additions exceed the decoder budget.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextTooLong {
    message: String,
}

impl ContextTooLong {
    /// Construct a new budget overflow error with an explanatory message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for ContextTooLong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for ContextTooLong {}

/// Typed failures for profile loading, dictionary validation, and prompt construction.
#[derive(Debug)]
#[non_exhaustive]
pub enum PromptError {
    /// Reading a profile JSON file failed.
    Io {
        /// Path that failed to read.
        path: PathBuf,
        /// Underlying I/O error.
        source: io::Error,
    },
    /// Parsing a profile JSON payload failed.
    Json {
        /// Optional path when reading from disk.
        path: Option<PathBuf>,
        /// Underlying JSON parser error.
        source: serde_json::Error,
    },
    /// Embedded linguistic resources could not be parsed.
    InvalidResources(String),
    /// Top-level profile JSON is not a mapping of known writing profiles.
    InvalidProfiles,
    /// A profile's term list is too long or holds an invalid term.
    InvalidProfileVocabulary,
    /// A session dictionary contains an empty or whitespace-only entry.
    InvalidSessionVocabulary,
    /// A context dictionary contains an empty or whitespace-only written form.
    EmptyTerm,
    /// Writing context exceeds available decoder positions.
    ContextTooLong(ContextTooLong),
}

impl fmt::Display for PromptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, .. } => write!(f, "failed to read profiles file {}", path.display()),
            Self::Json {
                path: Some(path), ..
            } => write!(f, "failed to parse profiles file {}", path.display()),
            Self::Json { path: None, .. } => f.write_str("failed to parse profiles JSON"),
            Self::InvalidResources(detail) => {
                write!(f, "invalid language resources: {detail}")
            }
            Self::InvalidProfiles => f.write_str("invalid vocabulary profiles"),
            Self::InvalidProfileVocabulary => f.write_str("invalid profile vocabulary"),
            Self::InvalidSessionVocabulary => f.write_str("invalid session vocabulary"),
            Self::EmptyTerm => f.write_str("expected a sequence of nonempty written forms"),
            Self::ContextTooLong(err) => write!(f, "{err}"),
        }
    }
}

impl Error for PromptError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Json { source, .. } => Some(source),
            Self::ContextTooLong(err) => err.source(),
            Self::InvalidResources(_)
            | Self::InvalidProfiles
            | Self::InvalidProfileVocabulary
            | Self::InvalidSessionVocabulary
            | Self::EmptyTerm => None,
        }
    }
}

impl From<LanguagePackError> for PromptError {
    fn from(value: LanguagePackError) -> Self {
        Self::InvalidResources(value.to_string())
    }
}

impl From<ContextTooLong> for PromptError {
    fn from(value: ContextTooLong) -> Self {
        Self::ContextTooLong(value)
    }
}

struct ProfileTerms(Vec<String>);

impl<'de> Deserialize<'de> for ProfileTerms {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TermsVisitor;

        impl<'de> Visitor<'de> for TermsVisitor {
            type Value = ProfileTerms;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON array of profile terms")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut terms =
                    Vec::with_capacity(seq.size_hint().unwrap_or(0).min(MAX_DICTIONARY_TERMS));
                while let Some(term) = seq.next_element::<String>()? {
                    if terms.len() == MAX_DICTIONARY_TERMS || !is_valid_term(&term) {
                        return Err(de::Error::custom("invalid profile vocabulary"));
                    }
                    terms.push(term);
                }
                Ok(ProfileTerms(terms))
            }
        }

        deserializer.deserialize_seq(TermsVisitor)
    }
}

fn deserialize_profiles(
    json_text: &str,
    path: Option<&Path>,
) -> Result<BTreeMap<WritingProfile, Vec<String>>, PromptError> {
    struct ProfilesVisitor<'a>(&'a mut bool);

    impl<'de> Visitor<'de> for ProfilesVisitor<'_> {
        type Value = BTreeMap<WritingProfile, Vec<String>>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a JSON object mapping writing profiles to term arrays")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
            let mut profiles = BTreeMap::new();
            while let Some(key) = map.next_key::<String>()? {
                let profile = WritingProfile::from_str(&key).map_err(de::Error::custom)?;
                if profiles.contains_key(&profile) {
                    return Err(de::Error::custom("duplicate writing profile"));
                }
                *self.0 = true;
                let ProfileTerms(terms) = map.next_value()?;
                *self.0 = false;
                profiles.insert(profile, terms);
            }
            Ok(profiles)
        }
    }

    let mut in_vocabulary = false;
    let mut deserializer = serde_json::Deserializer::from_str(json_text);
    Deserializer::deserialize_map(&mut deserializer, ProfilesVisitor(&mut in_vocabulary))
        .and_then(|profiles| deserializer.end().map(|()| profiles))
        .map_err(|source| {
            if !source.is_data() {
                PromptError::Json {
                    path: path.map(Path::to_path_buf),
                    source,
                }
            } else if in_vocabulary {
                PromptError::InvalidProfileVocabulary
            } else {
                PromptError::InvalidProfiles
            }
        })
}

/// Parse and validate profile vocabularies from a JSON string.
///
/// Profile validation rules:
/// - Top-level value must be a JSON object whose unique keys are a subset of
///   `{"conversation", "terminal", "codex"}`.
/// - Each value must be a JSON array of at most [`MAX_DICTIONARY_TERMS`]
///   strings accepted by [`is_valid_term`].
///
/// # Errors
///
/// Returns [`PromptError::Json`], [`PromptError::InvalidProfiles`], or
/// [`PromptError::InvalidProfileVocabulary`] on malformed input.
pub fn parse_profiles(
    json_text: &str,
) -> Result<BTreeMap<WritingProfile, Vec<String>>, PromptError> {
    deserialize_profiles(json_text, None)
}

/// Read, parse, and validate a profile vocabulary file of at most
/// [`MAX_PROFILES_BYTES`] bytes from disk.
///
/// # Errors
///
/// Returns [`PromptError::Io`] if the path is not a regular file, exceeds
/// [`MAX_PROFILES_BYTES`], is invalid UTF-8, or fails to read; otherwise
/// [`PromptError::Json`], [`PromptError::InvalidProfiles`], or
/// [`PromptError::InvalidProfileVocabulary`].
pub fn load_profiles(path: &Path) -> Result<BTreeMap<WritingProfile, Vec<String>>, PromptError> {
    let io_err = |source| PromptError::Io {
        path: path.to_path_buf(),
        source,
    };
    let bytes = read_regular(path, MAX_PROFILES_BYTES).map_err(&io_err)?;
    let content = String::from_utf8(bytes)
        .map_err(|err| io_err(io::Error::new(io::ErrorKind::InvalidData, err)))?;
    deserialize_profiles(&content, Some(path))
}

/// Append deduplicated profile `additions` to `terms` while preserving caller order.
///
/// Dictionary merge rules:
/// - Every entry in `terms` and `additions` must contain visible text.
/// - An empty `terms` slice always returns an empty vector.
/// - Existing `terms` entries are preserved verbatim (untrimmed); new entries
///   from `additions` are compared trimmed and case-folded, and appended trimmed.
/// - If the merged length exceeds [`MAX_DICTIONARY_TERMS`], returns `terms` unchanged.
///
/// # Errors
///
/// Returns [`PromptError::InvalidSessionVocabulary`] if any entry in `terms`
/// is empty or whitespace-only, or [`PromptError::InvalidProfileVocabulary`]
/// if any entry in `additions` is empty or whitespace-only.
pub fn with_profile(terms: &[String], additions: &[String]) -> Result<Vec<String>, PromptError> {
    if terms.iter().any(|t| t.trim().is_empty()) {
        return Err(PromptError::InvalidSessionVocabulary);
    }
    if additions.iter().any(|t| t.trim().is_empty()) {
        return Err(PromptError::InvalidProfileVocabulary);
    }
    if terms.is_empty() || additions.is_empty() {
        return Ok(terms.to_vec());
    }
    let mut seen: HashSet<String> = terms.iter().map(|term| casefold(term.trim())).collect();
    let mut result = terms.to_vec();
    for term in additions {
        let trimmed = term.trim();
        let key = casefold(trimmed);
        if seen.insert(key) {
            if result.len() >= MAX_DICTIONARY_TERMS {
                return Ok(terms.to_vec());
            }
            result.push(trimmed.to_owned());
        }
    }
    Ok(result)
}

/// Format the writing context given to the speech model.
///
/// With a pack, the dictionary follows the pack's profile prefix, which is the
/// exact format an adapter was trained on. Without one, the context is the
/// dictionary alone. The proofreading instructions never enter this context.
///
/// # Errors
///
/// Returns [`PromptError::EmptyTerm`] if any term is empty or whitespace-only.
pub fn context_text(
    pack: Option<&LanguagePack>,
    profile: WritingProfile,
    terms: &[String],
) -> Result<String, PromptError> {
    let glossary = glossary(terms)?;
    let Some(pack) = pack else {
        return Ok(glossary);
    };
    let prefix = pack.profile_prefix().replace("{profile}", profile.as_str());
    Ok(format!("{prefix}{glossary}"))
}

fn glossary(terms: &[String]) -> Result<String, PromptError> {
    if terms.iter().any(|t| t.trim().is_empty()) {
        return Err(PromptError::EmptyTerm);
    }
    let glossary = if terms.is_empty() {
        String::new()
    } else {
        let mut joined = String::new();
        for (idx, term) in terms.iter().enumerate() {
            if idx > 0 {
                joined.push_str(", ");
            }
            joined.push_str(term.trim());
        }
        joined.push('.');
        joined
    };
    Ok(glossary)
}

/// Serialize the user message of one proofreading request.
///
/// The message is a JSON object whose keys come from the pack, in the order
/// profile, dictionary, transcript, written with `": "` and `", "` separators
/// and without escaping non-ASCII text. This is the exact form the
/// proofreading prompt was validated with.
///
/// # Errors
///
/// Returns [`PromptError::Json`] if serialization fails.
pub fn correction_input(
    pack: &LanguagePack,
    profile: WritingProfile,
    terms: &[String],
    raw: &str,
) -> Result<String, PromptError> {
    let fields = pack.correction_fields();
    let write_str = |buf: &mut Vec<u8>, value: &str| -> Result<(), PromptError> {
        serde_json::to_writer(buf, value).map_err(|source| PromptError::Json { path: None, source })
    };
    let terms_cap = terms.iter().fold(0usize, |acc, term| {
        acc.saturating_add(term.len()).saturating_add(4)
    });
    let capacity = 32usize
        .saturating_add(fields.profile.len())
        .saturating_add(profile.as_str().len())
        .saturating_add(fields.dictionary.len())
        .saturating_add(terms_cap)
        .saturating_add(fields.transcript.len())
        .saturating_add(raw.len());

    let mut buf = Vec::with_capacity(capacity);
    buf.push(b'{');
    write_str(&mut buf, &fields.profile)?;
    buf.extend_from_slice(b": ");
    write_str(&mut buf, profile.as_str())?;
    buf.extend_from_slice(b", ");
    write_str(&mut buf, &fields.dictionary)?;
    buf.extend_from_slice(b": [");
    for (idx, term) in terms.iter().enumerate() {
        if idx > 0 {
            buf.extend_from_slice(b", ");
        }
        write_str(&mut buf, term)?;
    }
    buf.extend_from_slice(b"], ");
    write_str(&mut buf, &fields.transcript)?;
    buf.extend_from_slice(b": ");
    write_str(&mut buf, raw)?;
    buf.push(b'}');
    String::from_utf8(buf).map_err(|err| PromptError::Json {
        path: None,
        source: serde::ser::Error::custom(err),
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serde_json::Value;

    use super::*;

    fn pack(fields: Value) -> Result<LanguagePack, Box<dyn Error>> {
        let mut data = crate::language::test_pack();
        data["code"] = Value::from("xx");
        data["profile_prefix"] = Value::from("P={profile};\n");
        data["correction_fields"] = fields;
        Ok(LanguagePack::parse(&serde_json::to_vec(&data)?)?)
    }

    #[test]
    fn the_speech_context_is_the_pack_prefix_followed_by_the_dictionary()
    -> Result<(), Box<dyn Error>> {
        let pack = pack(serde_json::json!({"profile":"x","dictionary":"y","transcript":"z"}))?;
        let terms = vec!["  /doc  ".to_owned(), "b".to_owned()];
        let profile = WritingProfile::Terminal;
        assert_eq!(
            context_text(Some(&pack), profile, &terms)?,
            "P=terminal;\n/doc, b."
        );
        assert_eq!(context_text(Some(&pack), profile, &[])?, "P=terminal;\n");
        assert_eq!(context_text(None, profile, &terms)?, "/doc, b.");
        assert_eq!(context_text(None, profile, &[])?, "");
        assert!(matches!(
            context_text(None, profile, &["  ".to_owned()]),
            Err(PromptError::EmptyTerm)
        ));
        assert_eq!(
            correction_input(&pack, profile, &terms, "x")?,
            r#"{"x": "terminal", "y": ["  /doc  ", "b"], "z": "x"}"#
        );
        Ok(())
    }

    #[test]
    fn with_profile_deduplicates_preserves_order_and_respects_empty_and_cap()
    -> Result<(), PromptError> {
        let empty = with_profile(&[], &["Rust".to_owned()])?;
        assert!(empty.is_empty());

        let merged = with_profile(
            &["  git  ".to_owned()],
            &["Git".to_owned(), "  Rust  ".to_owned(), "/doc".to_owned()],
        )?;
        assert_eq!(merged, vec!["  git  ", "Rust", "/doc"]);

        let full: Vec<String> = (0..512).map(|i| format!("term{i}")).collect();
        let capped = with_profile(&full, &["extra".to_owned()])?;
        assert_eq!(capped, full);

        assert!(with_profile(&["   ".to_owned()], &[]).is_err());
        Ok(())
    }

    #[test]
    fn parse_profiles_validates_schema_and_limits() -> Result<(), PromptError> {
        for invalid in [
            r#"{"unknown":[]}"#,
            r#"{"codex":[""]}"#,
            r#"{"codex":["a\nb"]}"#,
            r#"["words"]"#,
            &format!(r#"{{"codex":["{}"]}}"#, "a".repeat(257)),
        ] {
            assert!(parse_profiles(invalid).is_err(), "{invalid}");
        }
        let parsed = parse_profiles(r#"{"terminal":["/doc"]}"#)?;
        assert_eq!(
            parsed.get(&WritingProfile::Terminal),
            Some(&vec!["/doc".to_owned()])
        );
        assert!(parse_profiles("{}")?.is_empty());
        assert_eq!(
            parse_profiles(r#"{"codex":[]}"#)?.get(&WritingProfile::Codex),
            Some(&Vec::new())
        );
        Ok(())
    }

    #[test]
    fn parse_profiles_rejects_duplicate_keys_non_objects_and_bad_values() {
        let too_many_terms = format!(
            r#"{{"codex":[{}]}}"#,
            vec![r#""a""#; MAX_DICTIONARY_TERMS + 1].join(",")
        );
        let deep_array_value = format!(r#"{{"codex":{}{}}}"#, "[".repeat(130), "]".repeat(130));
        let deep_object_value = format!(
            r#"{{"codex":{}{}}}"#,
            r#"{"a":"#.repeat(130),
            "}".repeat(130)
        );
        let deep_nested_element =
            format!(r#"{{"codex":[{}{}]}}"#, "[".repeat(130), "]".repeat(130));
        for invalid_profiles in [
            r#"{"codex":["ok"],"codex":["ok2"]}"#,
            r#"{"codex":["ok"],"cod\u0065x":["ok2"]}"#,
            r#"["words"]"#,
            r#"[["a"],["b"],["c"]]"#,
            r#"123"#,
            r#"true"#,
            r#"null"#,
            r#""codex""#,
            r#"{"unknown":[]}"#,
            r#"{"invalid profile vocabulary":[]}"#,
        ] {
            assert!(
                matches!(
                    parse_profiles(invalid_profiles),
                    Err(PromptError::InvalidProfiles)
                ),
                "{invalid_profiles}"
            );
        }
        for invalid_vocab in [
            r#"{"codex":["bad\n"],"codex":["ok"]}"#,
            r#"{"codex":"not-array"}"#,
            r#"{"codex":{}}"#,
            r#"{"codex":null}"#,
            r#"{"codex":[123]}"#,
            r#"{"codex":[null]}"#,
            r#"{"codex":[true]}"#,
            r#"{"codex":[[]]}"#,
            r#"{"codex":[{}]}"#,
            &too_many_terms,
            &deep_array_value,
            &deep_object_value,
            &deep_nested_element,
        ] {
            assert!(
                matches!(
                    parse_profiles(invalid_vocab),
                    Err(PromptError::InvalidProfileVocabulary)
                ),
                "{invalid_vocab}"
            );
        }
        for syntax_error in [
            "",
            "{",
            r#"{"codex":["a",]}"#,
            r#"{"codex":}"#,
            r#"{}{}"#,
            r#"{"codex":[]} trailing"#,
        ] {
            assert!(
                matches!(
                    parse_profiles(syntax_error),
                    Err(PromptError::Json { path: None, .. })
                ),
                "{syntax_error}"
            );
        }
    }

    #[test]
    fn load_profiles_enforces_regular_file_and_byte_limit() -> Result<(), Box<dyn Error>> {
        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let dir = TempDir(std::env::temp_dir().join(format!(
            "lexis-profiles-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        )));
        fs::create_dir_all(&dir.0)?;

        // Directories must be rejected as non-regular files.
        assert!(matches!(load_profiles(&dir.0), Err(PromptError::Io { .. })));

        // Exactly MAX_PROFILES_BYTES succeeds.
        let exact_path = dir.0.join("exact.json");
        let mut exact = br#"{"codex":["Rust"]}"#.to_vec();
        exact.resize(MAX_PROFILES_BYTES, b' ');
        fs::write(&exact_path, &exact)?;
        let loaded = load_profiles(&exact_path)?;
        assert_eq!(
            loaded.get(&WritingProfile::Codex),
            Some(&vec!["Rust".to_owned()])
        );

        // MAX_PROFILES_BYTES + 1 is rejected even when multi-byte UTF-8 straddles the cap.
        let over_path = dir.0.join("over.json");
        let mut over = br#"{"codex":["Rust"]}"#.to_vec();
        over.resize(MAX_PROFILES_BYTES - 1, b' ');
        over.extend_from_slice("é".as_bytes());
        assert_eq!(over.len(), MAX_PROFILES_BYTES + 1);
        fs::write(&over_path, &over)?;
        let err = load_profiles(&over_path).expect_err("oversized profiles file must fail");
        assert!(matches!(
            err,
            PromptError::Io { ref source, .. } if source.to_string().contains("exceeds")
        ));
        Ok(())
    }

    #[test]
    fn with_profile_rejects_blank_additions_and_bails_at_cap() -> Result<(), PromptError> {
        for blank in ["", "   ", "\u{2003}"] {
            assert!(matches!(
                with_profile(&["git".to_owned()], &[blank.to_owned()]),
                Err(PromptError::InvalidProfileVocabulary)
            ));
            assert!(matches!(
                with_profile(&[], &[blank.to_owned()]),
                Err(PromptError::InvalidProfileVocabulary)
            ));
        }

        let almost_full: Vec<String> = (0..MAX_DICTIONARY_TERMS - 1)
            .map(|i| format!("term{i}"))
            .collect();
        let exact = with_profile(&almost_full, &["last".to_owned()])?;
        assert_eq!(exact.len(), MAX_DICTIONARY_TERMS);
        let overflow = with_profile(
            &almost_full,
            &["last".to_owned(), "extra".to_owned(), "later".to_owned()],
        )?;
        assert_eq!(overflow, almost_full);
        Ok(())
    }

    #[test]
    fn prompt_error_context_too_long_reports_cause_once() {
        let err = PromptError::from(ContextTooLong::new("budget exceeded"));
        assert!(err.source().is_none());
        let rendered = format!("{:#}", anyhow::Error::from(err));
        assert_eq!(rendered, "budget exceeded");
    }

    #[test]
    fn correction_input_escapes_special_and_keeps_non_ascii_text() -> Result<(), Box<dyn Error>> {
        let pack =
            pack(serde_json::json!({"profile":"profil","dictionary":"mots","transcript":"texte"}))?;

        let empty = correction_input(&pack, WritingProfile::Conversation, &[], "bonjour")?;
        assert_eq!(
            empty,
            r#"{"profil": "conversation", "mots": [], "texte": "bonjour"}"#
        );

        let terms = vec!["a\"b\\c".to_owned(), "café".to_owned()];
        let raw = "ligne 1\nligne 2\t\"é—日本\"";
        let rendered = correction_input(&pack, WritingProfile::Codex, &terms, raw)?;
        assert_eq!(
            rendered,
            r#"{"profil": "codex", "mots": ["a\"b\\c", "café"], "texte": "ligne 1\nligne 2\t\"é—日本\""}"#
        );
        Ok(())
    }
}
