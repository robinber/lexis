//! Validated language resources for transcription context and proofreading.

pub mod segment;

use std::{collections::HashSet, error::Error, fmt, path::Path, sync::Arc};

use serde::Deserialize;

use crate::{
    input::{object, read_regular},
    text::{casefold, is_letter},
};

/// Packs compiled into the server, by language code.
const BUILTIN: &[(&str, &[u8])] = &[("fr", include_bytes!("../../resources/languages/fr.json"))];
pub(crate) const PACK_VERSION: u8 = 1;
const MAX_PACK_BYTES: usize = 64 * 1024;
const MAX_PROMPT_BYTES: usize = 8192;
const MAX_WARMUP_BYTES: usize = 512;
const MAX_PREFIX_BYTES: usize = 256;
const MAX_FIELD_BYTES: usize = 64;
const MAX_ABBREVIATIONS: usize = 256;
const MAX_ABBREVIATION_BYTES: usize = 64;

/// How to assemble consecutive nonempty transcript segments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinPolicy {
    /// Insert one ASCII space.
    Space,
    /// Concatenate segments directly.
    Compact,
}

impl JoinPolicy {
    /// Separator shared by source reconstruction and corrected output.
    #[must_use]
    pub const fn separator(self) -> &'static str {
        match self {
            Self::Space => " ",
            Self::Compact => "",
        }
    }
}

/// Distinct JSON keys in the proofreading model's user message.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CorrectionFields {
    /// Writing profile identifier.
    pub profile: String,
    /// List of possible spellings for this session.
    pub dictionary: String,
    /// Text awaiting correction.
    pub transcript: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PackFile {
    version: u8,
    code: String,
    profile_prefix: String,
    warmup: String,
    correction_prompt: String,
    #[serde(deserialize_with = "object")]
    correction_fields: CorrectionFields,
    abbreviations: Vec<String>,
    join: String,
    progressive: bool,
}

/// Validation and parsing errors for [`LanguagePack`] resources.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum LanguagePackError {
    /// Serialized language pack exceeded the 64 KiB byte limit.
    TooLarge,
    /// Input was not a single valid UTF-8 JSON object with expected fields.
    ///
    /// Only the 1-based line and column are retained so untrusted JSON content
    /// is never echoed into diagnostics.
    InvalidJson {
        /// 1-based line number reported by the JSON parser.
        line: usize,
        /// 1-based column number reported by the JSON parser.
        column: usize,
    },
    /// Pack schema `version` is not supported.
    UnsupportedVersion,
    /// Language `code` is not 2 or 3 lowercase ASCII letters.
    InvalidCode,
    /// `profile_prefix` is malformed, oversized, or missing a single `{profile}` placeholder.
    InvalidProfilePrefix,
    /// `warmup` text is empty, oversized, or contains control characters.
    InvalidWarmup,
    /// `correction_prompt` is empty, oversized, or contains control characters.
    InvalidCorrectionPrompt,
    /// `correction_fields` keys are empty, padded, oversized, duplicated, or contain control characters.
    InvalidCorrectionFields,
    /// `join` policy is neither `"space"` nor `"compact"`.
    InvalidJoinPolicy,
    /// `abbreviations` list exceeds the 256-entry limit.
    TooManyAbbreviations,
    /// An abbreviation entry is empty, oversized, non-alphabetic, or duplicated after case-folding.
    InvalidAbbreviation,
}

impl fmt::Display for LanguagePackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge => f.write_str("language pack exceeds 64 KiB"),
            Self::InvalidJson { line, column } => {
                write!(
                    f,
                    "invalid language pack JSON at line {line}, column {column}"
                )
            }
            Self::UnsupportedVersion => f.write_str("unsupported language pack version"),
            Self::InvalidCode => f.write_str("invalid language pack code"),
            Self::InvalidProfilePrefix => f.write_str("invalid transcription profile prefix"),
            Self::InvalidWarmup => f.write_str("invalid proofreading warmup"),
            Self::InvalidCorrectionPrompt => f.write_str("invalid proofreading prompt"),
            Self::InvalidCorrectionFields => f.write_str("invalid proofreading field names"),
            Self::InvalidJoinPolicy => f.write_str("invalid language pack join policy"),
            Self::TooManyAbbreviations => f.write_str("too many abbreviations"),
            Self::InvalidAbbreviation => f.write_str("invalid or duplicate abbreviation"),
        }
    }
}

impl Error for LanguagePackError {}

/// Whether `code` can identify a language pack: 2 or 3 lowercase ASCII letters.
#[must_use]
pub fn is_valid_code(code: &str) -> bool {
    (2..=3).contains(&code.len()) && code.bytes().all(|b| b.is_ascii_lowercase())
}

/// Whether `language` has the shape of a speech model language identifier.
///
/// The loaded model decides which identifiers it supports.
#[must_use]
pub fn is_valid_speech_language(language: &str) -> bool {
    lexis_engine::is_language_identifier(language)
}

fn invalid_json(error: serde_json::Error) -> LanguagePackError {
    // Invalid keys or values can contain arbitrary input. Report only the location.
    LanguagePackError::InvalidJson {
        line: error.line(),
        column: error.column(),
    }
}

fn valid_text(text: &str, max_bytes: usize) -> bool {
    text.len() <= max_bytes && !text.trim().is_empty() && !text.chars().any(char::is_control)
}

fn valid_prefix(prefix: &str) -> bool {
    let Some((before, after)) = prefix.split_once("{profile}") else {
        return false;
    };
    prefix.len() <= MAX_PREFIX_BYTES
        && !before.contains(['{', '}'])
        && !after.contains(['{', '}'])
        && !prefix
            .strip_suffix('\n')
            .unwrap_or(prefix)
            .chars()
            .any(char::is_control)
}

fn valid_fields(fields: &CorrectionFields) -> bool {
    let keys = [&fields.profile, &fields.dictionary, &fields.transcript];
    keys.iter()
        .all(|key| valid_text(key, MAX_FIELD_BYTES) && key.trim() == key.as_str())
        && fields.profile != fields.dictionary
        && fields.profile != fields.transcript
        && fields.dictionary != fields.transcript
}

/// Immutable model inputs and text policies validated together for one language.
#[derive(Debug)]
pub struct LanguagePack {
    code: String,
    profile_prefix: String,
    warmup: String,
    correction_prompt: String,
    correction_fields: CorrectionFields,
    abbreviations: HashSet<String>,
    join: JoinPolicy,
    progressive: bool,
}

impl LanguagePack {
    /// Parse a version 1 JSON object of at most 64 KiB from UTF-8 bytes.
    ///
    /// # Errors
    ///
    /// Returns [`LanguagePackError`] on invalid JSON, unknown or repeated
    /// fields, unsupported versions, malformed model inputs, or oversized
    /// resources.
    pub fn parse(bytes: &[u8]) -> Result<Self, LanguagePackError> {
        if bytes.len() > MAX_PACK_BYTES {
            return Err(LanguagePackError::TooLarge);
        }
        let mut deserializer = serde_json::Deserializer::from_slice(bytes);
        let file: PackFile = object(&mut deserializer).map_err(invalid_json)?;
        deserializer.end().map_err(invalid_json)?;
        if file.version != PACK_VERSION {
            return Err(LanguagePackError::UnsupportedVersion);
        }
        if !is_valid_code(&file.code) {
            return Err(LanguagePackError::InvalidCode);
        }
        if !valid_prefix(&file.profile_prefix) {
            return Err(LanguagePackError::InvalidProfilePrefix);
        }
        if !valid_text(&file.warmup, MAX_WARMUP_BYTES) {
            return Err(LanguagePackError::InvalidWarmup);
        }
        if !valid_text(&file.correction_prompt, MAX_PROMPT_BYTES) {
            return Err(LanguagePackError::InvalidCorrectionPrompt);
        }
        if !valid_fields(&file.correction_fields) {
            return Err(LanguagePackError::InvalidCorrectionFields);
        }
        let join = match file.join.as_str() {
            "space" => JoinPolicy::Space,
            "compact" => JoinPolicy::Compact,
            _ => return Err(LanguagePackError::InvalidJoinPolicy),
        };
        if file.abbreviations.len() > MAX_ABBREVIATIONS {
            return Err(LanguagePackError::TooManyAbbreviations);
        }
        let mut abbreviations = HashSet::with_capacity(file.abbreviations.len());
        for word in file.abbreviations {
            if word.is_empty()
                || word.len() > MAX_ABBREVIATION_BYTES
                || !word.chars().all(is_letter)
                || !abbreviations.insert(casefold(&word))
            {
                return Err(LanguagePackError::InvalidAbbreviation);
            }
        }
        Ok(Self {
            code: file.code,
            profile_prefix: file.profile_prefix,
            warmup: file.warmup,
            correction_prompt: file.correction_prompt,
            correction_fields: file.correction_fields,
            abbreviations,
            join,
            progressive: file.progressive,
        })
    }

    /// Two or three lowercase ASCII letters identifying a specific language.
    #[must_use]
    pub fn code(&self) -> &str {
        &self.code
    }

    /// Context template of the speech model, with exactly one `{profile}` placeholder.
    #[must_use]
    pub fn profile_prefix(&self) -> &str {
        &self.profile_prefix
    }

    /// Short input used to prime the proofreader.
    #[must_use]
    pub fn warmup(&self) -> &str {
        &self.warmup
    }

    /// System instructions for the proofreading model.
    #[must_use]
    pub fn correction_prompt(&self) -> &str {
        &self.correction_prompt
    }

    /// Localized keys for the proofreading message.
    #[must_use]
    pub(crate) const fn correction_fields(&self) -> &CorrectionFields {
        &self.correction_fields
    }

    /// Case-folded forms that can precede a period without ending a sentence.
    #[must_use]
    pub const fn abbreviations(&self) -> &HashSet<String> {
        &self.abbreviations
    }

    /// Segment assembly policy for this language.
    #[must_use]
    pub const fn join(&self) -> JoinPolicy {
        self.join
    }

    /// Whether this language supports early proofreading.
    #[must_use]
    pub const fn progressive(&self) -> bool {
        self.progressive
    }
}

/// The writing pack compiled in for `code`, if any.
///
/// # Errors
///
/// Returns [`LanguagePackError`] if the embedded resource is invalid.
pub fn builtin(code: &str) -> Result<Option<Arc<LanguagePack>>, LanguagePackError> {
    BUILTIN
        .iter()
        .find(|(name, _)| *name == code)
        .map(|(_, bytes)| LanguagePack::parse(bytes).map(Arc::new))
        .transpose()
}

/// Select the writing pack for `code`: the file at `external`, or the built-in
/// pack. A file must exist and declare the same code. No other language is
/// ever substituted.
///
/// # Errors
///
/// Returns an error for an unreadable or invalid file, or a code mismatch.
pub fn resolve(code: &str, external: Option<&Path>) -> anyhow::Result<Option<Arc<LanguagePack>>> {
    use anyhow::{Context, ensure};

    let Some(path) = external else {
        return Ok(builtin(code)?);
    };
    let bytes = read_regular(path, MAX_PACK_BYTES).context("read language pack")?;
    let pack = LanguagePack::parse(&bytes)?;
    ensure!(
        pack.code() == code,
        "language pack code must match --language"
    );
    Ok(Some(Arc::new(pack)))
}

#[cfg(test)]
const FRENCH: &[u8] = BUILTIN[0].1;

#[cfg(test)]
pub(crate) fn test_pack() -> serde_json::Value {
    serde_json::from_slice(FRENCH).expect("embedded language JSON")
}

#[cfg(test)]
pub(crate) fn french() -> Arc<LanguagePack> {
    builtin("fr")
        .expect("valid embedded pack")
        .expect("embedded French pack")
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn parse(value: &Value) -> Result<LanguagePack, LanguagePackError> {
        LanguagePack::parse(value.to_string().as_bytes())
    }

    #[test]
    fn every_builtin_pack_is_valid_and_registered_under_its_code() -> Result<(), LanguagePackError>
    {
        for (code, bytes) in BUILTIN {
            assert_eq!(LanguagePack::parse(bytes)?.code(), *code);
            assert!(builtin(code)?.is_some());
        }
        Ok(())
    }

    #[test]
    fn a_parsed_pack_is_independent_of_the_builtin_one() -> Result<(), LanguagePackError> {
        let fr = french();
        assert_eq!(fr.code(), "fr");
        assert_eq!(fr.join(), JoinPolicy::Space);
        assert_eq!(fr.join().separator(), " ");
        assert!(fr.progressive());

        let mut input = test_pack();
        input["code"] = json!("abc");
        input["join"] = json!("compact");
        input["progressive"] = json!(false);
        input["abbreviations"] = json!(["AbC"]);
        input["correction_prompt"] = json!("x");
        let other = parse(&input)?;
        assert_eq!(other.code(), "abc");
        assert_eq!(other.profile_prefix(), fr.profile_prefix());
        assert_ne!(other.correction_prompt(), fr.correction_prompt());
        assert_eq!(other.join().separator(), "");
        assert!(!other.progressive());
        assert!(other.abbreviations().contains("abc"));
        assert!(!french().abbreviations().contains("abc"));
        assert_eq!(french().code(), "fr");
        Ok(())
    }

    #[test]
    fn unavailable_writing_languages_never_inherit_french() -> Result<(), LanguagePackError> {
        assert_eq!(
            builtin("fr")?.as_deref().map(LanguagePack::code),
            Some("fr")
        );
        for code in ["de", "unklang", "zzz"] {
            assert!(builtin(code)?.is_none());
        }
        Ok(())
    }

    #[test]
    fn external_selection_never_falls_back_to_another_language() -> anyhow::Result<()> {
        use std::path::Path;
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../resources/languages/fr.json");
        let external = resolve("fr", Some(&path))?.expect("French override");
        let built_in = resolve("fr", None)?.expect("built-in French");
        assert_eq!(external.correction_prompt(), built_in.correction_prompt());
        assert_eq!(external.profile_prefix(), built_in.profile_prefix());
        assert_eq!(external.abbreviations(), built_in.abbreviations());
        assert!(resolve("de", None)?.is_none());
        for language in ["de", "unklang"] {
            assert!(resolve(language, Some(&path)).is_err());
        }
        assert!(resolve("fr", Some(&path.with_extension("missing"))).is_err());
        assert!(resolve("fr", path.parent()).is_err());
        Ok(())
    }

    #[test]
    fn schema_requires_exact_objects_and_one_document() {
        let input = test_pack();
        let positional = json!([
            input["version"],
            input["code"],
            input["profile_prefix"],
            input["warmup"],
            input["correction_prompt"],
            input["correction_fields"],
            input["abbreviations"],
            input["join"],
            input["progressive"]
        ]);
        assert!(parse(&positional).is_err());
        let mut missing = input.clone();
        missing
            .as_object_mut()
            .expect("pack object")
            .remove("progressive");
        assert!(parse(&missing).is_err());
        let mut extra = input.clone();
        extra["correction_fields"]["extra"] = json!("x");
        assert!(parse(&extra).is_err());

        let json = input.to_string();
        for malformed in [
            json.replacen('{', r#"{"version":1,"#, 1),
            json.replace(
                r#""correction_fields":{"#,
                r#""correction_fields":{"profile":"x","#,
            ),
            format!("{json}{{}}"),
        ] {
            assert!(LanguagePack::parse(malformed.as_bytes()).is_err());
        }
        let mut malformed = FRENCH.to_vec();
        let position = malformed
            .iter()
            .position(|byte| !byte.is_ascii())
            .expect("UTF-8 text");
        malformed[position] = 0xff;
        assert!(LanguagePack::parse(&malformed).is_err());
    }

    #[test]
    fn rejects_invalid_codes_templates_keys_controls_and_abbreviations() {
        for (field, invalid) in [
            ("extra", json!(false)),
            ("version", json!(2)),
            ("code", json!("a")),
            ("code", json!("abcd")),
            ("code", json!("Fr")),
            ("code", json!("a0")),
            ("code", json!("é")),
            ("code", json!("unklang")),
            ("join", json!("other")),
            ("progressive", json!("true")),
            ("profile_prefix", json!("x")),
            ("profile_prefix", json!("{{profile}}")),
            ("profile_prefix", json!("{profile}{profile}")),
            ("profile_prefix", json!("{profile}\n\n")),
            ("profile_prefix", json!("{profile}\0")),
            ("warmup", json!(" \u{2003}")),
            ("warmup", json!("a\0b")),
            ("correction_prompt", json!("")),
            ("correction_prompt", json!("x\u{0085}")),
            ("correction_fields", json!(["x", "y", "z"])),
            ("abbreviations", json!([""])),
            ("abbreviations", json!(["a."])),
            ("abbreviations", json!(["a", "A"])),
            (
                "abbreviations",
                json!(["a".repeat(MAX_ABBREVIATION_BYTES + 1)]),
            ),
        ] {
            let mut input = test_pack();
            input[field] = invalid;
            assert!(parse(&input).is_err(), "{field}");
        }
        for invalid in [
            json!(""),
            json!(" a"),
            json!("a\tb"),
            json!("x".repeat(MAX_FIELD_BYTES + 1)),
        ] {
            let mut input = test_pack();
            input["correction_fields"]["profile"] = invalid;
            assert!(parse(&input).is_err());
        }
        let mut input = test_pack();
        input["correction_fields"]["profile"] = input["correction_fields"]["transcript"].clone();
        assert!(parse(&input).is_err());
    }

    #[test]
    fn sizes_are_bounded_in_bytes_and_counts() -> Result<(), LanguagePackError> {
        let mut bytes = FRENCH.to_vec();
        bytes.resize(MAX_PACK_BYTES, b' ');
        LanguagePack::parse(&bytes)?;
        bytes.push(b' ');
        assert!(LanguagePack::parse(&bytes).is_err());

        let mut input = test_pack();
        for (field, prefix, limit) in [
            ("warmup", "", MAX_WARMUP_BYTES),
            ("profile_prefix", "{profile}", MAX_PREFIX_BYTES),
            ("correction_prompt", "", MAX_PROMPT_BYTES),
        ] {
            let full = format!("{prefix}{}", "x".repeat(limit - prefix.len()));
            input[field] = json!(full);
            parse(&input)?;
            input[field] = json!(format!("{full}x"));
            assert!(parse(&input).is_err());
            input[field] = json!(full);
        }
        input["correction_fields"]["profile"] = json!("é".repeat(MAX_FIELD_BYTES / 2));
        input["abbreviations"] = json!(["a".repeat(MAX_ABBREVIATION_BYTES)]);
        parse(&input)?;
        input["correction_fields"]["profile"] = json!("é".repeat(MAX_FIELD_BYTES / 2 + 1));
        assert!(parse(&input).is_err());

        let mut input = test_pack();
        let mut words: Vec<_> = ('a'..='z')
            .flat_map(|a| ('a'..='z').map(move |b| format!("{a}{b}")))
            .take(MAX_ABBREVIATIONS)
            .collect();
        input["abbreviations"] = json!(words);
        parse(&input)?;
        words.push("xxx".to_owned());
        input["abbreviations"] = json!(words);
        assert_eq!(
            parse(&input).err(),
            Some(LanguagePackError::TooManyAbbreviations)
        );
        Ok(())
    }

    #[test]
    fn language_pack_error_is_typed_redacted_and_anyhow_compatible() -> anyhow::Result<()> {
        let secret = "secret-untrusted-field";
        let malformed = format!(r#"{{"{secret}": 1}}"#);
        let err = LanguagePack::parse(malformed.as_bytes()).expect_err("unknown field must fail");
        assert!(matches!(
            err,
            LanguagePackError::InvalidJson { line: 1, .. }
        ));
        assert!(!err.to_string().contains(secret));
        assert!(!format!("{err:?}").contains(secret));
        assert!(err.source().is_none());

        // Typed errors propagate through `?` into `anyhow::Result` directly.
        let as_anyhow: anyhow::Error = err.into();
        assert!(as_anyhow.to_string().contains("invalid language pack JSON"));

        // Direct variant checks for non-JSON validation failures.
        let mut oversized = FRENCH.to_vec();
        oversized.resize(MAX_PACK_BYTES + 1, b' ');
        assert_eq!(
            LanguagePack::parse(&oversized).err(),
            Some(LanguagePackError::TooLarge)
        );
        let mut bad_code = test_pack();
        bad_code["code"] = json!("FR");
        assert_eq!(parse(&bad_code).err(), Some(LanguagePackError::InvalidCode));

        assert!(is_valid_code("fr"));
        assert!(is_valid_code("deu"));
        assert!(!is_valid_code("unklang"));
        assert!(!is_valid_code("FR"));
        for language in ["fr", "deu", "unklang"] {
            assert!(is_valid_speech_language(language));
        }
        for language in ["", "a", "FR", "a0", "éé", &"a".repeat(17)] {
            assert!(!is_valid_speech_language(language));
        }
        Ok(())
    }
}
