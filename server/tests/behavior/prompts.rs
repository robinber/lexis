//! Profile parsing, dictionary merging and the two model inputs.

use std::{collections::BTreeMap, path::Path};

use anyhow::Result;
use serde_json::{Value, json};

use lexis_server::prompts::{
    WritingProfile, context_text, correction_input, load_profiles, parse_profiles, with_profile,
};

use crate::{golden, support::french};

fn outcome<T: serde::Serialize, E>(result: Result<T, E>) -> Value {
    match result {
        Ok(value) => json!({"ok": true, "value": value}),
        Err(_) => json!({"ok": false}),
    }
}

#[test]
fn prompts_and_profiles() -> Result<()> {
    let max_256 = "a".repeat(256);
    let over_256 = "a".repeat(257);
    let utf8_256 = "é".repeat(128); // 256 UTF-8 bytes
    let utf8_258 = "é".repeat(129); // 258 UTF-8 bytes
    let list_512: Vec<String> = (0..512).map(|i| format!("t{i}")).collect();
    let list_513: Vec<String> = (0..513).map(|i| format!("t{i}")).collect();

    let profile_payloads = vec![
        json!({"terminal": ["/doc", "git"], "codex": ["Rust", "Tokio"]}),
        json!({"conversation": ["Café", max_256, utf8_256]}),
        json!({"codex": list_512}),
        json!({"codex": list_513}),
        json!({"unknown": ["ok"]}),
        json!({"codex": [""]}),
        json!({"codex": ["   \x1c "]}),
        json!({"codex": ["a\nb"]}),
        json!({"codex": ["a\tb"]}),
        json!({"codex": ["a\u{00a0}b"]}),
        json!({"codex": ["a\u{202f}b"]}),
        json!({"codex": [over_256]}),
        json!({"codex": [utf8_258]}),
        json!(["not-a-dict"]),
        json!({"codex": [123]}),
    ];

    let with_profile_cases = [
        (vec![], vec!["Rust".to_owned()]),
        (
            vec!["  git  ".to_owned()],
            vec!["Git".to_owned(), "  Rust  ".to_owned(), "/doc".to_owned()],
        ),
        (
            vec!["Straße".to_owned(), "Été".to_owned()],
            vec!["STRASSE".to_owned(), "été".to_owned(), "nouveau".to_owned()],
        ),
        // Cherokee folds uppercase and lowercase letters to the same uppercase form.
        (vec!["\u{13a0}".to_owned()], vec!["\u{ab70}".to_owned()]),
        (list_512.clone(), vec!["overflow".to_owned()]),
        (list_512, vec!["T0".to_owned()]),
        (vec!["  ".to_owned()], vec!["Rust".to_owned()]),
    ];

    let context_cases: Vec<(Option<WritingProfile>, Vec<String>)> = vec![
        (
            Some(WritingProfile::Codex),
            vec!["/trace".to_owned(), "/open".to_owned()],
        ),
        (
            Some(WritingProfile::Terminal),
            vec!["  /doc  ".to_owned(), "API REST".to_owned()],
        ),
        (Some(WritingProfile::Conversation), vec![]),
        (None, vec!["  /doc  ".to_owned()]),
        (None, vec![]),
        (Some(WritingProfile::Codex), vec!["  ".to_owned()]),
    ];

    let correction_cases = [
        (
            WritingProfile::Terminal,
            vec!["/doc".to_owned()],
            "API REST",
        ),
        (
            WritingProfile::Codex,
            vec!["Tokio".to_owned(), "«guillemets»".to_owned()],
            "L'état \"ok\" \navec accent éàü\t\\",
        ),
        (WritingProfile::Conversation, vec![], ""),
    ];

    let profiles: Vec<Value> = profile_payloads
        .iter()
        .map(|input| {
            outcome(parse_profiles(&input.to_string()).map(|map| {
                map.into_iter()
                    .map(|(profile, terms)| (profile.as_str(), terms))
                    .collect::<BTreeMap<_, _>>()
            }))
        })
        .collect();
    let merged: Vec<Value> = with_profile_cases
        .iter()
        .map(|(terms, additions)| outcome(with_profile(terms, additions)))
        .collect();
    // A context without a pack is the dictionary alone, whatever the profile.
    let pack = french();
    let contexts: Vec<Value> = context_cases
        .iter()
        .map(|(profile, terms)| {
            outcome(context_text(
                profile.map(|_| &*pack),
                profile.unwrap_or_default(),
                terms,
            ))
        })
        .collect();
    let corrections = correction_cases
        .iter()
        .map(|(profile, terms, raw)| correction_input(&pack, *profile, terms, raw))
        .collect::<Result<Vec<_>, _>>()?;
    golden::check(
        "prompts",
        &json!({
            "profiles": profiles,
            "with_profile": merged,
            "context_text": contexts,
            "correction_input": corrections,
        }),
    )?;

    let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/profiles.json");
    assert!(!load_profiles(&example)?.is_empty());
    Ok(())
}
