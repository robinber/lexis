//! Compare a result with a JSON snapshot owned by this repository.
//!
//! Exactly `LEXIS_BLESS=1` rewrites the snapshot instead of comparing.

use std::{env, fs, path::PathBuf};

use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::Value;

fn difference(path: &str, actual: &Value, expected: &Value) -> Option<String> {
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            a.keys()
                .chain(e.keys())
                .find_map(|key| match (a.get(key), e.get(key)) {
                    (Some(x), Some(y)) => difference(&format!("{path}/{key}"), x, y),
                    (x, y) => Some(format!("{path}/{key}: {x:?} != {y:?}")),
                })
        }
        (Value::Array(a), Value::Array(e)) if a.len() == e.len() => a
            .iter()
            .zip(e)
            .enumerate()
            .find_map(|(index, (x, y))| difference(&format!("{path}/{index}"), x, y)),
        _ if actual == expected => None,
        _ => Some(format!("{path}: {actual} != {expected}")),
    }
}

pub(crate) fn check(name: &str, actual: &impl Serialize) -> Result<()> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(format!("{name}.json"));
    let actual = serde_json::to_value(actual)?;
    if env::var_os("LEXIS_BLESS").is_some_and(|value| value == "1") {
        let mut text = serde_json::to_string_pretty(&actual)?;
        text.push('\n');
        return fs::write(&path, text).with_context(|| format!("write {}", path.display()));
    }
    let text = fs::read_to_string(&path)
        .with_context(|| format!("read {}; create it with LEXIS_BLESS=1", path.display()))?;
    let expected: Value = serde_json::from_str(&text)?;
    if let Some(first) = difference("", &actual, &expected) {
        bail!("{name}.json: {first}\nRerun with LEXIS_BLESS=1 if this change is intended.");
    }
    Ok(())
}
