//! Recorded CPython 3.12 replies from the original differential tests at REFERENCE.
//! Hash the exact JSON request bytes so case changes cannot reuse stale answers.

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};

const REFERENCE: &str = "25a4a179afa36454c8a17537792da22754fa657c";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture<T> {
    reference: String,
    input_sha256: String,
    response: T,
}

pub(super) fn load<T: DeserializeOwned>(source: &str, request: &impl Serialize) -> Result<T> {
    let fixture: Fixture<T> = serde_json::from_str(source)?;
    ensure!(
        fixture.reference == REFERENCE,
        "unexpected reference revision"
    );
    let digest = Sha256::digest(serde_json::to_vec(request)?);
    let actual = format!("{digest:x}");
    ensure!(
        actual == fixture.input_sha256,
        "reference input changed: expected {}, got {actual}",
        fixture.input_sha256
    );
    Ok(fixture.response)
}
