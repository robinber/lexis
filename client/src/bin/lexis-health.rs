//! Validate the launcher's health response on stdin without echoing its contents.

use std::borrow::Cow;
use std::io::{self, Read, Write};
use std::process::ExitCode;

use clap::Parser;
use lexis_protocol::MAX_HEALTH_BYTES;
use serde_json::Value;

#[derive(Parser)]
struct Checks {
    #[arg(long)]
    stop: bool,
    #[arg(long)]
    language: Option<String>,
    #[arg(long)]
    proofreader: bool,
}

fn verify_reader(checks: &Checks, reader: impl Read) -> Result<(), Cow<'static, str>> {
    let mut buf = Vec::new();
    reader
        .take(MAX_HEALTH_BYTES as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|_| Cow::Borrowed("Invalid Lexis health response."))?;
    if buf.len() > MAX_HEALTH_BYTES {
        return Err(Cow::Owned(format!(
            "Lexis health response exceeds {} KiB.",
            MAX_HEALTH_BYTES / 1024
        )));
    }
    let state: Value = serde_json::from_slice(&buf)
        .map_err(|_| Cow::Borrowed("Invalid Lexis health response."))?;
    let (Some(true), Some(busy)) = (state["ready"].as_bool(), state["busy"].as_bool()) else {
        return Err(Cow::Borrowed("Cannot verify Lexis worker state."));
    };
    if let Some(expected) = checks.language.as_deref()
        && state["language"].as_str() != Some(expected)
    {
        return Err(Cow::Borrowed(
            "The Lexis worker reports an incompatible language.",
        ));
    }
    if checks.proofreader && state["proofreader"] != true {
        return Err(Cow::Borrowed(
            "Start a Lexis worker with a proofreader before requesting proofreading.",
        ));
    }
    if checks.stop && busy {
        return Err(Cow::Borrowed(
            "Finish the active dictation before stopping Lexis.",
        ));
    }
    Ok(())
}

fn main() -> ExitCode {
    match verify_reader(&Checks::parse(), io::stdin().lock()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            // Best-effort diagnostic output; never panic when stderr is a closed pipe.
            let mut stderr = io::stderr().lock();
            let _ = writeln!(stderr, "{message}");
            let _ = stderr.flush();
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_checks() -> Checks {
        Checks {
            stop: false,
            language: None,
            proofreader: false,
        }
    }

    #[test]
    fn verify_reader_accepts_payload_at_exact_64_kib_limit() {
        let base = br#"{"ready":true,"busy":false}"#;
        let mut payload = vec![b' '; MAX_HEALTH_BYTES - base.len()];
        payload.extend_from_slice(base);
        assert_eq!(payload.len(), MAX_HEALTH_BYTES);
        assert_eq!(verify_reader(&default_checks(), payload.as_slice()), Ok(()));
    }

    #[test]
    fn verify_reader_rejects_oversized_and_unbounded_payloads() {
        let base = br#"{"ready":true,"busy":false}"#;
        let mut payload = vec![b' '; MAX_HEALTH_BYTES - base.len() + 1];
        payload.extend_from_slice(base);
        assert_eq!(payload.len(), MAX_HEALTH_BYTES + 1);
        assert_eq!(
            verify_reader(&default_checks(), payload.as_slice())
                .err()
                .as_deref(),
            Some("Lexis health response exceeds 64 KiB.")
        );
        // An infinite stream must stop immediately after MAX_HEALTH_BYTES + 1 bytes.
        assert_eq!(
            verify_reader(&default_checks(), io::repeat(b' '))
                .err()
                .as_deref(),
            Some("Lexis health response exceeds 64 KiB.")
        );
    }

    #[test]
    fn verify_reader_enforces_ready_stop_language_and_proofreader_flags() {
        assert_eq!(
            verify_reader(&default_checks(), &b"not json"[..])
                .err()
                .as_deref(),
            Some("Invalid Lexis health response.")
        );
        assert_eq!(
            verify_reader(&default_checks(), &br#"{"ready":false,"busy":false}"#[..])
                .err()
                .as_deref(),
            Some("Cannot verify Lexis worker state.")
        );
        assert_eq!(
            verify_reader(&default_checks(), &br#"{"ready":true}"#[..])
                .err()
                .as_deref(),
            Some("Cannot verify Lexis worker state.")
        );

        let stop = Checks {
            stop: true,
            ..default_checks()
        };
        assert_eq!(
            verify_reader(&stop, &br#"{"ready":true,"busy":true}"#[..])
                .err()
                .as_deref(),
            Some("Finish the active dictation before stopping Lexis.")
        );
        assert_eq!(
            verify_reader(&stop, &br#"{"ready":true,"busy":false}"#[..]),
            Ok(())
        );

        let lang = Checks {
            language: Some("fr".to_owned()),
            ..default_checks()
        };
        assert_eq!(
            verify_reader(&lang, &br#"{"ready":true,"busy":false}"#[..])
                .err()
                .as_deref(),
            Some("The Lexis worker reports an incompatible language.")
        );
        assert_eq!(
            verify_reader(
                &lang,
                &br#"{"ready":true,"busy":false,"language":"fr"}"#[..]
            ),
            Ok(())
        );
        assert_eq!(
            verify_reader(
                &lang,
                &br#"{"ready":true,"busy":false,"language":"en"}"#[..]
            )
            .err()
            .as_deref(),
            Some("The Lexis worker reports an incompatible language.")
        );
        assert_eq!(
            verify_reader(
                &lang,
                &br#"{"ready":true,"busy":false,"language":null}"#[..]
            )
            .err()
            .as_deref(),
            Some("The Lexis worker reports an incompatible language.")
        );

        let proofreader = Checks {
            proofreader: true,
            ..default_checks()
        };
        assert_eq!(
            verify_reader(
                &proofreader,
                &br#"{"ready":true,"busy":false,"proofreader":false}"#[..]
            )
            .err()
            .as_deref(),
            Some("Start a Lexis worker with a proofreader before requesting proofreading.")
        );
        assert_eq!(
            verify_reader(
                &proofreader,
                &br#"{"ready":true,"busy":false,"proofreader":true}"#[..]
            ),
            Ok(())
        );
    }
}
