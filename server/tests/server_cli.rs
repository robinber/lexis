//! Verify server argument and startup failures before any model is loaded.

use std::process::Command;

#[test]
fn rejects_external_commands() -> std::io::Result<()> {
    for arguments in [
        &["--"][..],
        &["--proofreader", "q", "--"],
        &["--model", "m", "--mmproj", "p", "--"],
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_lexis-server"))
            .args(["--listen", "127.0.0.1:0"])
            .args(arguments)
            .args([env!("CARGO_BIN_EXE_lexis-server"), "--help"])
            .output()?;
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains("unexpected argument"));
    }
    Ok(())
}

#[test]
fn rejects_proofreading_without_a_matching_pack_before_loading_models() -> std::io::Result<()> {
    for code in ["de", "unklang"] {
        let output = Command::new(env!("CARGO_BIN_EXE_lexis-server"))
            .args([
                "--listen",
                "127.0.0.1:0",
                "--language",
                code,
                "--model",
                "m",
                "--mmproj",
                "p",
                "--proofreader",
                "q",
            ])
            .output()?;
        assert_eq!(output.status.code(), Some(1));
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(
            message.contains("proofreading requires a language pack"),
            "{message}"
        );
    }
    Ok(())
}

#[test]
fn explicit_pack_must_be_readable_valid_and_match_before_model_loading() -> std::io::Result<()> {
    use std::path::Path;
    let base = Path::new(env!("CARGO_MANIFEST_DIR"));
    for (path, message) in [
        (
            "../resources/languages/fr.json",
            "language pack code must match",
        ),
        ("tests/fixtures/segments.json", "invalid language pack JSON"),
        ("tests/fixtures", "expected a regular file"),
        ("tests/fixtures/nonexistent.json", "read language pack"),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_lexis-server"))
            .args([
                "--listen",
                "127.0.0.1:0",
                "--language",
                "de",
                "--model",
                "m",
                "--mmproj",
                "p",
                "--language-pack",
            ])
            .arg(base.join(path))
            .output()?;
        assert_eq!(output.status.code(), Some(1));
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(message), "{error}");
        assert!(!error.contains("GGUF"));
    }
    Ok(())
}

#[test]
fn a_configuration_file_is_checked_before_any_model_is_loaded() -> std::io::Result<()> {
    use std::path::Path;
    let base = Path::new(env!("CARGO_MANIFEST_DIR"));
    for (path, message) in [
        (
            "tests/fixtures/segments.json",
            "invalid configuration at line",
        ),
        (
            "tests/fixtures/nonexistent.json",
            "cannot read the configuration file",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_lexis-server"))
            .args([
                "--listen",
                "127.0.0.1:0",
                "--language",
                "fr",
                "--model",
                "m",
                "--mmproj",
                "p",
                "--config",
            ])
            .arg(base.join(path))
            .output()?;
        assert_eq!(output.status.code(), Some(1));
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(error.contains(message), "{error}");
        assert!(!error.contains("GGUF"));
    }
    Ok(())
}
