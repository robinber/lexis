//! Verify server argument and startup failures before any model is loaded.

use std::process::Command;

#[test]
fn rejects_external_commands() -> std::io::Result<()> {
    for arguments in [
        &["--"][..],
        &["--qwen", "q", "--"],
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

#[cfg(not(feature = "native-gpu"))]
#[test]
fn cpu_build_reports_missing_feature_before_binding() -> std::io::Result<()> {
    let occupied = std::net::TcpListener::bind("127.0.0.1:0")?;
    let output = Command::new(env!("CARGO_BIN_EXE_lexis-server"))
        .args(["--model", "m", "--mmproj", "p", "--listen"])
        .arg(occupied.local_addr()?.to_string())
        .output()?;
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("--features native-gpu"));
    Ok(())
}

#[cfg(feature = "native-gpu")]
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
                "--qwen",
                "q",
            ])
            .output()?;
        assert_eq!(output.status.code(), Some(1));
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(
            message.contains("Qwen requires a language pack"),
            "{message}"
        );
    }
    Ok(())
}

#[cfg(feature = "native-gpu")]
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
        ("tests/fixtures", "must be a regular file"),
        ("tests/fixtures/nonexistent.json", "inspect language pack"),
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
