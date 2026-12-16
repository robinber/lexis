//! Serve a single resident Lexis inference engine over WebSocket.

use std::{net::SocketAddr, path::PathBuf};

use anyhow::Result;
use clap::Parser;

#[cfg(feature = "native-gpu")]
mod runtime;

fn parse_language(value: &str) -> std::result::Result<String, &'static str> {
    if lexis_server::language::is_valid_speech_language(value) {
        Ok(value.to_owned())
    } else {
        Err("expected 2-3 lowercase ASCII letters (not \"pnc\") or \"unklang\"")
    }
}

#[derive(Parser)]
#[command(about)]
struct Args {
    #[arg(long, default_value = "127.0.0.1:8765")]
    listen: SocketAddr,
    /// Cohere decoder GGUF.
    #[arg(long)]
    model: PathBuf,
    /// Matching audio encoder GGUF.
    #[arg(long)]
    mmproj: PathBuf,
    /// Optional LoRA GGUF for transcription.
    #[arg(long)]
    adapter: Option<PathBuf>,
    /// Qwen GGUF for sessions requesting correction.
    #[arg(long)]
    qwen: Option<PathBuf>,
    /// Optional shared writing profile JSON.
    #[arg(long)]
    profiles: Option<PathBuf>,
    /// Speech language token identifier.
    #[arg(long, default_value = "fr", value_parser = parse_language)]
    language: String,
    /// Optional JSON writing pack matching the selected speech language.
    #[arg(long)]
    language_pack: Option<PathBuf>,
}

#[cfg(not(feature = "native-gpu"))]
fn main() -> Result<()> {
    Args::parse();
    anyhow::bail!("Native inference requires building lexis-server with --features native-gpu")
}

#[cfg(feature = "native-gpu")]
fn main() -> Result<()> {
    runtime::run(serve(Args::parse()))
}

#[cfg(feature = "native-gpu")]
async fn serve(args: Args) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    let config = lexis_server::NativeConfig {
        model: args.model,
        mmproj: args.mmproj,
        adapter: args.adapter,
        qwen: args.qwen,
        profiles: args.profiles,
        language: args.language,
    };
    lexis_server::serve_native_with_pack(listener, config, args.language_pack, shutdown()).await
}

#[cfg(all(feature = "native-gpu", unix))]
async fn shutdown() -> std::io::Result<()> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut terminate = signal(SignalKind::terminate())?;
    tokio::select! {
        result = tokio::signal::ctrl_c() => result,
        _ = terminate.recv() => Ok(()),
    }
}

#[cfg(all(feature = "native-gpu", not(unix)))]
async fn shutdown() -> std::io::Result<()> {
    tokio::signal::ctrl_c().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::{ContextKind, ContextValue};

    #[test]
    fn native_proofreading_does_not_require_an_adapter() -> Result<()> {
        let args = Args::try_parse_from(["s", "--model", "m", "--mmproj", "p", "--qwen", "q"])?;
        assert_eq!(args.qwen, Some(PathBuf::from("q")));
        assert_eq!(args.adapter, None);
        assert_eq!(args.listen, "127.0.0.1:8765".parse()?);
        assert_eq!(args.language, "fr");
        assert_eq!(args.language_pack, None);
        Ok(())
    }

    #[test]
    fn decoder_and_encoder_are_required_together() {
        assert!(Args::try_parse_from(["s"]).is_err());
        for (supplied, missing) in [
            ("--model", "--mmproj <MMPROJ>"),
            ("--mmproj", "--model <MODEL>"),
        ] {
            let error = Args::try_parse_from(["s", supplied, "file"]).err();
            assert!(matches!(
                error.as_ref().and_then(|e| e.get(ContextKind::InvalidArg)),
                Some(ContextValue::Strings(required)) if required == &[missing]
            ));
        }
        assert!(Args::try_parse_from(["s", "--model", "m", "--mmproj", "p"]).is_ok());
    }

    #[test]
    fn accepts_optional_native_settings() -> Result<()> {
        let args = Args::try_parse_from([
            "s",
            "--model",
            "m",
            "--mmproj",
            "p",
            "--adapter",
            "a",
            "--qwen",
            "q",
            "--profiles",
            "f",
            "--language",
            "en",
            "--language-pack",
            "test pack.json",
            "--listen",
            "127.0.0.1:18765",
        ])?;
        assert_eq!(args.model, PathBuf::from("m"));
        assert_eq!(args.mmproj, PathBuf::from("p"));
        assert_eq!(args.adapter, Some(PathBuf::from("a")));
        assert_eq!(args.qwen, Some(PathBuf::from("q")));
        assert_eq!(args.profiles, Some(PathBuf::from("f")));
        assert_eq!(args.language, "en");
        assert_eq!(args.language_pack, Some(PathBuf::from("test pack.json")));
        assert_eq!(args.listen, "127.0.0.1:18765".parse()?);
        Ok(())
    }

    #[test]
    fn validates_speech_language_argument_at_parse_time() -> Result<()> {
        for valid in ["fr", "en", "deu", "unklang"] {
            let args =
                Args::try_parse_from(["s", "--model", "m", "--mmproj", "p", "--language", valid])?;
            assert_eq!(args.language, valid);
        }
        for invalid in ["pnc", "FR", "a", "abcd", "invalid", "", "a0", "éé"] {
            assert!(
                Args::try_parse_from(["s", "--model", "m", "--mmproj", "p", "--language", invalid])
                    .is_err(),
                "{invalid:?}"
            );
        }
        Ok(())
    }
}
