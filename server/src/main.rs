//! Serve one resident speech model, and optionally a proofreader, over WebSocket.

use std::{net::SocketAddr, path::PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use lexis_server::config::Config;

mod runtime;

fn parse_language(value: &str) -> std::result::Result<String, &'static str> {
    if lexis_server::language::is_valid_speech_language(value) {
        Ok(value.to_owned())
    } else {
        Err("expected 2 to 16 lowercase ASCII letters")
    }
}

#[derive(Parser)]
#[command(about)]
struct Args {
    #[arg(long, default_value_t = SocketAddr::from(([127, 0, 0, 1], lexis_protocol::DEFAULT_PORT)))]
    listen: SocketAddr,
    /// Speech decoder GGUF.
    #[arg(long)]
    model: PathBuf,
    /// Matching audio encoder GGUF.
    #[arg(long)]
    mmproj: PathBuf,
    /// Optional LoRA GGUF for transcription.
    #[arg(long)]
    adapter: Option<PathBuf>,
    /// Chat GGUF for sessions requesting correction.
    #[arg(long)]
    proofreader: Option<PathBuf>,
    /// Optional shared writing profile JSON.
    #[arg(long)]
    profiles: Option<PathBuf>,
    /// Language identifier given to the speech model.
    #[arg(long, value_parser = parse_language)]
    language: String,
    /// Optional JSON writing pack matching the selected speech language.
    #[arg(long)]
    language_pack: Option<PathBuf>,
    /// Optional JSON file overriding tunable behaviour.
    #[arg(long)]
    config: Option<PathBuf>,
}

fn main() -> Result<()> {
    runtime::run(serve(Args::parse()))
}

async fn serve(args: Args) -> Result<()> {
    let config = args
        .config
        .as_deref()
        .map(Config::load)
        .transpose()
        .context("load configuration")?
        .unwrap_or_default();
    let listener = tokio::net::TcpListener::bind(args.listen).await?;
    let server = lexis_server::ServerConfig {
        model: args.model,
        mmproj: args.mmproj,
        adapter: args.adapter,
        proofreader: args.proofreader,
        profiles: args.profiles,
        language: args.language,
        language_pack: args.language_pack,
        config,
    };
    lexis_server::serve(listener, server, shutdown()).await
}

#[cfg(unix)]
async fn shutdown() -> std::io::Result<()> {
    use tokio::signal::unix::{SignalKind, signal};
    let mut terminate = signal(SignalKind::terminate())?;
    tokio::select! {
        result = tokio::signal::ctrl_c() => result,
        _ = terminate.recv() => Ok(()),
    }
}

#[cfg(not(unix))]
async fn shutdown() -> std::io::Result<()> {
    tokio::signal::ctrl_c().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::error::{ContextKind, ContextValue};

    const REQUIRED: [&str; 7] = ["s", "--model", "m", "--mmproj", "p", "--language", "xx"];

    #[test]
    fn only_the_speech_model_and_its_language_are_required() -> Result<()> {
        let args = Args::try_parse_from(REQUIRED)?;
        assert_eq!(args.listen.port(), lexis_protocol::DEFAULT_PORT);
        assert!(args.listen.ip().is_loopback());
        assert_eq!(args.language, "xx");
        assert!(args.adapter.is_none() && args.proofreader.is_none());
        assert!(args.profiles.is_none() && args.language_pack.is_none());
        assert!(args.config.is_none());

        assert!(Args::try_parse_from(["s"]).is_err());
        for (index, missing) in [
            (1, "--model <MODEL>"),
            (3, "--mmproj <MMPROJ>"),
            (5, "--language <LANGUAGE>"),
        ] {
            let mut partial = REQUIRED.to_vec();
            partial.drain(index..index + 2);
            let error = Args::try_parse_from(partial).err();
            assert!(matches!(
                error.as_ref().and_then(|e| e.get(ContextKind::InvalidArg)),
                Some(ContextValue::Strings(required)) if required == &[missing]
            ));
        }
        Ok(())
    }

    #[test]
    fn accepts_every_optional_setting() -> Result<()> {
        let args = Args::try_parse_from(REQUIRED.into_iter().chain([
            "--adapter",
            "a",
            "--proofreader",
            "q",
            "--profiles",
            "f",
            "--language-pack",
            "test pack.json",
            "--config",
            "tuning.json",
            "--listen",
            "127.0.0.1:18765",
        ]))?;
        assert_eq!(args.model, PathBuf::from("m"));
        assert_eq!(args.mmproj, PathBuf::from("p"));
        assert_eq!(args.adapter, Some(PathBuf::from("a")));
        assert_eq!(args.proofreader, Some(PathBuf::from("q")));
        assert_eq!(args.profiles, Some(PathBuf::from("f")));
        assert_eq!(args.language_pack, Some(PathBuf::from("test pack.json")));
        assert_eq!(args.config, Some(PathBuf::from("tuning.json")));
        assert_eq!(args.listen, "127.0.0.1:18765".parse()?);
        Ok(())
    }

    #[test]
    fn rejects_a_malformed_language_identifier_before_loading() -> Result<()> {
        for valid in ["fr", "en", "deu", "unklang"] {
            let args =
                Args::try_parse_from(["s", "--model", "m", "--mmproj", "p", "--language", valid])?;
            assert_eq!(args.language, valid);
        }
        for invalid in ["FR", "a", "", "a0", "éé", "fr-fr"] {
            assert!(
                Args::try_parse_from(["s", "--model", "m", "--mmproj", "p", "--language", invalid])
                    .is_err(),
                "{invalid:?}"
            );
        }
        Ok(())
    }
}
