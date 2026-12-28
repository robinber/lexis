//! Cross-crate wire integration tests driving the real `lexis-cli` client
//! against a real `lexis-server` loopback HTTP/WebSocket listener.

use std::{
    fs,
    net::SocketAddr,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result};
use lexis_protocol::{
    CorrectionStatus, HealthResponse, LanguagePackInfo, PackSource, SAMPLE_RATE, ServerEvent,
    TranscriptionMode,
};
use serde_json::Value;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::oneshot,
    time,
};

use super::{Job, resident::run_session, serve_with};
use crate::{
    config::{Config, Timeouts},
    language::PACK_VERSION,
    progressive::{CorrectionContext, ProofreadBackend, ProofreadError},
    prompts::WritingProfile,
    streaming::{DecodedSegment, SegmentRecognizer, StreamError},
};

const GUARD: Duration = Duration::from_secs(10);
// 400 ms at 16 kHz comfortably exceeds the 240 ms default first preview.
const WAV_SAMPLES: usize = 6_400;

struct TempWav(PathBuf);

impl TempWav {
    fn create(label: &str, samples: usize) -> Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "lexis-server-cli-it-{}-{label}-{id}.wav",
            std::process::id()
        ));
        let data_bytes = u32::try_from(samples * 2).context("wav sample count overflow")?;
        let riff_size = data_bytes + 36;
        let sample_rate = u32::try_from(SAMPLE_RATE).context("sample rate overflow")?;
        let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&riff_size.to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for _ in 0..samples {
            bytes.extend_from_slice(&0x1234_i16.to_le_bytes());
        }
        fs::write(&path, bytes)?;
        Ok(Self(path))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempWav {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct MockAsr {
    utterance: &'static str,
    fail: bool,
}

impl SegmentRecognizer for MockAsr {
    fn decode(&mut self, _pcm: &[u8], _final_decode: bool) -> Result<DecodedSegment, StreamError> {
        if self.fail {
            return Err(StreamError::Decode("backend failure".into()));
        }
        Ok(DecodedSegment::normal(self.utterance.to_owned()))
    }
}

struct MockProofreader;

impl ProofreadBackend for MockProofreader {
    fn apply(
        &self,
        raw: &str,
        _dictionary: &[String],
        _profile: WritingProfile,
        _ctx: &CorrectionContext<'_>,
    ) -> Result<(String, CorrectionStatus), ProofreadError> {
        Ok((format!("{raw}."), CorrectionStatus::Ok))
    }
}

fn ready_status() -> Result<Value> {
    Ok(serde_json::json!({
        "language": "fr",
        "language_pack": {
            "code": "fr",
            "version": PACK_VERSION,
            "source": PackSource::Builtin,
        },
        "proofreader": true,
        "progressive": true,
        "profile_count": 0,
        "load_ms": 12,
    }))
}

async fn with_server<T>(
    utterance: &'static str,
    fail_asr: bool,
    client: impl AsyncFnOnce(SocketAddr) -> Result<T>,
) -> Result<T> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let server = serve_with(
        listener,
        Timeouts::default(),
        move |_, _| {
            let status = ready_status()?;
            Ok((status, move |job: Job| {
                run_session(
                    job,
                    &Default::default(),
                    crate::language::builtin("fr")?,
                    Some(Arc::new(MockProofreader)),
                    &Config::default(),
                    |_, _, _| {
                        Ok(MockAsr {
                            utterance,
                            fail: fail_asr,
                        })
                    },
                )
            }))
        },
        async { shutdown_rx.await.map_err(std::io::Error::other) },
    );
    let requests = async {
        let result = client(addr).await;
        let _ = shutdown_tx.send(());
        result
    };
    let (served, requested) =
        time::timeout(GUARD, async { tokio::join!(server, requests) }).await?;
    served?;
    requested
}

async fn fetch_health(addr: SocketAddr) -> Result<HealthResponse> {
    let mut stream = TcpStream::connect(addr).await?;
    stream
        .write_all(
            format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
        )
        .await?;
    let mut response = String::new();
    stream.read_to_string(&mut response).await?;
    let (headers, body) = response.split_once("\r\n\r\n").context("HTTP response")?;
    anyhow::ensure!(
        headers.starts_with("HTTP/1.1 200"),
        "unexpected health status: {headers}"
    );
    let parsed: HealthResponse = serde_json::from_str(body)?;
    Ok(parsed)
}

#[tokio::test]
async fn cli_plain_dictation_matches_server_wire_schema() -> Result<()> {
    let wav = TempWav::create("plain", WAV_SAMPLES)?;
    let wav_str = wav.path().to_str().context("non-utf8 temp wav path")?;
    let request = lexis_cli::parse_open_request(&[
        "lexis-cli",
        "--wav",
        wav_str,
        "--term",
        "Lexis",
        "--preview-ms",
        "100",
    ])?;
    let events = with_server("bonjour monde", false, async |addr| {
        let url = format!("ws://{addr}/v1/dictation");
        lexis_cli::replay_wav_events(&url, &request, wav.path()).await
    })
    .await?;

    let kinds: Vec<_> = events.iter().map(ServerEvent::kind).collect();
    assert_eq!(kinds.first(), Some(&"opened"));
    assert!(kinds.contains(&"preview"), "expected preview in {kinds:?}");
    assert!(kinds.contains(&"commit"), "expected commit in {kinds:?}");
    assert!(kinds.contains(&"raw"), "expected raw in {kinds:?}");
    assert!(kinds.contains(&"final"), "expected final in {kinds:?}");
    assert_eq!(kinds.last(), Some(&"end"));

    assert!(matches!(
        &events[0],
        ServerEvent::Opened {
            dictionary_size: 1,
            replacement_count: None,
            mode: TranscriptionMode::Clean,
            correction: false,
            ..
        }
    ));
    let final_event = events
        .iter()
        .find_map(|ev| match ev {
            ServerEvent::Final { text, status, .. } => Some((text.as_str(), *status)),
            _ => None,
        })
        .context("missing final event")?;
    assert_eq!(final_event, ("bonjour monde", CorrectionStatus::Disabled));
    assert!(matches!(
        events.last(),
        Some(ServerEvent::End {
            end: Some(WAV_SAMPLES),
            status,
            ..
        }) if status == "normal"
    ));
    Ok(())
}

#[tokio::test]
async fn cli_replacements_and_correction_round_trip_against_real_server() -> Result<()> {
    let wav = TempWav::create("corrected", WAV_SAMPLES)?;
    let wav_str = wav.path().to_str().context("non-utf8 temp wav path")?;
    let request = lexis_cli::parse_open_request(&[
        "lexis-cli",
        "--wav",
        wav_str,
        "--replacement",
        "Zorka=Zorca",
        "--correction",
    ])?;
    let events = with_server("bonjour zorka", false, async |addr| {
        let url = format!("ws://{addr}/v1/dictation");
        lexis_cli::replay_wav_events(&url, &request, wav.path()).await
    })
    .await?;

    assert!(matches!(
        &events[0],
        ServerEvent::Opened {
            replacement_count: Some(1),
            correction: true,
            correction_ready: true,
            ..
        }
    ));
    let raw_text = events
        .iter()
        .find_map(|ev| match ev {
            ServerEvent::Raw { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .context("missing raw event")?;
    assert_eq!(raw_text, "bonjour Zorca");
    let final_event = events
        .iter()
        .find_map(|ev| match ev {
            ServerEvent::Final { text, status, .. } => Some((text.as_str(), *status)),
            _ => None,
        })
        .context("missing final event")?;
    assert_eq!(final_event, ("bonjour Zorca.", CorrectionStatus::Ok));
    Ok(())
}

#[tokio::test]
async fn cli_rejects_malformed_args_and_surfaces_server_errors_and_typed_health() -> Result<()> {
    let wav = TempWav::create("error", WAV_SAMPLES)?;
    let wav_str = wav.path().to_str().context("non-utf8 temp wav path")?;

    let bad = lexis_cli::parse_open_request(&["lexis-cli", "--wav", wav_str, "--replacement", "x"]);
    assert!(
        bad.is_err_and(|err| err.to_string().contains("HEARD=WRITTEN")),
        "expected HEARD=WRITTEN validation error"
    );

    let request = lexis_cli::parse_open_request(&["lexis-cli", "--wav", wav_str])?;
    let (health, replay_err) = with_server("unused", true, async |addr| {
        let health = fetch_health(addr).await?;
        let url = format!("ws://{addr}/v1/dictation");
        let err = lexis_cli::replay_wav_events(&url, &request, wav.path())
            .await
            .expect_err("expected ASR failure");
        Ok((health, err))
    })
    .await?;

    assert_eq!(
        health,
        HealthResponse {
            ready: true,
            busy: false,
            language: "fr".to_owned(),
            language_pack: Some(LanguagePackInfo {
                code: "fr".to_owned(),
                version: PACK_VERSION,
                source: PackSource::Builtin,
            }),
            proofreader: true,
            progressive: true,
            profile_count: 0,
            load_ms: 12,
        }
    );
    assert!(
        replay_err.to_string().contains("Transcription failed"),
        "{replay_err:#}"
    );
    Ok(())
}
