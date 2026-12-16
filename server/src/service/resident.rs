//! Synchronous model ownership and dictation on the model owner thread.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read as _},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, Result};
use lexis_engine::Cohere;
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{Command, Job, ServerConfig, event_json};
use crate::{
    config::Config,
    diagnostics::Tracer,
    language::{LanguagePack, PACK_VERSION},
    progressive::{
        DictationSession, ProofreadBackend, SessionError, SessionEvent, SessionResources,
        SystemClock,
    },
    prompts::{TranscriptionMode, WritingProfile, load_profiles},
    proofread::ProofreadModel,
    speech::{LoadControl, SpeechModel},
    streaming::{SegmentRecognizer, StreamError},
};

type Profiles = BTreeMap<WritingProfile, Vec<String>>;

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "lowercase")]
enum PackSource {
    Builtin,
    External,
}

#[derive(Clone, Serialize)]
struct PackStatus {
    code: String,
    version: u8,
    source: PackSource,
}

/// What `/health` reports once every model is loaded.
#[derive(Clone, Serialize)]
struct Status {
    language: String,
    language_pack: Option<PackStatus>,
    proofreader: bool,
    progressive: bool,
    profile_count: usize,
    adapter_sha256: Option<String>,
    load_ms: u64,
}

pub(super) struct Resident {
    speech: SpeechModel<Cohere>,
    pack: Option<Arc<LanguagePack>>,
    corrector: Option<Arc<dyn ProofreadBackend>>,
    profiles: Profiles,
    config: Config,
    status: Status,
}

/// Whether any session of this server can be proofread before its end.
fn progressive_available(proofreader: bool, pack: Option<&LanguagePack>, config: &Config) -> bool {
    proofreader
        && pack.is_some_and(LanguagePack::progressive)
        && (config.modes.clean.progressive || config.modes.verbatim.progressive)
}

fn check_startup(cancelled: &AtomicBool, deadline: Instant) -> Result<()> {
    anyhow::ensure!(!cancelled.load(Ordering::Acquire), "startup cancelled");
    anyhow::ensure!(Instant::now() < deadline, "startup timed out");
    Ok(())
}

fn adapter_hash(path: &Path, cancelled: &AtomicBool, deadline: Instant) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        check_startup(cancelled, deadline)?;
        match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => hash.update(&buffer[..read]),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(format!("{:x}", hash.finalize()))
}

impl Resident {
    pub(super) fn load(
        server: ServerConfig,
        cancelled: &Arc<AtomicBool>,
        deadline: Instant,
    ) -> Result<Self> {
        let ServerConfig {
            model,
            mmproj,
            adapter,
            proofreader,
            profiles,
            language,
            language_pack,
            config,
        } = server;
        check_startup(cancelled, deadline)?;
        config.validate()?;
        let pack = crate::language::resolve(&language, language_pack.as_deref())
            .context("resolve writing resources")?;
        check_startup(cancelled, deadline)?;
        let profiles = profiles
            .as_deref()
            .map(load_profiles)
            .transpose()
            .context("load writing profiles")?
            .unwrap_or_default();
        check_startup(cancelled, deadline)?;
        let start = Instant::now();
        let corrector = proofreader
            .as_deref()
            .map(|path| {
                let resources = pack
                    .as_ref()
                    .context("proofreading requires a language pack matching --language")?;
                ProofreadModel::load(
                    path,
                    Arc::clone(resources),
                    &config.proofreading,
                    Some(Arc::clone(cancelled)),
                    Some(deadline),
                )
                .map_err(anyhow::Error::from)
            })
            .transpose()
            .context("load and warm up the proofreader")?
            .map(|engine| Arc::new(engine) as Arc<dyn ProofreadBackend>);
        check_startup(cancelled, deadline)?;
        let speech = SpeechModel::load(
            &model,
            &mmproj,
            adapter.as_deref(),
            &language,
            pack.clone(),
            &config,
            LoadControl {
                cancelled: Some(cancelled.as_ref()),
                deadline: Some(deadline),
            },
        )
        .context("load and warm up the speech model")?;
        check_startup(cancelled, deadline)?;
        let adapter_sha256 = adapter
            .as_deref()
            .map(|path| adapter_hash(path, cancelled, deadline))
            .transpose()
            .context("hash the speech adapter")?;
        let status = Status {
            language,
            language_pack: pack.as_deref().map(|resources| PackStatus {
                code: resources.code().to_owned(),
                version: PACK_VERSION,
                source: if language_pack.is_some() {
                    PackSource::External
                } else {
                    PackSource::Builtin
                },
            }),
            proofreader: corrector.is_some(),
            progressive: progressive_available(corrector.is_some(), pack.as_deref(), &config),
            profile_count: profiles.len(),
            adapter_sha256,
            load_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
        };
        Ok(Self {
            speech,
            pack,
            corrector,
            profiles,
            config,
            status,
        })
    }

    pub(super) fn status(&self) -> Result<Value> {
        Ok(serde_json::to_value(&self.status)?)
    }

    pub(super) fn handle(&mut self, job: Job) -> Result<()> {
        let stop = Arc::clone(&job.stop);
        run_session(
            job,
            &self.profiles,
            self.pack.clone(),
            self.corrector.clone(),
            &self.config,
            self.speech.decoder_factory(&stop.cancelled),
        )
    }
}

// Keep the event sender alive until the session has released its model
// borrow and joined any background proofreader. The transport waits for
// channel closure before acknowledging a cancellation.
pub(super) fn run_session<R: SegmentRecognizer>(
    job: Job,
    profiles: &Profiles,
    pack: Option<Arc<LanguagePack>>,
    corrector: Option<Arc<dyn ProofreadBackend>>,
    config: &Config,
    make_decoder: impl FnMut(TranscriptionMode, WritingProfile, &[String]) -> Result<R, SessionError>,
) -> Result<()> {
    let Job {
        open,
        mut input,
        events,
        stop,
    } = job;
    if stop.is_cancelled() || events.is_closed() {
        stop.cancel();
        return Ok(());
    }
    let request = open.into_config(&config.preview);
    let id = request.id.clone();
    let send = |value| {
        if !stop.is_cancelled() && events.try_send(value).is_err() {
            // A full queue is fatal for this dictation. The transport reports
            // the failure without waiting for space on that same queue.
            stop.cancel();
        }
    };
    let emit = |event: SessionEvent| {
        if let Some(value) = event_json(event) {
            send(value);
        }
    };
    let result = DictationSession::open(
        request,
        SessionResources {
            pack,
            profiles,
            corrector,
            clock: Arc::new(SystemClock::new()),
            tracer: Arc::new(Tracer::from_env()),
            config,
        },
        make_decoder,
        emit,
    )
    .and_then(|mut session| {
        stop.attach(session.window().map(|window| window.cancel_gate()));
        while !stop.is_cancelled() {
            let Some(command) = input.blocking_recv() else {
                stop.cancel();
                break;
            };
            if stop.is_cancelled() {
                break;
            }
            match command {
                Command::Audio(pcm) => {
                    // Pending audio and a pending Finish both suppress previews.
                    session.push_audio_chunk(&pcm, input.is_empty(), None, emit)?;
                }
                Command::Finish => return session.finish(None, emit),
            }
        }
        session.cancel(|_| {})
    });
    if let Err(error) = result {
        send(json!({
            "kind": "error",
            "id": id,
            "message": session_message(&error),
        }));
    }
    Ok(())
}

// Never expose a prompt, transcript, path or backend diagnostic on the wire.
fn session_message(error: &SessionError) -> &'static str {
    match error {
        SessionError::InvalidVocabulary => "Invalid session vocabulary",
        SessionError::InvalidReplacements(_) => "Invalid session replacements",
        SessionError::InvalidPreviewInterval => "Preview intervals must be positive integers",
        SessionError::CorrectionNotLoaded => "Correction requested but no proofreader is loaded",
        SessionError::ContextTooLong(_) => "Writing context exceeds available decoder positions",
        SessionError::Prompt(_) => "Invalid writing context",
        SessionError::Stream(StreamError::UnpairedTrailingByte) => {
            "Unpaired byte at end of PCM16 stream"
        }
        SessionError::Stream(_) => "Transcription failed",
        SessionError::ThreadSpawn(_) | SessionError::WorkerPanicked => "Proofreading failed",
        SessionError::Terminated => "Session terminated",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        protocol::Open,
        streaming::{DecodedSegment, FRAME_BYTES},
    };
    use tokio::sync::mpsc;

    struct Decoder;

    impl SegmentRecognizer for Decoder {
        fn decode(
            &mut self,
            pcm: &[u8],
            final_decode: bool,
        ) -> Result<DecodedSegment, StreamError> {
            assert!(final_decode, "queued packets must suppress previews");
            Ok(DecodedSegment::normal(pcm.len().to_string()))
        }
    }

    fn queued(capacity: usize) -> Result<(Job, mpsc::Receiver<Value>)> {
        let open = Open::parse(r#"{"op":"open","id":"a","first_preview_ms":20,"preview_ms":20}"#)
            .map_err(anyhow::Error::msg)?;
        let (sender, input) = mpsc::channel(3);
        for size in [2 * FRAME_BYTES, FRAME_BYTES] {
            sender
                .try_send(Command::Audio(vec![1; size].into()))
                .map_err(|_| anyhow::anyhow!("could not queue audio"))?;
        }
        sender
            .try_send(Command::Finish)
            .map_err(|_| anyhow::anyhow!("could not queue finish"))?;
        let (events, rx) = mpsc::channel(capacity);
        Ok((
            Job {
                open,
                input,
                events,
                stop: Arc::default(),
            },
            rx,
        ))
    }

    #[test]
    fn the_status_names_roles_and_never_a_model_or_a_path() -> Result<()> {
        let status = Status {
            language: "xx".into(),
            language_pack: Some(PackStatus {
                code: "xx".into(),
                version: PACK_VERSION,
                source: PackSource::External,
            }),
            proofreader: true,
            progressive: false,
            profile_count: 2,
            adapter_sha256: None,
            load_ms: 1500,
        };
        assert_eq!(
            serde_json::to_value(&status)?,
            json!({
                "language": "xx",
                "language_pack": {"code": "xx", "version": 1, "source": "external"},
                "proofreader": true,
                "progressive": false,
                "profile_count": 2,
                "adapter_sha256": null,
                "load_ms": 1500,
            })
        );
        Ok(())
    }

    #[test]
    fn progressive_proofreading_needs_a_proofreader_a_pack_and_a_mode() -> Result<()> {
        let pack = |progressive: bool| -> Result<LanguagePack> {
            let mut data = crate::language::test_pack();
            data["progressive"] = progressive.into();
            Ok(LanguagePack::parse(data.to_string().as_bytes())?)
        };
        let (on, off) = (pack(true)?, pack(false)?);
        let config = Config::default();
        assert!(progressive_available(true, Some(&on), &config));
        assert!(!progressive_available(false, Some(&on), &config));
        assert!(!progressive_available(true, Some(&off), &config));
        assert!(!progressive_available(true, None, &config));
        let mut disabled = Config::default();
        disabled.modes.clean.progressive = false;
        assert!(!progressive_available(true, Some(&on), &disabled));
        disabled.modes.verbatim.progressive = true;
        assert!(progressive_available(true, Some(&on), &disabled));
        Ok(())
    }

    #[test]
    fn queued_finish_commits_all_packets_without_previewing() -> Result<()> {
        let (job, mut rx) = queued(8)?;
        run_session(
            job,
            &Profiles::new(),
            None,
            None,
            &Config::default(),
            |_, _, _| Ok(Decoder),
        )?;
        let events: Vec<_> = std::iter::from_fn(|| rx.blocking_recv()).collect();
        let kinds: Vec<_> = events.iter().map(|event| &event["kind"]).collect();
        assert_eq!(kinds, ["opened", "commit", "raw", "final", "end"]);
        assert_eq!(events[2]["text"], (3 * FRAME_BYTES).to_string());
        assert_eq!(events[4]["end"], 3 * FRAME_BYTES / 2);
        Ok(())
    }

    #[test]
    fn cancellation_and_saturation_stop_delivery_without_blocking() -> Result<()> {
        for cancelled in [false, true] {
            let (job, mut rx) = queued(1)?;
            let stop = Arc::clone(&job.stop);
            if cancelled {
                stop.cancel();
            }
            run_session(
                job,
                &Profiles::new(),
                None,
                None,
                &Config::default(),
                |_, _, _| Ok(Decoder),
            )?;
            assert!(stop.is_cancelled());
            if !cancelled {
                let event = rx.blocking_recv().context("missing open")?;
                assert_eq!(event["kind"], "opened");
            }
            assert!(rx.blocking_recv().is_none());
        }
        Ok(())
    }

    #[test]
    fn opening_errors_are_session_scoped_and_redacted() -> Result<()> {
        let (job, mut rx) = queued(1)?;
        run_session(
            job,
            &Profiles::new(),
            None,
            None,
            &Config::default(),
            |_, _, _| Err::<Decoder, _>(StreamError::Decode("sensitive diagnostic".into()).into()),
        )?;
        assert_eq!(
            rx.blocking_recv(),
            Some(json!({"kind": "error", "id": "a", "message": "Transcription failed"}))
        );
        assert!(rx.blocking_recv().is_none());
        Ok(())
    }
}
