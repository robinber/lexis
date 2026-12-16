//! Synchronous model ownership and dictation on the native worker thread.

use super::{Command, Job, event_json};
use crate::{
    diagnostics::Tracer,
    language::LanguagePack,
    progressive::{
        DictationSession, ProofreadBackend, SessionError, SessionEvent, SessionResources,
        SystemClock,
    },
    prompts::{TranscriptionMode, WritingProfile},
    streaming::{SegmentRecognizer, Segmenter, StreamError},
};
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::Arc};
#[cfg(feature = "native-gpu")]
use {
    super::NativeConfig,
    crate::{
        native_asr::{LoadControl, SpeechModel},
        native_proofread::NativeProofreader,
        prompts::load_profiles,
        streaming::CLEAN_QUIET_MS,
    },
    sha2::{Digest, Sha256},
    std::{
        fs::File,
        io::{self, Read as _},
        path::Path,
        sync::atomic::{AtomicBool, Ordering},
        time::Instant,
    },
};

type Profiles = BTreeMap<WritingProfile, Vec<String>>;

#[cfg(feature = "native-gpu")]
pub(super) struct Resident {
    speech: SpeechModel,
    pack: Option<Arc<LanguagePack>>,
    corrector: Option<Arc<dyn ProofreadBackend>>,
    profiles: Profiles,
    ready: Value,
}

#[cfg(feature = "native-gpu")]
fn check_startup(cancelled: &AtomicBool, deadline: Instant) -> Result<()> {
    anyhow::ensure!(!cancelled.load(Ordering::Acquire), "startup cancelled");
    anyhow::ensure!(Instant::now() < deadline, "startup timed out");
    Ok(())
}

#[cfg(feature = "native-gpu")]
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

#[cfg(feature = "native-gpu")]
impl Resident {
    pub(super) fn load(
        config: NativeConfig,
        external: Option<&Path>,
        cancelled: &Arc<AtomicBool>,
        deadline: Instant,
    ) -> Result<Self> {
        check_startup(cancelled, deadline)?;
        let pack = crate::language::resolve(&config.language, external)
            .context("resolve writing resources")?;
        check_startup(cancelled, deadline)?;
        let profiles = config
            .profiles
            .as_deref()
            .map(load_profiles)
            .transpose()
            .context("load writing profiles")?
            .unwrap_or_default();
        check_startup(cancelled, deadline)?;
        let start = Instant::now();
        let corrector = config
            .qwen
            .as_deref()
            .map(|path| {
                let resources = pack
                    .as_ref()
                    .context("Qwen requires a language pack matching --language")?;
                NativeProofreader::load_with_pack(
                    path,
                    Arc::clone(resources),
                    Some(Arc::clone(cancelled)),
                    Some(deadline),
                )
                .map_err(anyhow::Error::from)
            })
            .transpose()
            .context("load and warm up Qwen")?
            .map(|engine| Arc::new(engine) as Arc<dyn ProofreadBackend>);
        check_startup(cancelled, deadline)?;
        let speech = SpeechModel::load_with_pack(
            &config.model,
            &config.mmproj,
            config.adapter.as_deref(),
            &config.language,
            pack.clone(),
            LoadControl {
                cancelled: Some(cancelled.as_ref()),
                deadline: Some(deadline),
            },
        )
        .context("load and warm up Cohere")?;
        check_startup(cancelled, deadline)?;
        let adapter = config
            .adapter
            .as_deref()
            .map(|path| adapter_hash(path, cancelled, deadline))
            .transpose()
            .context("hash Cohere adapter")?;
        // cuda_graph denotes the Python decoder's explicit graph capture,
        // independent of any internal CUDA optimizations in llama.cpp.
        let progressive =
            corrector.is_some() && pack.as_deref().is_some_and(LanguagePack::progressive);
        let ready = json!({
            "kind": "ready",
            "protocol": 1,
            "language": config.language,
            "language_pack": pack.as_deref().map(|resources| json!({
                "code": resources.code(),
                "version": crate::language::PACK_VERSION,
                "source": if external.is_some() { "external" } else { "builtin" },
            })),
            "backend": "native",
            "cuda_graph": false,
            "qwen": corrector.is_some(),
            "verify_preview": true,
            "progressive": progressive,
            "lookahead": progressive,
            "clean_pause_ms": CLEAN_QUIET_MS,
            "profile_count": profiles.len(),
            "adapter_sha256": adapter,
            "load_ms": (start.elapsed().as_secs_f64() * 1000.0).round_ties_even() as u64,
        });
        Ok(Self {
            speech,
            pack,
            corrector,
            profiles,
            ready,
        })
    }

    pub(super) fn status(&self) -> Value {
        self.ready.clone()
    }

    pub(super) fn handle(&mut self, job: Job) -> Result<()> {
        let stop = Arc::clone(&job.stop);
        run_session(
            job,
            &self.profiles,
            self.pack.clone(),
            self.corrector.clone(),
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
    let config = open.into_config();
    let id = config.id.clone();
    let send = |value| {
        if !stop.is_cancelled() && events.try_send(value).is_err() {
            // A full queue is fatal for this dictation. The transport reports
            // the failure without waiting for space on that same queue.
            stop.cancel();
        }
    };
    let emit = |event| {
        if !matches!(event, SessionEvent::EndCancelled { .. }) {
            send(event_json(event));
        }
    };
    let result = DictationSession::open_with(
        config,
        SessionResources {
            pack,
            profiles,
            corrector,
            clock: Arc::new(SystemClock::new()),
            tracer: Arc::new(Tracer::from_env()),
        },
        make_decoder,
        None,
        None::<fn(u32) -> Result<Segmenter, StreamError>>,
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
        SessionError::InvalidPreviewInterval => "Preview intervals must be positive integers",
        SessionError::CorrectionNotLoaded => "Correction requested but Qwen is not loaded",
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
    fn queued_finish_commits_all_packets_without_previewing() -> Result<()> {
        let (job, mut rx) = queued(8)?;
        run_session(job, &Profiles::new(), None, None, |_, _, _| Ok(Decoder))?;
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
            run_session(job, &Profiles::new(), None, None, |_, _, _| Ok(Decoder))?;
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
        run_session(job, &Profiles::new(), None, None, |_, _, _| {
            Err::<Decoder, _>(StreamError::Decode("sensitive diagnostic".into()).into())
        })?;
        assert_eq!(
            rx.blocking_recv(),
            Some(json!({"kind": "error", "id": "a", "message": "Transcription failed"}))
        );
        assert!(rx.blocking_recv().is_none());
        Ok(())
    }
}
