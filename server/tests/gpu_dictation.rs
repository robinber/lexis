//! Dictation through both resident models and the session state machine.
#![forbid(unsafe_code)]

use lexis_engine::Cohere;
use lexis_server::{
    config::Config,
    diagnostics::Tracer,
    language::{self, LanguagePack},
    literals::{extract_literals, preserves_literals},
    progressive::{
        CorrectionContext, CorrectionStatus, CorrectionWindow, DictationSession, ProofreadBackend,
        ProofreadError, SessionConfig, SessionError, SessionEvent, SessionResources, SystemClock,
    },
    prompts::WritingProfile,
    proofread::ProofreadModel,
    speech::{LoadControl, SpeechBackend, SpeechModel},
    streaming::{Policy, RATE, RetryDecoder, UpdateKind},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    env,
    error::Error,
    fs,
    path::PathBuf,
    sync::{Arc, atomic::AtomicBool, mpsc},
    time::Duration,
};

// Two complete frame boundaries in the prepared replay of clip 0.
// Feed the same utterance repeatedly without sleeping or timing the GPU.
const PREVIEW_MS: u32 = 2640;
const SEGMENT_MS: u32 = 3120;
const PREVIEW: usize = RATE * PREVIEW_MS as usize / 1000;
const SEGMENT: usize = RATE * SEGMENT_MS as usize / 1000;
const REPEATS: usize = 10;
const ID: &str = "reused-id";

#[derive(Deserialize)]
struct Fixture {
    case: String,
    #[serde(default)]
    terms: Vec<String>,
    generated_term_prefix: Option<String>,
}

#[derive(Deserialize)]
struct Fixtures {
    tokenization_cases: Vec<Fixture>,
}

impl Fixtures {
    fn get(&self, name: &str) -> Result<&Fixture, Box<dyn Error>> {
        self.tokenization_cases
            .iter()
            .find(|f| f.case == name)
            .ok_or_else(|| format!("missing fixture {name}").into())
    }
}

type Session<'a> = DictationSession<RetryDecoder<SpeechBackend<'a>>>;

// Cut every segment at SEGMENT_MS, whatever the audio contains.
fn tuning() -> Config {
    let mut config = Config::default();
    config.segmentation.policy = Policy::Fixed;
    config.segmentation.min_ms = config.modes.clean.quiet_ms;
    config.segmentation.max_ms = SEGMENT_MS;
    config
}

struct Shared<'a> {
    pack: &'a Arc<LanguagePack>,
    tuning: &'a Config,
}

fn open<'a>(
    model: &'a mut SpeechModel<Cohere>,
    stop: &'a AtomicBool,
    terms: &[String],
    additions: &[String],
    proofreader: Arc<dyn ProofreadBackend>,
    shared: &Shared<'_>,
    events: &mut Vec<SessionEvent>,
) -> Result<Session<'a>, SessionError> {
    let mut config = SessionConfig::new(ID);
    config.correction = true;
    config.dictionary = terms.to_vec();
    config.preview_ms = PREVIEW_MS;
    let profiles = BTreeMap::from([(config.profile, additions.to_vec())]);
    let mut factory = model.decoder_factory(stop);
    let mut sizes = Vec::new();
    let session = DictationSession::open(
        config,
        SessionResources {
            pack: Some(Arc::clone(shared.pack)),
            profiles: &profiles,
            corrector: Some(proofreader),
            clock: Arc::new(SystemClock::new()),
            tracer: Arc::new(Tracer::disabled()),
            config: shared.tuning,
        },
        |mode, profile, dictionary| {
            sizes.push(dictionary.len());
            factory(mode, profile, dictionary)
        },
        |event| events.push(event),
    )?;
    if !additions.is_empty() {
        assert_eq!(sizes, [terms.len() + additions.len(), terms.len()]);
    }
    assert!(session.effective_terms() == terms);
    assert!(matches!(events.as_slice(), [SessionEvent::Opened {
        id, dictionary_size, profile_terms_added: 0, correction_ready: true, ..
    }] if id == ID && *dictionary_size == terms.len()));
    Ok(session)
}

// Complete a real early correction, then hold the reply until cancellation.
// This exercises the race at delivery without depending on inference speed.
struct HoldReply {
    native: Arc<ProofreadModel>,
    ready: mpsc::SyncSender<CorrectionStatus>,
}

impl ProofreadBackend for HoldReply {
    fn apply(
        &self,
        raw: &str,
        terms: &[String],
        profile: WritingProfile,
        ctx: &CorrectionContext<'_>,
    ) -> Result<(String, CorrectionStatus), ProofreadError> {
        if ctx.deadline().is_some() {
            return Err(ProofreadError::new("expected an early job"));
        }
        let result = self.native.apply(raw, terms, profile, ctx);
        let status = result
            .as_ref()
            .map_or(CorrectionStatus::Unavailable, |(_, status)| *status);
        self.ready
            .send(status)
            .map_err(|_| ProofreadError::new("receiver closed"))?;
        if !ctx.wait_cancelled(Duration::from_secs(30)) {
            return Err(ProofreadError::new("missing cancellation"));
        }
        result
    }
}

#[test]
#[ignore = "requires a GPU, both models and the prepared replay"]
fn dictation_with_both_models() -> Result<(), Box<dyn Error>> {
    let models = PathBuf::from(env::var("LEXIS_MODEL_DIR")?);
    let replay = PathBuf::from(env::var("LEXIS_REPLAY")?);
    let proofreader = PathBuf::from(env::var("LEXIS_PROOFREADER")?);
    let tuning = tuning();
    let pack = language::builtin("fr")?.ok_or("missing French pack")?;
    let shared = Shared {
        pack: &pack,
        tuning: &tuning,
    };
    let fixtures: Fixtures = serde_json::from_str(include_str!("fixtures/cohere_fr.json"))?;
    let terms = &fixtures.get("clean_codex_pilot5")?.terms;
    let commands = &fixtures.get("clean_codex_pilot6_slash")?.terms;
    let command = commands
        .last()
        .filter(|term| term.starts_with('/'))
        .ok_or("missing slash command")?;
    let stem = fixtures
        .get("clean_codex_too_long")?
        .generated_term_prefix
        .as_deref()
        .ok_or("missing term prefix")?;
    // Stay below the dictionary count and per-term byte limits while exceeding
    // the decoder's token budget, so this must exercise the model's own check.
    let oversized: Vec<_> = (0..256)
        .map(|i| format!("{}{i:03}", stem.repeat(5)))
        .collect();
    let clip = fs::read(replay.join("0.pcm"))?;
    let (preview, tail) = clip
        .get(..2 * SEGMENT)
        .ok_or("short replay")?
        .split_at(2 * PREVIEW);
    let oracle: serde_json::Value = serde_json::from_slice(&fs::read(replay.join("cohere.json"))?)?;
    let expected = oracle
        .pointer("/clips/0/steps")
        .and_then(|v| v.as_array())
        .and_then(|steps| steps.iter().find(|step| step["samples"] == SEGMENT))
        .and_then(|step| step["gguf_text_sha256"].as_str())
        .ok_or("missing fixed-boundary oracle")?;

    let mut model = SpeechModel::load(
        &models.join("cohere-decoder-bf16.gguf"),
        &models.join("cohere-mmproj-bf16.gguf"),
        Some(&models.join("prior-adapter.gguf")),
        "fr",
        Some(Arc::clone(&pack)),
        &tuning,
        LoadControl::default(),
    )?;
    let native = Arc::new(ProofreadModel::load(
        &proofreader,
        Arc::clone(&pack),
        &tuning.proofreading,
        None,
        None,
    )?);
    let stop = AtomicBool::new(false);
    let mut events = Vec::new();
    assert!(matches!(
        open(
            &mut model,
            &stop,
            &oversized,
            &[],
            native.clone(),
            &shared,
            &mut events
        ),
        Err(SessionError::ContextTooLong(_))
    ));
    assert!(events.is_empty());

    // The oversized profile falls back to the caller's original dictionary.
    let mut session = open(
        &mut model,
        &stop,
        terms,
        &oversized,
        native.clone(),
        &shared,
        &mut events,
    )?;
    for _ in 0..REPEATS {
        session.push_audio_chunk(preview, true, None, |e| events.push(e))?;
        session.push_audio_chunk(tail, false, None, |e| events.push(e))?;
    }
    session.finish(None, |e| events.push(e))?;
    drop(session);
    let commits: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            SessionEvent::Update { update, .. } if update.kind == UpdateKind::Commit => {
                Some(&update.text)
            }
            _ => None,
        })
        .collect();
    assert_eq!(commits.len(), REPEATS);
    assert!(
        commits
            .iter()
            .all(|text| format!("{:x}", Sha256::digest(text.as_bytes())) == expected)
    );
    let [
        ..,
        SessionEvent::Raw {
            text: raw,
            needs_review: false,
            ..
        },
        SessionEvent::Final {
            text,
            status: CorrectionStatus::Ok,
            early_jobs,
            progressive: Some(_),
            ..
        },
        SessionEvent::End { end, .. },
    ] = events.as_slice()
    else {
        return Err("long replay did not produce a proofread transcript".into());
    };
    assert_eq!(*end, SEGMENT * REPEATS);
    assert!(*early_jobs > 0);
    assert!(!text.is_empty());
    assert!(
        commits
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(" ")
            == *raw
    );
    eprintln!("Long replay: {REPEATS} commits, {early_jobs} early corrections, {end} samples");

    // With the real proofreader, both successful corrections and
    // protected-value fallbacks must retain the command and number in order.
    let input = format!("{} {command} 42", commits[0]);
    assert!(extract_literals(&input).ends_with(&[command.as_str(), "42"]));
    let window = CorrectionWindow::with_system_clock(native.clone());
    window.release();
    let (output, status) = window.apply_checked(None, &input, commands, WritingProfile::Codex)?;
    assert!(matches!(
        status,
        CorrectionStatus::Ok | CorrectionStatus::ProtectedValue
    ));
    assert!(preserves_literals(&input, &output));
    drop(window);

    for disconnect in [false, true] {
        events.clear();
        let (ready, rx) = mpsc::sync_channel(1);
        let held = Arc::new(HoldReply {
            native: native.clone(),
            ready,
        });
        let mut aborted = open(&mut model, &stop, terms, &[], held, &shared, &mut events)?;
        aborted.push_audio_chunk(preview, true, None, |e| events.push(e))?;
        aborted.push_audio_chunk(tail, false, None, |e| events.push(e))?;
        aborted.push_audio_chunk(preview, true, None, |e| events.push(e))?;
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(45))?,
            CorrectionStatus::Ok
        );
        if disconnect {
            // No explicit cancel or finish arrives when the client disappears.
            drop(aborted);
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, SessionEvent::EndCancelled { .. }))
            );
        } else {
            aborted.cancel(|e| events.push(e))?;
            let count = events.len();
            aborted.finish(None, |e| events.push(e))?;
            drop(aborted);
            assert_eq!(events.len(), count);
            assert!(matches!(events.last(), Some(SessionEvent::EndCancelled { id }) if id == ID));
        }
        assert!(!events.iter().any(|e| matches!(
            e,
            SessionEvent::Raw { .. } | SessionEvent::Final { .. } | SessionEvent::End { .. }
        )));

        // Same resident models and ID. A new dictionary must be visible to ASR
        // and a late correction from the cancelled session must never surface.
        events.clear();
        let mut next = open(
            &mut model,
            &stop,
            commands,
            &[],
            native.clone(),
            &shared,
            &mut events,
        )?;
        next.push_audio_chunk(&fs::read(replay.join("7.pcm"))?, false, None, |e| {
            events.push(e)
        })?;
        next.finish(None, |e| events.push(e))?;
        assert!(matches!(events.as_slice(), [
            SessionEvent::Opened { .. },
            SessionEvent::Update { update, .. },
            SessionEvent::Raw { text: raw, needs_review: false, .. },
            SessionEvent::Final { text, status: CorrectionStatus::Ok, early_jobs: 0, .. },
            SessionEvent::End { id, .. },
        ] if id == ID && update.kind == UpdateKind::Commit && &update.text == command
            && raw == command && text == command));
    }
    Ok(())
}
