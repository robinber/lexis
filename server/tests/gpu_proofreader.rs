//! Replay recorded proofreading requests on the GPU, with and without drafts.
#![forbid(unsafe_code)]

use lexis_engine::{
    ChatModel, ChatOptions, Control, EngineError, ProofreadEngine, ProofreadRequest,
};
use lexis_server::{
    config::Proofreading,
    language::{self, LanguagePack},
    progressive::{CorrectionStatus, validate_correction_output},
    prompts::{WritingProfile, correction_input, load_profiles, with_profile},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    env,
    error::Error,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

#[derive(Deserialize)]
struct Case {
    user: String,
    raw: String,
    profile: WritingProfile,
    terms: Vec<String>,
    expected: String,
}

#[derive(Deserialize)]
struct Replay {
    system: String,
    cases: Vec<Case>,
}

fn load(
    model: &Path,
    settings: &Proofreading,
    speculative: bool,
) -> Result<ChatModel, EngineError> {
    ChatModel::load(
        model,
        ChatOptions {
            architecture: &settings.architecture,
            context_tokens: settings.context_tokens,
            speculative,
        },
    )
}

fn french() -> Result<std::sync::Arc<LanguagePack>, Box<dyn Error>> {
    Ok(language::builtin("fr")?.ok_or("missing French pack")?)
}

#[test]
#[ignore = "requires a GPU and the proofreading model"]
fn a_long_prefill_keeps_a_duration_unchanged() -> Result<(), Box<dyn Error>> {
    #[derive(Deserialize)]
    struct Terms {
        baseline: Vec<String>,
        cases: Vec<serde_json::Value>,
    }

    // The fourteenth proofreading block matches the link fixture verbatim.
    // Read at runtime so an isolated test image can mount the same resources.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or("missing workspace root")?;
    let cases = root.join("server/tests/fixtures/terms_fr.json");
    let fixtures: Terms = serde_json::from_slice(&fs::read(cases)?)?;
    let raw = fixtures
        .cases
        .iter()
        .find(|row| row[0] == "link")
        .and_then(|row| row[3].as_str())
        .ok_or("missing link fixture")?;
    let settings = Proofreading::default();
    let pack = french()?;
    let profile = WritingProfile::Codex;
    let profiles = load_profiles(&root.join("examples/profiles.json"))?;
    let terms = with_profile(
        &fixtures.baseline,
        profiles.get(&profile).ok_or("missing profile")?,
    )?;
    assert_eq!(fixtures.baseline.len(), 23);
    assert_eq!(terms.len(), 24);
    let user = correction_input(&pack, profile, &terms, raw)?;
    let request = ProofreadRequest {
        system: pack.correction_prompt(),
        user: &user.text,
        context_len: user.context_len,
        draft: raw,
        max_tokens: settings.budget.output_tokens(raw),
    };
    assert_eq!(request.max_tokens, settings.budget.min);
    let model = PathBuf::from(env::var("LEXIS_PROOFREADER")?);
    for speculative in [false, true] {
        let mut engine = load(&model, &settings, speculative)?;
        let out = engine.proofread(request, Control::default())?;
        assert!(
            out.eos,
            "truncated duration block, speculation={speculative}"
        );
        let (text, status) = validate_correction_output(raw, &out.text, true);
        assert_eq!(status, CorrectionStatus::Ok, "speculation={speculative}");
        assert!(
            text == raw,
            "duration block changed, speculation={speculative}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a GPU, the proofreading model and the prepared replay"]
fn recorded_requests_replay_identically() -> Result<(), Box<dyn Error>> {
    let path = PathBuf::from(env::var("LEXIS_PROOFREADER")?);
    let dir = PathBuf::from(env::var("LEXIS_REPLAY")?);
    let replay: Replay = serde_json::from_slice(&fs::read(dir.join("qwen.json"))?)?;
    assert_eq!(replay.cases.len(), 10);
    let settings = Proofreading::default();
    let pack = french()?;
    let system = pack.correction_prompt();
    assert!(system == replay.system, "system prompt differs");
    let first = replay.cases.first().ok_or("missing first case")?;
    let first_input = correction_input(&pack, first.profile, &first.terms, &first.raw)?;
    let request = ProofreadRequest {
        system,
        user: &first.user,
        context_len: first_input.context_len,
        draft: &first.raw,
        max_tokens: settings.budget.output_tokens(&first.raw),
    };
    let control = Control::default();
    let mut engine = load(&path, &settings, false)?;
    for speculative in [false, true] {
        if speculative {
            drop(engine);
            engine = load(&path, &settings, true)?;
        }
        let _warm = engine.proofread(request, control)?;
        let mut accepted = 0;
        let mut drafted = 0;
        let mut rollbacks = 0;
        let mut matches = 0;
        let mut latency = Vec::new();
        for (index, case) in replay.cases.iter().enumerate() {
            let input = correction_input(&pack, case.profile, &case.terms, &case.raw)?;
            assert!(input.text == case.user, "prompt differs at case {index}");
            let req = ProofreadRequest {
                system,
                user: &input.text,
                context_len: input.context_len,
                draft: &case.raw,
                max_tokens: settings.budget.output_tokens(&case.raw),
            };
            let start = Instant::now();
            let out = engine.proofread(req, control)?;
            latency.push(start.elapsed().as_micros());
            assert!(out.eos, "truncated case {index}");
            let (text, status) = validate_correction_output(&case.raw, &out.text, true);
            assert_eq!(status, CorrectionStatus::Ok, "rejected case {index}");
            let digest = format!("{:x}", Sha256::digest(text.as_bytes()));
            if digest == case.expected {
                matches += 1;
            } else {
                eprintln!(
                    "Mismatch at case {index} (eos={}, output_tokens={}, drafted={}, accepted={}, rollbacks={}, sha256={digest})",
                    out.eos, out.output_tokens, out.drafted, out.accepted, out.rollbacks
                );
            }
            accepted += out.accepted;
            drafted += out.drafted;
            rollbacks += out.rollbacks;
        }
        eprintln!(
            "Matches {matches}/10, speculation={speculative}, accepted={accepted}/{drafted}, rollbacks={rollbacks}, latency_us={latency:?}"
        );
        if speculative {
            assert!(drafted > accepted && accepted > 0 && rollbacks > 0);
        } else {
            assert_eq!((drafted, accepted, rollbacks), (0, 0, 0));
        }
        assert_eq!(matches, 10);
    }
    let baseline = engine.proofread(request, control)?;
    let expired = Control {
        deadline: Some(Instant::now()),
        ..control
    };
    assert_eq!(
        engine.proofread(request, expired),
        Err(EngineError::DeadlineExceeded)
    );
    let limited = engine.proofread(
        ProofreadRequest {
            max_tokens: 1,
            ..request
        },
        control,
    )?;
    assert!(!limited.eos && limited.text.is_empty());
    let oversized = first.user.repeat(300);
    assert_eq!(
        engine.proofread(
            ProofreadRequest {
                user: &oversized,
                ..request
            },
            control
        ),
        Err(EngineError::ContextTooLong)
    );
    for position in [2, 6, 9] {
        let counts = AtomicUsize::new(0);
        let stop = || counts.fetch_add(1, Ordering::Relaxed) >= position;
        let interrupted = Control {
            cancelled: Some(&stop),
            ..control
        };
        assert_eq!(
            engine.proofread(request, interrupted),
            Err(EngineError::Cancelled)
        );
        assert_eq!(engine.proofread(request, control)?, baseline);
    }
    let mut delays = Vec::new();
    for _ in 0..5 {
        // Arm an independent stop signal after the first batch. Time from
        // signal to the return of the synchronized Rust call, excluding join.
        let (ready, wait) = std::sync::mpsc::sync_channel(1);
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let polls = AtomicUsize::new(0);
        let probe = || {
            if polls.fetch_add(1, Ordering::Relaxed) == 4 {
                let _ = ready.try_send(());
            }
            cancelled.load(Ordering::Acquire)
        };
        let delay = std::thread::scope(|scope| -> Result<_, Box<dyn Error>> {
            let signal = &cancelled;
            let trigger = scope.spawn(move || {
                wait.recv_timeout(std::time::Duration::from_secs(5))?;
                std::thread::sleep(std::time::Duration::from_millis(1));
                let at = Instant::now();
                signal.store(true, Ordering::Release);
                Ok::<_, std::sync::mpsc::RecvTimeoutError>(at)
            });
            let result = engine.proofread(
                request,
                Control {
                    cancelled: Some(&probe),
                    deadline: None,
                },
            );
            let returned = Instant::now();
            let at = trigger
                .join()
                .map_err(|_| "cancellation trigger failed")??;
            assert_eq!(result, Err(EngineError::Cancelled));
            Ok(returned
                .checked_duration_since(at)
                .ok_or("cancelled before signal")?)
        })?;
        delays.push(delay.as_micros());
        assert_eq!(engine.proofread(request, control)?, baseline);
    }
    eprintln!("GPU cancellation to synchronized return (us): {delays:?}");
    Ok(())
}
