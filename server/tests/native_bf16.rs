//! Isolated paired replays for the native engine, with no production switches.
#![cfg(feature = "native-gpu")]
#![forbid(unsafe_code)]

#[path = "bf16/asr.rs"]
mod asr;
#[path = "bf16/schedule.rs"]
mod schedule;

use anyhow::{Result, ensure};
use lexis_engine::{
    AsrEngine, AsrOutput, AsrRequest, Cohere, Control, Mode, ProofreadEngine, ProofreadOutput,
    ProofreadRequest, Qwen,
};
use lexis_server::{
    progressive::{CorrectionStatus, proofread_token_budget, validate_correction_output},
    prompts::{WritingProfile, correction_input, correction_prompt},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

fn digest(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

#[derive(Deserialize)]
struct Target {
    samples: usize,
    gguf_text_sha256: String,
    gguf_eos: bool,
}

impl Target {
    fn matches(&self, out: &AsrOutput) -> bool {
        out.eos == self.gguf_eos && digest(&out.text) == self.gguf_text_sha256
    }
}

#[derive(Deserialize)]
struct Clip {
    context: String,
    whole: Target,
    steps: Vec<Target>,
    #[serde(skip)]
    pcm: Vec<f32>,
}

impl Clip {
    fn request(&self) -> AsrRequest<'_> {
        AsrRequest {
            pcm: &self.pcm,
            context: &self.context,
            mode: Mode::Clean,
            language: "fr",
            draft: &[],
            max_tokens: 96,
        }
    }
}

#[derive(Deserialize)]
struct Case {
    raw: String,
    profile: WritingProfile,
    terms: Vec<String>,
    user: String,
    expected: String,
    #[serde(skip)]
    system: &'static str,
}

impl Case {
    fn request(&self) -> ProofreadRequest<'_> {
        ProofreadRequest {
            system: self.system,
            user: &self.user,
            max_tokens: proofread_token_budget(&self.raw),
        }
    }

    fn matches(&self, reply: &ProofreadOutput) -> bool {
        let (text, status, _) = validate_correction_output(&self.raw, &reply.text, Some("stop"));
        reply.eos && status == CorrectionStatus::Ok && digest(&text) == self.expected
    }
}

fn fixtures(dir: &Path) -> Result<(Vec<Clip>, Vec<Case>)> {
    #[derive(Deserialize)]
    struct Speech {
        clips: Vec<Clip>,
    }
    #[derive(Deserialize)]
    struct Proof {
        system: String,
        cases: Vec<Case>,
    }

    let Speech { mut clips } = serde_json::from_slice(&fs::read(dir.join("cohere.json"))?)?;
    let Proof { system, mut cases } = serde_json::from_slice(&fs::read(dir.join("qwen.json"))?)?;
    let prompt = correction_prompt()?;
    ensure!(system == prompt, "system prompt changed");
    ensure!(clips.len() == 40 && cases.len() == 10, "unexpected corpus");
    clips.truncate(cases.len());
    ensure!(
        clips.iter().map(|c| c.steps.len()).sum::<usize>() == 58,
        "unexpected step count"
    );
    for (i, (clip, case)) in clips.iter_mut().zip(&mut cases).enumerate() {
        let pcm = fs::read(dir.join(format!("{i}.pcm")))?;
        ensure!(
            clip.whole.samples.checked_mul(2) == Some(pcm.len()),
            "invalid PCM length"
        );
        clip.pcm = pcm
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| f32::from(i16::from_le_bytes(*p)) / 32768.0)
            .collect();
        ensure!(
            digest(&case.raw) == clip.whole.gguf_text_sha256,
            "unpaired clip {i}"
        );
        ensure!(
            correction_input(case.profile, &case.terms, &case.raw)? == case.user,
            "prompt changed at {i}"
        );
        case.system = prompt;
    }
    Ok((clips, cases))
}

// Emit only timing, counters and equality flags. No audio, words or prompt hashes.
#[derive(Serialize)]
struct Measurement {
    us: u128,
    exact: bool,
    #[serde(flatten)]
    counters: Value,
}

impl Measurement {
    fn asr(elapsed: Duration, out: &AsrOutput, exact: bool) -> Self {
        Self {
            us: elapsed.as_micros(),
            exact,
            counters: json!({
                "hit": out.cache_hit,
                "verified": out.verified,
                "cropped": out.cropped
            }),
        }
    }

    fn pair(
        wall: Duration,
        asr_return: Duration,
        asr_call: Duration,
        qwen: Duration,
        exact: bool,
    ) -> Self {
        Self {
            us: wall.as_micros(),
            exact,
            counters: json!({
                "asr_return_us": asr_return.as_micros(),
                "asr_call_us": asr_call.as_micros(),
                "qwen_us": qwen.as_micros()
            }),
        }
    }
}

fn open_qwen(enabled: bool) -> Result<Qwen> {
    Ok(Qwen::load_with_speculation(
        Path::new(&env::var("LEXIS_QWEN")?),
        4096,
        enabled,
    )?)
}

fn proof(cases: &[Case], enabled: bool) -> Result<Vec<Measurement>> {
    let mut engine = open_qwen(enabled)?;
    let control = Control::default();
    engine.proofread(cases[0].request(), control)?;
    cases
        .iter()
        .map(|case| {
            let request = case.request();
            let start = Instant::now();
            let reply = engine.proofread(request, control)?;
            let us = start.elapsed().as_micros();
            ensure!(
                enabled || (reply.drafted == 0 && reply.accepted == 0 && reply.rollbacks == 0),
                "unexpected speculation"
            );
            Ok(Measurement {
                us,
                exact: case.matches(&reply),
                counters: json!({
                    "drafted": reply.drafted,
                    "accepted": reply.accepted,
                    "rollbacks": reply.rollbacks
                }),
            })
        })
        .collect()
}

fn emit(axis: &str, enabled: bool, rows: Vec<Measurement>) -> Result<()> {
    let line = json!({"axis":axis, "enabled":enabled, "rows":rows});
    println!("LEXIS_BENCH {}", serde_json::to_string(&line)?);
    Ok(())
}

#[test]
#[ignore = "requires CUDA, BF16 Cohere, Qwen and the private paired replay"]
fn paired_replay() -> Result<()> {
    let root = PathBuf::from(env::var("LEXIS_MODEL_DIR")?);
    let (clips, mut cases) = fixtures(Path::new(&env::var("LEXIS_REPLAY")?))?;
    let mut engine = Cohere::load(
        &root.join("cohere-decoder-bf16.gguf"),
        &root.join("cohere-mmproj-bf16.gguf"),
        Some(&root.join("prior-adapter.gguf")),
    )?;
    // Warm up both greedy and draft verification outside all timers.
    engine.transcribe(clips[0].request(), Control::default())?;
    asr::drafts(&mut engine, &clips[..1], true)?;
    let graphs = env::var_os("GGML_CUDA_DISABLE_GRAPHS").is_none();
    if env::var("LEXIS_BENCH")? == "graphs" {
        // Graph policy is process-global. The caller alternates fresh processes.
        emit(
            "graphs_asr",
            graphs,
            asr::drafts(&mut engine, &clips, true)?,
        )?;
        return emit("graphs_qwen", graphs, proof(&cases, true)?);
    }
    ensure!(
        graphs && env::var("LEXIS_BENCH")? == "paired",
        "unknown benchmark configuration"
    );
    // Each adjacent pair compares the same items with reversed order in the next pair.
    let order = [true, false, false, true, false, true, true, false];
    for enabled in order {
        emit(
            "drafts",
            enabled,
            asr::drafts(&mut engine, &clips, enabled)?,
        )?;
    }
    for enabled in order {
        emit("cache", enabled, asr::cache(&mut engine, &clips, enabled)?)?;
    }
    for enabled in order {
        emit("speculation", enabled, proof(&cases, enabled)?)?;
    }
    // A previous block can be proofread while the next block is transcribed.
    cases.rotate_right(1);
    for enabled in order {
        emit(
            "concurrent",
            enabled,
            schedule::run(&mut engine, &clips, &cases, enabled)?,
        )?;
    }
    Ok(())
}
