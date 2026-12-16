//! Comprehensive Python/Rust differential verification suite for Lexis's
//! dictation business logic and state machine.
//!
//! Replay the exact inputs of the recorded Python reference, checking parity across:
//! 1. Prompts, profiles, and SentencePiece context normalization
//! 2. Literal extraction and preservation (including Unicode and backtracking)
//! 3. Draft continuation planning (`accepted_tokens`, `plan_continuation`)
//! 4. PCM16 segmentation, `quiet_tail`, preview cadence, backlog suppression, and retry
//! 5. Sentence boundaries, lookahead, and progressive proofreading state machine
//! 6. Post-`raw` 15 s deadlines, session cancellation/isolation, and `lexis_trace` metrics
#![cfg(test)]

#[path = "support/reference.rs"]
mod reference;

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread,
    time::Duration,
};

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{Value, json};

use lexis_server::{
    diagnostics::{
        EndTrace, Generation, Timings, TraceClock, TraceConfig, TraceSink, Tracer, VecSink,
        contains_word_bounded, round_tenths,
    },
    literals::{
        extract_literals, is_py_alnum, is_py_alpha, is_py_decimal, is_py_lower, is_py_printable,
        is_py_whitespace, is_py_word, is_unicode_assigned, preserves_literals, py_casefold,
    },
    progressive::{
        Clock, CorrectionContext, CorrectionStatus, CorrectionWindow, DictationSession,
        GenerationStats, ProofreadBackend, ProofreadError, Proofreader, RELEASE_DURATION,
        SessionConfig, SessionEvent, StopReason, boundary, complete, estimated_input_tokens,
        proofread_token_budget, sentence_prefix, validate_correction_output,
    },
    prompts::{
        TranscriptionMode, WritingProfile, context_text, correction_input, correction_prompt,
        load_profiles, normalize_spm_context, parse_profiles, warmup_prompt, with_profile,
    },
    streaming::{
        BoundaryReason, DecodedSegment, FRAME, FRAME_BYTES, Policy, RATE, RawBackend, RawDecode,
        RetryDecoder, SegmentRecognizer, SegmentStatus, Segmenter, StreamConfig, StreamError,
        StreamProcessor, Update, UpdateKind, accepted_tokens, plan_continuation, stream_packets,
    },
};

fn pcm_samples(value: i16, count: usize) -> Vec<u8> {
    let bytes = value.to_le_bytes();
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        out.extend_from_slice(&bytes);
    }
    out
}

fn chunk_pcm(pcm: &[u8], sizes: &[usize]) -> Vec<Result<(Vec<u8>, bool), StreamError>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < pcm.len() {
        let size = sizes[pos % sizes.len()];
        let end = (pos + size).min(pcm.len());
        out.push(Ok((pcm[pos..end].to_vec(), true)));
        pos = end;
    }
    out
}

struct FnRecognizer<F>(F);

impl<F> SegmentRecognizer for FnRecognizer<F>
where
    F: FnMut(&[u8], bool) -> Result<DecodedSegment, StreamError>,
{
    fn decode(&mut self, pcm: &[u8], final_decode: bool) -> Result<DecodedSegment, StreamError> {
        (self.0)(pcm, final_decode)
    }
}

struct FnBackend<F>(F);

impl<F> ProofreadBackend for FnBackend<F>
where
    F: Fn(
            &str,
            &[String],
            WritingProfile,
            &CorrectionContext<'_>,
        ) -> Result<(String, CorrectionStatus), ProofreadError>
        + Send
        + Sync,
{
    fn apply(
        &self,
        raw: &str,
        terms: &[String],
        profile: WritingProfile,
        ctx: &CorrectionContext<'_>,
    ) -> Result<(String, CorrectionStatus), ProofreadError> {
        (self.0)(raw, terms, profile, ctx)
    }
}

struct ManualClock {
    epoch_ms: AtomicU64,
    mono_ms: AtomicU64,
}

impl ManualClock {
    fn new(epoch_secs: u64, mono_ms: u64) -> Self {
        Self {
            epoch_ms: AtomicU64::new(epoch_secs * 1000),
            mono_ms: AtomicU64::new(mono_ms),
        }
    }

    fn set_mono_ms(&self, ms: u64) {
        self.mono_ms.store(ms, Ordering::Release);
    }
}

impl Clock for ManualClock {
    fn now(&self) -> Duration {
        Duration::from_millis(self.mono_ms.load(Ordering::Acquire))
    }
}

impl TraceClock for ManualClock {
    fn now_epoch_secs(&self) -> f64 {
        self.epoch_ms.load(Ordering::Acquire) as f64 / 1000.0
    }

    fn now_monotonic(&self) -> Duration {
        self.now()
    }
}

struct Signal {
    state: Mutex<bool>,
    cvar: Condvar,
}

impl Signal {
    fn new() -> Self {
        Self {
            state: Mutex::new(false),
            cvar: Condvar::new(),
        }
    }

    fn set(&self) {
        let mut guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *guard = true;
        self.cvar.notify_all();
    }

    fn is_set(&self) -> bool {
        match self.state.lock() {
            Ok(g) => *g,
            Err(p) => *p.into_inner(),
        }
    }

    fn wait(&self, timeout: Duration) -> bool {
        let guard = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if *guard {
            return true;
        }
        match self.cvar.wait_timeout_while(guard, timeout, |flag| !*flag) {
            Ok((g, _)) => *g,
            Err(p) => *p.into_inner().0,
        }
    }
}

// ===========================================================================
// Axis 1: Prompts, profiles, and SentencePiece context normalization
// ===========================================================================

#[test]
fn differential_prompts_and_profiles() -> Result<()> {
    let max_256 = "a".repeat(256);
    let over_256 = "a".repeat(257);
    let utf8_256 = "é".repeat(128); // 256 UTF-8 bytes
    let utf8_258 = "é".repeat(129); // 258 UTF-8 bytes
    let list_512: Vec<String> = (0..512).map(|i| format!("t{i}")).collect();
    let list_513: Vec<String> = (0..513).map(|i| format!("t{i}")).collect();

    let profile_payloads = vec![
        json!({"terminal": ["/doc", "git"], "codex": ["Rust", "Tokio"]}),
        json!({"conversation": ["Café", max_256, utf8_256]}),
        json!({"codex": list_512}),
        json!({"codex": list_513}),
        json!({"unknown": ["ok"]}),
        json!({"codex": [""]}),
        json!({"codex": ["   \x1c "]}),
        json!({"codex": ["a\nb"]}),
        json!({"codex": ["a\tb"]}),
        json!({"codex": ["a\u{00a0}b"]}),
        json!({"codex": ["a\u{202f}b"]}),
        json!({"codex": [over_256]}),
        json!({"codex": [utf8_258]}),
        json!(["not-a-dict"]),
        json!({"codex": [123]}),
    ];

    let with_profile_cases = vec![
        (vec![], vec!["Rust".to_owned()]),
        (
            vec!["  git  ".to_owned()],
            vec!["Git".to_owned(), "  Rust  ".to_owned(), "/doc".to_owned()],
        ),
        (
            vec!["Straße".to_owned(), "Été".to_owned()],
            vec!["STRASSE".to_owned(), "été".to_owned(), "nouveau".to_owned()],
        ),
        // Cherokee folds uppercase and lowercase letters to the same uppercase form.
        (vec!["\u{13a0}".to_owned()], vec!["\u{ab70}".to_owned()]),
        (list_512.clone(), vec!["overflow".to_owned()]),
        (list_512, vec!["T0".to_owned()]),
        (vec!["  ".to_owned()], vec!["Rust".to_owned()]),
    ];

    let context_cases: Vec<(Option<WritingProfile>, Vec<String>)> = vec![
        (
            Some(WritingProfile::Codex),
            vec!["/trace".to_owned(), "/open".to_owned()],
        ),
        (
            Some(WritingProfile::Terminal),
            vec!["  /doc  ".to_owned(), "API REST".to_owned()],
        ),
        (Some(WritingProfile::Conversation), vec![]),
        (None, vec!["  /doc  ".to_owned()]),
        (None, vec![]),
        (Some(WritingProfile::Codex), vec!["\x1c".to_owned()]),
    ];

    let correction_cases = [
        (
            WritingProfile::Terminal,
            vec!["/doc".to_owned()],
            "API REST",
        ),
        (
            WritingProfile::Codex,
            vec!["Tokio".to_owned(), "«guillemets»".to_owned()],
            "L'état \"ok\" \navec accent éàü\t\\",
        ),
        (WritingProfile::Conversation, vec![], ""),
    ];

    let payload = json!({
        "profiles": profile_payloads,
        "with_profile": with_profile_cases,
        "context_text": context_cases
            .iter()
            .map(|(p, t)| (p.map(WritingProfile::as_str), t))
            .collect::<Vec<_>>(),
        "correction_input": correction_cases
            .iter()
            .map(|(p, t, r)| (p.as_str(), t, r))
            .collect::<Vec<_>>(),
    });
    let py: Value = reference::load(include_str!("fixtures/reference/prompts.json"), &payload)?;

    assert_eq!(
        correction_prompt()?,
        py["correction_prompt"].as_str().context("prompt")?
    );
    assert_eq!(
        py["correction_prompt_sha256"].as_str(),
        Some("1191d517c7452161aadcde93d32177c8f8d8541db500b5cc1f1b42b981b4405f")
    );
    assert_eq!(warmup_prompt()?, py["warmup"].as_str().context("warmup")?);

    // Profiles parity (parse_profiles and load_profiles from disk).
    let py_profiles = py["profiles"].as_array().context("profiles array")?;
    assert_eq!(profile_payloads.len(), py_profiles.len());
    for (idx, (input, expected)) in profile_payloads.iter().zip(py_profiles.iter()).enumerate() {
        let json_str = serde_json::to_string(input)?;
        let rust_res = parse_profiles(&json_str);
        let expect_ok = expected["ok"].as_bool().context("ok bool")?;
        assert_eq!(
            rust_res.is_ok(),
            expect_ok,
            "profile case {idx}: {json_str}"
        );
        if let Ok(map) = rust_res {
            let as_strings: BTreeMap<&str, Vec<String>> =
                map.into_iter().map(|(k, v)| (k.as_str(), v)).collect();
            assert_eq!(json!(as_strings), expected["value"], "profile case {idx}");
        }
    }
    let example_profiles = Path::new(env!("CARGO_MANIFEST_DIR")).join("../examples/profiles.json");
    if example_profiles.is_file() {
        assert!(!load_profiles(&example_profiles)?.is_empty());
    }

    // with_profile parity.
    let py_wp = py["with_profile"]
        .as_array()
        .context("with_profile array")?;
    assert_eq!(with_profile_cases.len(), py_wp.len());
    for (idx, ((terms, additions), expected)) in
        with_profile_cases.iter().zip(py_wp.iter()).enumerate()
    {
        let rust_res = with_profile(terms, additions);
        let expect_ok = expected["ok"].as_bool().context("ok bool")?;
        assert_eq!(rust_res.is_ok(), expect_ok, "with_profile case {idx}");
        if let Ok(merged) = rust_res {
            assert_eq!(json!(merged), expected["value"], "with_profile case {idx}");
        }
    }

    // context_text parity + pilot digest.
    let py_ctx = py["context_text"]
        .as_array()
        .context("context_text array")?;
    assert_eq!(context_cases.len(), py_ctx.len());
    assert_eq!(
        py_ctx[0]["sha256"].as_str(),
        Some("e3dfbbba85d29a99d81967ece826458f90eeaace782a885ab5cd574729fcac94")
    );
    for (idx, ((profile, terms), expected)) in context_cases.iter().zip(py_ctx.iter()).enumerate() {
        let rust_res = context_text(*profile, terms);
        let expect_ok = expected["ok"].as_bool().context("ok bool")?;
        assert_eq!(rust_res.is_ok(), expect_ok, "context_text case {idx}");
        if let Ok(text) = rust_res {
            assert_eq!(
                text,
                expected["value"].as_str().context("ctx str")?,
                "case {idx}"
            );
        }
    }

    // correction_input parity + pilot digest.
    let py_ci = py["correction_input"]
        .as_array()
        .context("correction_input array")?;
    assert_eq!(correction_cases.len(), py_ci.len());
    assert_eq!(
        py_ci[0]["sha256"].as_str(),
        Some("25a5cabeb30ef3fc22406881586e02936a4f857c9099698fc5652d950e633cb3")
    );
    for (idx, ((profile, terms, raw), expected)) in
        correction_cases.iter().zip(py_ci.iter()).enumerate()
    {
        let rust_val = correction_input(*profile, terms, raw)?;
        assert_eq!(
            rust_val,
            expected["value"].as_str().context("ci str")?,
            "correction_input case {idx}"
        );
    }

    // SentencePiece context normalization (1-to-1 \n/\r/\t -> ' ', never collapses).
    assert_eq!(
        normalize_spm_context("Profil : codex.\n/trace,  /open.\r\t\n"),
        "Profil : codex. /trace,  /open.   "
    );
    Ok(())
}

// ===========================================================================
// Axis 2: Literal extraction and preservation
// ===========================================================================

#[test]
fn differential_literals_extraction_and_preservation() -> Result<()> {
    let samples = vec![
        "High or low?",
        "Medium?",
        "Set xhigh.",
        "Use the default.",
        "try /Δelta-2 on 4.6.1",
        "Try /Δelta-2 with version 4.6.1.",
        "tool-2: -1.5e+4",
        "Tool 2 (-1.5e+4).",
        "steps 1-3",
        "Steps 1 to 3.",
        "−12,5",
        "+12,5",
        "-12.5",
        "12.5",
        "12",
        "+12",
        "x=-.5",
        "x=+.5",
        "1e-3",
        "1e+3",
        "+2.5E−4",
        "+2.5E4",
        "1e3",
        "1 3",
        "/agent:explain",
        "/agent:deploy",
        "/team.service:sync",
        "/team.service:stop",
        "/folder/file.txt",
        "/folder/file.log",
        "/a//b",
        "/a:b.",
        "/a/b/c.",
        "a/b",
        "v1.2.3-beta.1",
        "v1.2.3-rc.1",
        "v1.2.3+build.1-2.",
        "v1.2",
        "V1.2.3",
        "v1.2a",
        "v1.2.3a",
        "v12a",
        "v1.2_3",
        "v1.²",
        "v1.2-",
        "v1.2+a",
        "1.2-3",
        "1.2−3",
        "1.2.3+linux",
        "1.2.3+mac",
        "0,5",
        "0.5",
        "04",
        "4",
        "4.6",
        "4.6.1",
        "4.6.1.",
        "/Apply",
        "/apply",
        "/run-all",
        "/run",
        "run",
        "/run /run",
        "3 /run",
        "/run 3",
        "1e+a",
        "1.2e-a",
        "1.2e3.4",
        "1..2",
        "a-.5",
        "a.5",
        " .5",
        "+-5",
        "+.5e-2",
        "10 m²",
        "5 m³ and ½ cup and Ⅰ",
        "Arabic ٠١٢.٣٤ and /cmd_٠١",
        "combining \u{0345}12 and \u{0363}/run",
    ];

    let pairs = vec![
        ("High or low?", "Medium?"),
        ("try /Δelta-2 on 4.6.1", "Try /Δelta-2 with version 4.6.1."),
        ("tool-2: -1.5e+4", "Tool 2 (-1.5e+4)."),
        ("steps 1-3", "Steps 1 to 3."),
        ("−12,5", "+12,5"),
        ("-12.5", "12.5"),
        ("12", "+12"),
        ("x=-.5", "x=+.5"),
        ("1e-3", "1e+3"),
        ("+2.5E−4", "+2.5E4"),
        ("1e3", "1 3"),
        ("/agent:explain", "/agent:deploy"),
        ("/team.service:sync", "/team.service:stop"),
        ("/folder/file.txt", "/folder/file.log"),
        ("v1.2.3-beta.1", "v1.2.3-rc.1"),
        ("v1.2", "1.2"),
        ("1.2.3+linux", "1.2.3+mac"),
        ("0,5", "0.5"),
        ("04", "4"),
        ("4.6", "4.6.1"),
        ("/Apply", "/apply"),
        ("/run-all", "/run"),
        ("/run", "run"),
        ("run", "/run"),
        ("/run /run", "/run"),
        ("3 /run", "/run 3"),
    ];

    let py: Value = reference::load(
        include_str!("fixtures/reference/literals.json"),
        &json!({"samples": samples, "pairs": pairs}),
    )?;

    let py_extracted = py["extracted"].as_array().context("extracted array")?;
    assert_eq!(samples.len(), py_extracted.len());
    for (sample, expected) in samples.iter().zip(py_extracted.iter()) {
        let rust_vals = extract_literals(sample);
        assert_eq!(json!(rust_vals), *expected, "extract_literals({sample:?})");
    }

    let py_preserved = py["preserved"].as_array().context("preserved array")?;
    assert_eq!(pairs.len(), py_preserved.len());
    for ((raw, text), expected) in pairs.iter().zip(py_preserved.iter()) {
        assert_eq!(
            preserves_literals(raw, text),
            expected.as_bool().context("bool")?,
            "preserves_literals({raw:?}, {text:?})"
        );
    }
    Ok(())
}

// ===========================================================================
// Axis 3: Draft continuation (`accepted_tokens` and `plan_continuation`)
// ===========================================================================

#[test]
fn differential_plan_continuation_exhaustive_grid() -> Result<()> {
    let eos = 3u32;
    let mut cases: Vec<(usize, Vec<u32>, Vec<u32>, usize)> = Vec::new();
    for prefix_len in [0usize, 1, 10] {
        for draft_len in 1usize..=5 {
            for max_new in [1usize, 2, 3, 5, 96] {
                for ends_with_eos in [false, true] {
                    let mut draft: Vec<u32> = (0..draft_len).map(|i| 10 + i as u32).collect();
                    if ends_with_eos && let Some(last) = draft.last_mut() {
                        *last = eos;
                    }
                    // Full match
                    cases.push((prefix_len, draft.clone(), draft.clone(), max_new));
                    // Mismatch at every position with non-EOS and with EOS replacement
                    for mismatch_idx in 0..draft_len {
                        for replacement in [99u32, eos] {
                            let mut preds = draft.clone();
                            if let Some(slot) = preds.get_mut(mismatch_idx) {
                                *slot = replacement;
                            }
                            cases.push((prefix_len, draft.clone(), preds, max_new));
                        }
                    }
                }
            }
        }
    }

    // Identical reference plans share one record. Keep a separate index for
    // every input, including truncated drafts and EOS mismatches.
    #[derive(Deserialize)]
    struct Continuations {
        plans: Vec<Value>,
        indexes: Vec<usize>,
    }

    let py: Continuations = reference::load(
        include_str!("fixtures/reference/continuation.json"),
        &json!({"eos": eos, "cases": cases}),
    )?;
    assert_eq!(py.indexes.len(), cases.len());

    for (idx, ((prefix_len, draft, preds, max_new), index)) in
        cases.iter().zip(py.indexes).enumerate()
    {
        let expected = py.plans.get(index).context("invalid continuation index")?;
        let acc = accepted_tokens(draft, preds, eos)?;
        assert_eq!(json!(acc), expected["accepted"], "accepted case {idx}");
        let plan = plan_continuation(*prefix_len, draft, preds, eos, *max_new)?;
        if acc.len() > *max_new {
            // The frozen Python reference did not cap accepted drafts exceeding
            // `max_new_tokens`; Rust enforces `tail.len() <= max_new_tokens`.
            assert_eq!(expected["tail"], json!(acc), "reference tail case {idx}");
            assert_eq!(plan.tail, acc[..*max_new], "tail case {idx}");
            assert_eq!(plan.verified, *max_new, "verified case {idx}");
            assert_eq!(plan.next_token, None, "next_token case {idx}");
            assert_eq!(
                plan.next_pos,
                prefix_len.saturating_add(*max_new),
                "next_pos case {idx}"
            );
            assert_eq!(plan.crop_stale, 0, "crop_stale case {idx}");
            continue;
        }
        assert_eq!(json!(plan.tail), expected["tail"], "tail case {idx}");
        assert_eq!(
            json!(plan.verified),
            expected["verified"],
            "verified case {idx}"
        );
        assert_eq!(
            json!(plan.next_token),
            expected["next_token"],
            "next_token case {idx}"
        );
        assert_eq!(
            json!(plan.next_pos),
            expected["next_pos"],
            "next_pos case {idx}"
        );
        assert_eq!(
            json!(plan.crop_stale),
            expected["crop_stale"],
            "crop_stale case {idx}"
        );
    }
    Ok(())
}

// ===========================================================================
// Axis 4: Segmentation, streaming events, quiet_tail, cadence, and retry
// ===========================================================================

#[test]
fn differential_segmentation_and_streaming() -> Result<()> {
    // Exercise segmentation, retries and quiet tails with synthetic PCM.
    let long_22s = pcm_samples(1300, 22 * RATE + 13);
    let mut two_utterances = pcm_samples(1400, 4 * RATE);
    two_utterances.extend_from_slice(&vec![0u8; 16_000]);
    two_utterances.extend_from_slice(&pcm_samples(1000, 123));

    // 340 ms quiet gap: splits in verbatim (240 ms) but NOT in clean (440 ms).
    let mut clean_vs_verbatim = pcm_samples(256, 64_000);
    clean_vs_verbatim.extend_from_slice(&vec![0u8; 340 * 32]);
    clean_vs_verbatim.extend_from_slice(&pcm_samples(256, 8_000));

    let mut pause_prefix = pcm_samples(1300, 4 * RATE);
    pause_prefix.extend_from_slice(&vec![0u8; 240 * 32]);

    struct Scenario {
        name: &'static str,
        pcm: Vec<u8>,
        policy: Policy,
        quiet_ms: u32,
        sizes: Vec<usize>,
    }

    let mut scenarios = vec![
        Scenario {
            name: "long_22s_fixed",
            pcm: long_22s.clone(),
            policy: Policy::Fixed,
            quiet_ms: 240,
            sizes: vec![333, 77, 640, 2, 19],
        },
        Scenario {
            name: "long_22s_pause",
            pcm: long_22s,
            policy: Policy::Pause,
            quiet_ms: 240,
            sizes: vec![333, 77, 640, 2, 19],
        },
        Scenario {
            name: "two_utterances",
            pcm: two_utterances,
            policy: Policy::Pause,
            quiet_ms: 240,
            sizes: vec![333, 77, 640],
        },
        Scenario {
            name: "clean_440ms_single_segment",
            pcm: clean_vs_verbatim.clone(),
            policy: Policy::Pause,
            quiet_ms: 440,
            sizes: vec![640],
        },
        Scenario {
            name: "verbatim_240ms_splits",
            pcm: clean_vs_verbatim,
            policy: Policy::Pause,
            quiet_ms: 240,
            sizes: vec![640],
        },
        Scenario {
            name: "digital_silence",
            pcm: vec![0u8; 50 * FRAME_BYTES],
            policy: Policy::Pause,
            quiet_ms: 240,
            sizes: vec![640],
        },
        Scenario {
            name: "empty",
            pcm: Vec::new(),
            policy: Policy::Pause,
            quiet_ms: 240,
            sizes: vec![640],
        },
    ];

    for (name, tail) in [
        ("quiet_tail_1", pcm_samples(20, 1)),
        ("quiet_tail_208", pcm_samples(20, 208)),
        ("quiet_tail_319", pcm_samples(20, 319)),
        ("quiet_tail_320", pcm_samples(20, 320)),
        ("quiet_tail_1600", pcm_samples(20, 1600)),
        ("quiet_tail_1601_negative", pcm_samples(20, 1601)),
        ("quiet_tail_speech_negative", pcm_samples(500, 208)),
    ] {
        let mut full = pause_prefix.clone();
        full.extend_from_slice(&tail);
        scenarios.push(Scenario {
            name,
            pcm: full,
            policy: Policy::Pause,
            quiet_ms: 240,
            sizes: vec![333, 77, 640],
        });
    }
    // Limit boundary followed by quiet 208 samples must NOT become quiet_tail.
    let mut limit_then_quiet = pcm_samples(1300, 9 * RATE);
    limit_then_quiet.extend_from_slice(&pcm_samples(20, 208));
    scenarios.push(Scenario {
        name: "limit_then_quiet_negative",
        pcm: limit_then_quiet,
        policy: Policy::Pause,
        quiet_ms: 240,
        sizes: vec![640],
    });

    // Encode scenarios compactly as run-length pairs [sample_i16, count] to match the recorded input.
    let encode_runs = |pcm: &[u8]| -> Vec<(i16, usize)> {
        let mut runs: Vec<(i16, usize)> = Vec::new();
        for &pair in pcm.as_chunks::<2>().0 {
            let val = i16::from_le_bytes(pair);
            if let Some(last) = runs.last_mut()
                && last.0 == val
            {
                last.1 += 1;
            } else {
                runs.push((val, 1));
            }
        }
        runs
    };

    let py_req = json!({
        "scenarios": scenarios.iter().map(|sc| json!({
            "name": sc.name,
            "runs": encode_runs(&sc.pcm),
            "policy": match sc.policy { Policy::Pause => "pause", Policy::Fixed => "fixed" },
            "quiet_ms": sc.quiet_ms,
            "sizes": sc.sizes,
        })).collect::<Vec<_>>()
    });
    let py: Value = reference::load(include_str!("fixtures/reference/streaming.json"), &py_req)?;
    let py_results = py.as_array().context("streaming array")?;
    assert_eq!(scenarios.len(), py_results.len());

    for (sc, expected) in scenarios.iter().zip(py_results.iter()) {
        let seg = Segmenter::new(sc.policy, 3700, 9000, sc.quiet_ms, 115.0)?;
        let mut cfg = StreamConfig::new(seg);
        cfg.first_preview_ms = None;
        cfg.checked_commits = false;

        let mut observed_frames: Vec<(usize, bool)> = Vec::new();
        let mut observer = |frame: &[u8], flush: bool| {
            observed_frames.push((frame.len(), flush));
        };
        let updates = stream_packets(
            chunk_pcm(&sc.pcm, &sc.sizes),
            cfg,
            FnRecognizer(|buf: &[u8], _| Ok(DecodedSegment::normal(format!("len={}", buf.len())))),
            Some(&mut observer),
        )?;

        // Audio observer must receive every byte once and flush exactly once at the end.
        assert_eq!(
            observed_frames.last(),
            Some(&(0, true)),
            "scenario {}",
            sc.name
        );
        let total_observed: usize = observed_frames.iter().map(|&(n, _)| n).sum();
        assert_eq!(total_observed, sc.pcm.len(), "scenario {}", sc.name);

        let rust_commits: Vec<Value> = updates
            .into_iter()
            .filter(|u| u.kind != UpdateKind::Preview)
            .map(|u| {
                json!({
                    "kind": u.kind.as_str(),
                    "start": u.start,
                    "end": u.end,
                    "text": u.text,
                    "reason": u.reason.map_or("", BoundaryReason::as_str),
                    "status": u.status.as_str(),
                })
            })
            .collect();
        assert_eq!(json!(rust_commits), *expected, "scenario {}", sc.name);
    }

    // Verify error handling: oversized packet, odd trailing byte, and capture error discard.
    let err_large = stream_packets(
        [Ok((vec![0u8; FRAME_BYTES + 1], true))],
        StreamConfig::new(Segmenter::with_policy(Policy::Pause)?),
        FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal("x"))),
        None,
    );
    assert!(matches!(err_large, Err(StreamError::PacketTooLarge { .. })));

    let err_odd = stream_packets(
        [Ok((vec![b'z'], true))],
        StreamConfig::new(Segmenter::with_policy(Policy::Pause)?),
        FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal("x"))),
        None,
    );
    assert!(matches!(err_odd, Err(StreamError::UnpairedTrailingByte)));

    // Capture failure must NOT flush observer or return commits.
    let mut flushed = false;
    let mut obs = |_frame: &[u8], flush: bool| {
        if flush {
            flushed = true;
        }
    };
    let capture_err = stream_packets(
        [
            Ok((vec![0u8; FRAME_BYTES], true)),
            Err(StreamError::Capture("mic unplugged".to_owned())),
        ],
        StreamConfig::new(Segmenter::with_policy(Policy::Pause)?),
        FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal("x"))),
        Some(&mut obs),
    );
    assert!(matches!(capture_err, Err(StreamError::Capture(_))));
    assert!(!flushed);

    // RetryDecoder -> retried_empty emits Commit; double failure emits Review/Unresolved.
    for fallback_ok in [true, false] {
        struct ToggleBackend {
            fallback_ok: bool,
        }
        impl RawBackend for ToggleBackend {
            type Features = ();
            fn encode(&mut self, _pcm: &[u8], _mode: TranscriptionMode) -> Result<(), StreamError> {
                Ok(())
            }
            fn decode(
                &mut self,
                _features: &(),
                terms: &[String],
                _draft: &[u32],
            ) -> Result<RawDecode, StreamError> {
                if !terms.is_empty() {
                    Ok(RawDecode {
                        text: "truncated".to_owned(),
                        eos: false,
                        tokens: vec![1, 2],
                        verified: 0,
                    })
                } else if self.fallback_ok {
                    Ok(RawDecode {
                        text: "recovered".to_owned(),
                        eos: true,
                        tokens: vec![5, 3],
                        verified: 0,
                    })
                } else {
                    Ok(RawDecode {
                        text: "still bad\u{fffd}".to_owned(),
                        eos: true,
                        tokens: vec![5, 3],
                        verified: 0,
                    })
                }
            }
        }
        let decoder = RetryDecoder::new(
            ToggleBackend { fallback_ok },
            TranscriptionMode::Clean,
            vec!["Tokio".to_owned()],
            true,
        );
        let updates = stream_packets(
            [Ok((pcm_samples(1300, FRAME), true))],
            StreamConfig::new(Segmenter::with_policy(Policy::Pause)?),
            decoder,
            None,
        )?;
        assert_eq!(updates.len(), 2);
        if fallback_ok {
            assert_eq!(updates[0].kind, UpdateKind::Commit);
            assert_eq!(updates[0].status, SegmentStatus::RetriedEmpty);
            assert_eq!(updates[0].text, "recovered");
        } else {
            assert_eq!(updates[0].kind, UpdateKind::Review);
            assert_eq!(updates[0].status, SegmentStatus::Unresolved);
            assert_eq!(updates[0].text, "");
        }
        assert_eq!(updates[1].kind, UpdateKind::End);
    }

    // Preview cadence 240 ms first, then 480 ms steady, suppressed when backlog non-empty.
    let mut cfg = StreamConfig::new(Segmenter::with_policy(Policy::Pause)?);
    cfg.first_preview_ms = Some(240);
    cfg.preview_ms = 480;
    let mut proc = StreamProcessor::new(
        cfg,
        FnRecognizer(|buf: &[u8], _| Ok(DecodedSegment::normal(format!("bytes={}", buf.len())))),
    )?;
    let loud_frame = pcm_samples(900, FRAME);
    let mut preview_ends = Vec::new();
    for frame_idx in 1usize..=40 {
        // Backlog non-empty on frame 12 (240 ms) delays first preview to frame 13.
        let backlog_empty = frame_idx != 12;
        proc.push_packet(&loud_frame, backlog_empty, None, |u| {
            if u.kind == UpdateKind::Preview {
                preview_ends.push(u.end);
            }
        })?;
    }
    assert_eq!(preview_ends, vec![13 * FRAME, 37 * FRAME]);
    Ok(())
}

// ===========================================================================
// Axis 5: Boundaries, lookahead, and progressive proofreading decisions
// ===========================================================================

#[test]
fn differential_boundaries_lookahead_and_progressive() -> Result<()> {
    #[derive(Deserialize)]
    struct Inputs {
        negative: Vec<String>,
        samples: Vec<Sample>,
    }
    #[derive(Deserialize)]
    struct Sample {
        left: String,
        right: String,
        repair: Option<Repair>,
    }
    #[derive(Deserialize)]
    struct Repair {
        cut: usize,
        end: usize,
        reason: BoundaryReason,
        raw: String,
    }

    let inputs: Inputs =
        serde_json::from_str(include_str!("fixtures/reference/boundary_inputs.json"))?;

    let mut complete_inputs: Vec<String> = vec![
        "".to_owned(),
        ".".to_owned(),
        "First sentence.".to_owned(),
        "OK!".to_owned(),
        "Really?".to_owned(),
        "Wait..".to_owned(),
        "Wait...".to_owned(),
        "Wait….".to_owned(),
        "Wait?!".to_owned(),
        "Dr.".to_owned(),
        "Mme.".to_owned(),
        "Mlle.".to_owned(),
        "Prof.".to_owned(),
        "etc.".to_owned(),
        "réf.".to_owned(),
        "éd.".to_owned(),
        "Version 5.2.".to_owned(),
        "Version 3.".to_owned(),
        "Run /doc.".to_owned(),
        "Alpha βeta.".to_owned(),
    ];

    let mut boundary_cases: Vec<(String, String, bool)> = vec![
        ("Version 5.2.".to_owned(), "Next task.".to_owned(), false),
        (
            "See example.org.".to_owned(),
            "Next task.".to_owned(),
            false,
        ),
        ("Use /run.".to_owned(), "Next task.".to_owned(), false),
        ("Wait..".to_owned(), "Next task.".to_owned(), false),
        ("Text here.".to_owned(), "Next ?".to_owned(), false),
        (
            "Text here.".to_owned(),
            "Next user@example.com".to_owned(),
            false,
        ),
        ("First part.".to_owned(), "Second.".to_owned(), false),
        ("First part.".to_owned(), "Second.".to_owned(), true),
        ("First part.".to_owned(), "lowercase.".to_owned(), true),
        ("Run /read now.".to_owned(), "Next task.".to_owned(), false),
        (
            "Run /agent:explain now.".to_owned(),
            "Next task.".to_owned(),
            false,
        ),
        (
            "Run /folder/file now.".to_owned(),
            "Next task.".to_owned(),
            false,
        ),
        (
            "Run https://localhost/path now.".to_owned(),
            "Next task.".to_owned(),
            false,
        ),
        (
            "Run \"/read\" now.".to_owned(),
            "Next task.".to_owned(),
            false,
        ),
        (
            "I've installed 5.2 today.".to_owned(),
            "Next step.".to_owned(),
            false,
        ),
        (
            "L’eau coule vite.".to_owned(),
            "Nouvelle phrase.".to_owned(),
            false,
        ),
        (
            "He said 'Work stopped.".to_owned(),
            "Start again.'".to_owned(),
            false,
        ),
    ];

    let mut prefix_inputs: Vec<String> = vec![
        "Text here.".to_owned(),
        "Text here... Next thing.".to_owned(),
        "Text here. Next".to_owned(),
        "Text here. Next ?".to_owned(),
        "Text here. more ideas".to_owned(),
        "Version 5.2. Next thing.".to_owned(),
        "Version 3. Next thing.".to_owned(),
        "Meet Dr. Jane Doe".to_owned(),
        "Run /doc. Start writing.".to_owned(),
        "I've installed 5.2 today. Next step.".to_owned(),
        "Run /read now. Next task.".to_owned(),
        "Run /agent:explain now. Next task.".to_owned(),
        "Run /folder/file now. Next task.".to_owned(),
        "Visit https://example.com/help? Next step.".to_owned(),
        "Visit example.org to continue. Next step.".to_owned(),
        "Write to user@example.org first. Next step.".to_owned(),
        "He said \"Work stopped. Start again.\"".to_owned(),
        "He said 'Work stopped. Start again.'".to_owned(),
        "He wrote `Work stopped. Start again.`".to_owned(),
        "One. Two words here.".to_owned(),
        "Two words. Next idea grows.".to_owned(),
    ];

    for neg in &inputs.negative {
        prefix_inputs.push(neg.clone());
        if let Some((left, right)) = neg.split_once(". ") {
            let left_dot = format!("{left}.");
            complete_inputs.push(left_dot.clone());
            boundary_cases.push((left_dot.clone(), right.to_owned(), false));
            boundary_cases.push((left_dot, right.to_owned(), true));
        }
    }

    for Sample { left, right, .. } in &inputs.samples {
        complete_inputs.push(left.clone());
        boundary_cases.push((left.clone(), right.clone(), false));
        boundary_cases.push((left.clone(), right.clone(), true));
        prefix_inputs.push(format!("{left} {right}"));
    }

    let py: Value = reference::load(
        include_str!("fixtures/reference/boundaries.json"),
        &json!({
            "complete": complete_inputs,
            "boundary": boundary_cases,
            "prefix": prefix_inputs,
        }),
    )?;

    let py_complete = py["complete"].as_array().context("complete array")?;
    assert_eq!(complete_inputs.len(), py_complete.len());
    for (text, expected) in complete_inputs.iter().zip(py_complete.iter()) {
        assert_eq!(
            complete(text),
            expected.as_bool().context("bool")?,
            "complete({text:?})"
        );
    }
    let py_boundary = py["boundary"].as_array().context("boundary array")?;
    assert_eq!(boundary_cases.len(), py_boundary.len());
    for ((left, right, committed), expected) in boundary_cases.iter().zip(py_boundary.iter()) {
        assert_eq!(
            boundary(left, right, *committed),
            expected.as_bool().context("bool")?,
            "boundary({left:?}, {right:?}, {committed})"
        );
    }
    let py_prefix = py["prefix"].as_array().context("prefix array")?;
    assert_eq!(prefix_inputs.len(), py_prefix.len());
    for (text, expected) in prefix_inputs.iter().zip(py_prefix.iter()) {
        assert_eq!(
            sentence_prefix(text),
            expected.as_str(),
            "sentence_prefix({text:?})"
        );
    }

    // Replay both historical cuts with join repairs, including their original audio offsets.
    let mut observed_cuts = std::collections::BTreeSet::new();
    for Sample {
        left,
        right,
        repair,
    } in inputs.samples
    {
        let Some(Repair {
            cut,
            end,
            reason,
            raw,
        }) = repair
        else {
            continue;
        };
        let inputs = Arc::new(Mutex::new(Vec::<String>::new()));
        let inputs_ref = Arc::clone(&inputs);
        let backend = Arc::new(FnBackend(
            move |text: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  _ctx: &CorrectionContext<'_>| {
                if let Ok(mut guard) = inputs_ref.lock() {
                    guard.push(text.to_owned());
                }
                Ok((text.to_owned(), CorrectionStatus::Ok))
            },
        ));
        let mut reader = Proofreader::with_backend(backend, Vec::new(), WritingProfile::Codex)?;
        reader.observe(&Update::commit(
            0,
            cut,
            left,
            Some(reason),
            SegmentStatus::Normal,
        ));
        reader.observe(&Update::preview(cut, cut + 320, &right));
        assert!(reader.wait_active(Duration::from_secs(2)));
        reader.observe(&Update::commit(
            cut,
            end,
            right,
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        let (final_text, status) = reader.apply(&raw, &[], WritingProfile::Codex);
        assert_eq!(final_text, raw);
        assert_eq!(status, CorrectionStatus::Ok);
        let recorded = match inputs.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        };
        assert_eq!(recorded.join(" "), raw);
        observed_cuts.insert((reason.as_str(), recorded.len()));
    }
    assert_eq!(
        observed_cuts,
        [("pause", 1usize), ("limit", 2usize)].into_iter().collect()
    );

    // Rejected crossing recovery with dependent prefix, and protected_value per-block fallback.
    {
        let responses = Arc::new(Mutex::new(vec![
            (
                "Keep all 3 records.".to_owned(),
                CorrectionStatus::ProtectedValue,
            ),
            ("Edited step.".to_owned(), CorrectionStatus::Ok),
            ("Actual ending.".to_owned(), CorrectionStatus::Ok),
        ]));
        let resp_ref = Arc::clone(&responses);
        let backend = Arc::new(FnBackend(
            move |_raw: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  _ctx: &CorrectionContext<'_>| {
                let mut guard = match resp_ref.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                if guard.is_empty() {
                    return Err(ProofreadError::new("exhausted"));
                }
                Ok(guard.remove(0))
            },
        ));
        let mut reader = Proofreader::with_backend(backend, Vec::new(), WritingProfile::Codex)?;
        let first = "Keep all 3 records.";
        let second = "Next step. Actual ending.";
        reader.observe(&Update::commit(
            0,
            320,
            first,
            Some(BoundaryReason::Pause),
            SegmentStatus::Normal,
        ));
        reader.observe(&Update::preview(320, 640, second));
        assert!(reader.wait_active(Duration::from_secs(2)));
        reader.observe(&Update::preview(320, 960, second));
        assert!(reader.parts().is_empty());
        reader.observe(&Update::commit(
            320,
            1280,
            second,
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        let raw = format!("{first} {second}");
        assert_eq!(
            reader.apply(&raw, &[], WritingProfile::Codex),
            (
                format!("{first} Edited step. Actual ending."),
                CorrectionStatus::Ok
            )
        );
        assert_eq!(
            reader
                .counters(CorrectionStatus::Ok)
                .protected_fallback_blocks,
            1
        );
    }

    // Per-block literal guard in CorrectionWindow turns a literal-mutating block into
    // `ProtectedValue` (preserving mixed output when another block succeeds), while
    // all-protected blocks fall back to `(raw, ProtectedValue)`.
    {
        let backend = Arc::new(FnBackend(
            |raw: &str,
             _terms: &[String],
             _profile: WritingProfile,
             _ctx: &CorrectionContext<'_>| {
                Ok((raw.to_uppercase(), CorrectionStatus::Ok))
            },
        ));
        let mut reader = Proofreader::with_backend(backend, Vec::new(), WritingProfile::Codex)?;
        reader.observe(&Update::commit(
            0,
            320,
            "Run /run now.",
            Some(BoundaryReason::Limit),
            SegmentStatus::Normal,
        ));
        reader.observe(&Update::commit(
            320,
            640,
            "First task.",
            Some(BoundaryReason::Pause),
            SegmentStatus::Normal,
        ));
        reader.observe(&Update::preview(640, 960, "Next task."));
        reader.observe(&Update::commit(
            640,
            1280,
            "Next task.",
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        let raw = "Run /run now. First task. Next task.";
        assert_eq!(
            reader.apply(raw, &[], WritingProfile::Codex),
            (
                "Run /run now. First task. NEXT TASK.".to_owned(),
                CorrectionStatus::Ok
            )
        );
        assert_eq!(
            reader
                .counters(CorrectionStatus::Ok)
                .protected_fallback_blocks,
            1
        );
    }
    {
        let backend = Arc::new(FnBackend(
            |raw: &str,
             _terms: &[String],
             _profile: WritingProfile,
             _ctx: &CorrectionContext<'_>| {
                Ok((raw.to_uppercase(), CorrectionStatus::Ok))
            },
        ));
        let mut reader = Proofreader::with_backend(backend, Vec::new(), WritingProfile::Codex)?;
        reader.observe(&Update::commit(
            0,
            320,
            "Use /run.",
            Some(BoundaryReason::Pause),
            SegmentStatus::Normal,
        ));
        reader.observe(&Update::preview(320, 640, "Run /doc."));
        reader.observe(&Update::commit(
            320,
            960,
            "Run /doc.",
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        let raw = "Use /run. Run /doc.";
        assert_eq!(
            reader.apply(raw, &[], WritingProfile::Codex),
            (raw.to_owned(), CorrectionStatus::ProtectedValue)
        );
    }

    // Clean vs Verbatim session gating: verbatim never schedules progressive early jobs.
    for (mode, correction, expect_progressive) in [
        (TranscriptionMode::Clean, true, true),
        (TranscriptionMode::Verbatim, true, false),
        (TranscriptionMode::Clean, false, false),
    ] {
        let clock = Arc::new(ManualClock::new(100, 0));
        let tracer = Arc::new(Tracer::disabled());
        let backend = Arc::new(FnBackend(
            |raw: &str,
             _terms: &[String],
             _profile: WritingProfile,
             _ctx: &CorrectionContext<'_>| {
                Ok((raw.to_uppercase(), CorrectionStatus::Ok))
            },
        ));
        let mut cfg = SessionConfig::new("gate");
        cfg.mode = mode;
        cfg.correction = correction;
        cfg.preview_ms = 20;
        cfg.first_preview_ms = Some(20);
        let mut events = Vec::new();
        let mut session = DictationSession::open(
            cfg,
            &BTreeMap::new(),
            |_m, _p, _t| {
                Ok(FnRecognizer(|_pcm: &[u8], _final: bool| {
                    Ok(DecodedSegment::normal("Text here. Next task."))
                }))
            },
            Some(backend as Arc<dyn ProofreadBackend>),
            None,
            None::<fn(u32) -> Result<Segmenter, StreamError>>,
            clock as Arc<dyn Clock>,
            tracer,
            |ev| events.push(ev),
        )?;
        let loud = pcm_samples(800, FRAME);
        session.push_packet(&loud, true, None, |ev| events.push(ev))?;
        session.push_packet(&loud, true, None, |ev| events.push(ev))?;
        session.finish(None, |ev| events.push(ev))?;

        let final_ev = events.iter().find_map(|ev| match ev {
            SessionEvent::Final {
                text,
                early_jobs,
                progressive,
                ..
            } => Some((text.as_str(), *early_jobs, *progressive)),
            _ => None,
        });
        let (final_text, early_jobs, progressive) = final_ev.context("missing final event")?;
        if correction {
            assert_eq!(final_text, "TEXT HERE. NEXT TASK.");
        } else {
            assert_eq!(final_text, "Text here. Next task.");
        }
        assert_eq!(progressive.is_some(), expect_progressive);
        assert_eq!(early_jobs, usize::from(expect_progressive));
    }
    Ok(())
}

// ===========================================================================
// Axis 6: Deadlines, fallbacks, session cleanup, and `lexis_trace` diagnostics
// ===========================================================================

#[test]
fn differential_deadlines_session_isolation_and_diagnostics() -> Result<()> {
    // 1. Final ASR does NOT consume the 15-second post-`raw` proofreading deadline.
    for mode in [TranscriptionMode::Verbatim, TranscriptionMode::Clean] {
        let clock = Arc::new(ManualClock::new(100, 100_000));
        let asr_clock = Arc::clone(&clock);
        let gen_clock = Arc::clone(&clock);
        let raw_seen_before_deadline = Arc::new(AtomicBool::new(false));
        let raw_flag = Arc::clone(&raw_seen_before_deadline);

        let backend = Arc::new(FnBackend(
            move |_raw: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  ctx: &CorrectionContext<'_>| {
                assert_eq!(
                    ctx.deadline(),
                    Some(Duration::from_secs(110) + RELEASE_DURATION)
                );
                gen_clock.set_mono_ms(124_000);
                assert!(!ctx.stopped());
                Ok(("edited".to_owned(), CorrectionStatus::Ok))
            },
        ));

        let mut cfg = SessionConfig::new("deadline-asr");
        cfg.mode = mode;
        cfg.correction = true;
        let mut events = Vec::new();
        let mut session = DictationSession::open(
            cfg,
            &BTreeMap::new(),
            |_m, _p, _t| {
                let clk = Arc::clone(&asr_clock);
                Ok(FnRecognizer(move |_pcm: &[u8], final_decode: bool| {
                    if final_decode {
                        clk.set_mono_ms(110_000);
                    }
                    Ok(DecodedSegment::normal("text"))
                }))
            },
            Some(backend as Arc<dyn ProofreadBackend>),
            None,
            None::<fn(u32) -> Result<Segmenter, StreamError>>,
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::new(Tracer::disabled()),
            |ev| events.push(ev),
        )?;
        let win = session.window().context("window")?;
        session.push_audio_chunk(&pcm_samples(500, FRAME), true, None, |ev| events.push(ev))?;
        session.finish(None, |ev| {
            if matches!(ev, SessionEvent::Raw { .. }) && win.deadline().is_none() {
                raw_flag.store(true, Ordering::Release);
            }
            events.push(ev);
        })?;
        assert!(raw_seen_before_deadline.load(Ordering::Acquire));
        let final_ev = events.iter().find_map(|ev| match ev {
            SessionEvent::Final { text, status, .. } => Some((text.as_str(), *status)),
            _ => None,
        });
        assert_eq!(final_ev, Some(("edited", CorrectionStatus::Ok)));
    }

    // 2. Superseded prefix stops ONLY the obsolete job; session window remains alive.
    {
        let clock = Arc::new(ManualClock::new(100, 100_000));
        let started = Arc::new(Signal::new());
        let next_token = Arc::new(Signal::new());
        let stopped_obsolete = Arc::new(Signal::new());
        let s_start = Arc::clone(&started);
        let s_next = Arc::clone(&next_token);
        let s_stop = Arc::clone(&stopped_obsolete);
        let raw = "Revised sentence. Next task.";

        let backend = Arc::new(FnBackend(
            move |text: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  ctx: &CorrectionContext<'_>| {
                assert!(!ctx.stopped());
                if text == "First sentence." {
                    s_start.set();
                    assert!(s_next.wait(Duration::from_secs(2)));
                    assert_eq!(ctx.stop_reason(), Some(StopReason::Superseded));
                    s_stop.set();
                    return Ok(("Discarded.".to_owned(), CorrectionStatus::Ok));
                }
                assert!(s_stop.is_set());
                assert_eq!(text, raw);
                assert_eq!(ctx.deadline(), Some(Duration::from_secs(115)));
                Ok((
                    "Updated sentence. Next task.".to_owned(),
                    CorrectionStatus::Ok,
                ))
            },
        ));
        let window = Arc::new(CorrectionWindow::new(
            backend,
            Arc::clone(&clock) as Arc<dyn Clock>,
            None,
        ));
        let mut reader = Proofreader::new(Arc::clone(&window), Vec::new(), WritingProfile::Codex)?;
        reader.observe(&Update::preview(0, 320, "First sentence. Next task"));
        reader.observe(&Update::preview(0, 640, "First sentence. Next task."));
        assert!(started.wait(Duration::from_secs(2)));
        window.release();
        clock.set_mono_ms(114_000);
        reader.observe(&Update::commit(
            0,
            960,
            raw,
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        assert!(!window.stopped());
        next_token.set();
        assert_eq!(
            reader.apply(raw, &[], WritingProfile::Codex),
            (
                "Updated sentence. Next task.".to_owned(),
                CorrectionStatus::Ok
            )
        );
        assert_eq!(reader.counters(CorrectionStatus::Ok).prefix_rejected, 1);
    }

    // 3. Cancellation after finish (watched abort during final ASR and during correction)
    //    must discard results and leave a subsequent same-ID session completely isolated.
    {
        let clock = Arc::new(ManualClock::new(100, 0));
        let sink = Arc::new(VecSink::new());
        let tracer = Arc::new(Tracer::new(
            TraceConfig::until(200),
            Arc::clone(&clock) as Arc<dyn TraceClock>,
            Arc::clone(&sink) as Arc<dyn TraceSink>,
        ));

        let backend = Arc::new(FnBackend(
            |raw: &str, terms: &[String], _profile: WritingProfile, ctx: &CorrectionContext<'_>| {
                assert!(!ctx.stopped());
                Ok((
                    format!("{}:{}", terms.join(","), raw.to_uppercase()),
                    CorrectionStatus::Ok,
                ))
            },
        ));

        // First session cancels via window during final ASR -> no Raw, no Final, EndCancelled.
        let mut cfg1 = SessionConfig::new("same");
        cfg1.dictionary = vec!["secret-old".to_owned()];
        cfg1.correction = true;
        let window_holder: Arc<Mutex<Option<Arc<CorrectionWindow>>>> = Arc::new(Mutex::new(None));
        let wh_dec = Arc::clone(&window_holder);
        let mut events1 = Vec::new();
        let mut sess1 = DictationSession::open(
            cfg1,
            &BTreeMap::new(),
            |_m, _p, _t| {
                let wh = Arc::clone(&wh_dec);
                Ok(FnRecognizer(move |_pcm: &[u8], final_decode: bool| {
                    if final_decode
                        && let Ok(guard) = wh.lock()
                        && let Some(w) = guard.as_ref()
                    {
                        w.cancel();
                    }
                    Ok(DecodedSegment::normal("stale-asr-text"))
                }))
            },
            Some(Arc::clone(&backend) as Arc<dyn ProofreadBackend>),
            None,
            None::<fn(u32) -> Result<Segmenter, StreamError>>,
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&tracer),
            |ev| events1.push(ev),
        )?;
        if let Ok(mut guard) = window_holder.lock() {
            *guard = sess1.window();
        }
        sess1.push_audio_chunk(&pcm_samples(600, FRAME), true, None, |ev| events1.push(ev))?;
        sess1.finish(None, |ev| events1.push(ev))?;
        drop(sess1);

        assert!(
            !events1
                .iter()
                .any(|e| matches!(e, SessionEvent::Raw { .. } | SessionEvent::Final { .. }))
        );
        assert!(matches!(
            events1.last(),
            Some(SessionEvent::EndCancelled { id }) if id == "same"
        ));

        // Second session cancels cooperatively via watched abort DURING post-`raw` correction ->
        // `Raw` is emitted, NO `Final` is emitted, and `EndCancelled` terminates the session.
        {
            let corr_started = Arc::new(Signal::new());
            let corr_started_bg = Arc::clone(&corr_started);
            let corr_aborted = Arc::new(AtomicBool::new(false));
            let corr_aborted_bg = Arc::clone(&corr_aborted);
            let blocking_backend = Arc::new(FnBackend(
                move |_raw: &str,
                      _terms: &[String],
                      _profile: WritingProfile,
                      ctx: &CorrectionContext<'_>| {
                    corr_started_bg.set();
                    if ctx.wait_cancelled(Duration::from_secs(2)) {
                        corr_aborted_bg.store(true, Ordering::Release);
                    }
                    Ok(("stale-post-raw-edit".to_owned(), CorrectionStatus::Ok))
                },
            ));
            let mut cfg_mid = SessionConfig::new("same");
            cfg_mid.dictionary = vec!["secret-post-raw".to_owned()];
            cfg_mid.correction = true;
            let mut events_mid = Vec::new();
            let mut sess_mid = DictationSession::open(
                cfg_mid,
                &BTreeMap::new(),
                |_m, _p, _t| {
                    Ok(FnRecognizer(|_pcm: &[u8], _| {
                        Ok(DecodedSegment::normal("stale-post-raw-text"))
                    }))
                },
                Some(blocking_backend as Arc<dyn ProofreadBackend>),
                None,
                None::<fn(u32) -> Result<Segmenter, StreamError>>,
                Arc::clone(&clock) as Arc<dyn Clock>,
                Arc::clone(&tracer),
                |ev| events_mid.push(ev),
            )?;
            let win_mid = sess_mid.window().context("missing correction window")?;
            let aborter = thread::spawn(move || {
                if corr_started.wait(Duration::from_secs(2)) {
                    win_mid.cancel();
                }
            });
            sess_mid.push_audio_chunk(&pcm_samples(600, FRAME), true, None, |ev| {
                events_mid.push(ev)
            })?;
            sess_mid.finish(None, |ev| events_mid.push(ev))?;
            assert!(aborter.join().is_ok());
            drop(sess_mid);

            assert!(corr_aborted.load(Ordering::Acquire));
            assert!(events_mid.iter().any(
                |e| matches!(e, SessionEvent::Raw { text, .. } if text == "stale-post-raw-text")
            ));
            assert!(
                !events_mid
                    .iter()
                    .any(|e| matches!(e, SessionEvent::Final { .. }))
            );
            assert!(matches!(
                events_mid.last(),
                Some(SessionEvent::EndCancelled { id }) if id == "same"
            ));
        }

        // Third session with identical ID and disjoint dictionary.
        let mut cfg2 = SessionConfig::new("same");
        cfg2.dictionary = vec!["fresh".to_owned()];
        cfg2.correction = true;
        let mut events2 = Vec::new();
        let mut sess2 = DictationSession::open(
            cfg2,
            &BTreeMap::new(),
            |_m, _p, _t| {
                Ok(FnRecognizer(|_pcm: &[u8], _| {
                    Ok(DecodedSegment::normal("hello"))
                }))
            },
            Some(backend as Arc<dyn ProofreadBackend>),
            None,
            None::<fn(u32) -> Result<Segmenter, StreamError>>,
            Arc::clone(&clock) as Arc<dyn Clock>,
            Arc::clone(&tracer),
            |ev| events2.push(ev),
        )?;
        sess2.push_audio_chunk(&pcm_samples(600, FRAME), true, None, |ev| events2.push(ev))?;
        sess2.finish(None, |ev| events2.push(ev))?;
        let final2 = events2.iter().find_map(|ev| match ev {
            SessionEvent::Final { text, status, .. } => Some((text.as_str(), *status)),
            _ => None,
        });
        assert_eq!(final2, Some(("fresh:HELLO", CorrectionStatus::Ok)));

        // Content-free guarantee across all emitted trace lines.
        let all_traces = sink.lines().join("\n");
        for secret in [
            "secret-old",
            "stale-asr-text",
            "secret-post-raw",
            "stale-post-raw-text",
            "stale-post-raw-edit",
            "fresh",
            "hello",
            "same",
        ] {
            assert!(
                !all_traces.contains(secret),
                "leaked {secret:?} in traces: {all_traces}"
            );
        }
    }

    // 4. Differential check of `lexis_trace` schemas, word-bounded hits, token budgets,
    //    validation, round_tenths, and the `LEXIS_TRACE_UNTIL` window.
    let budget_owned: Vec<String> = vec![
        String::new(),
        "a".to_owned(),
        "ab".to_owned(),
        "abc".to_owned(),
        "Bonjour.".to_owned(),
        "é".repeat(300),
        "a".repeat(3000),
    ];

    let word_bound_cases = vec![
        ("private-sentinel", "private-sentinel"),
        ("private-sentinel", "ate"),
        ("strasse und gross", "straße"),
        ("\u{13a0}", "\u{ab70}"),
        ("\u{ab70}", "\u{13a0}"),
        ("\u{13f0}", "\u{13f8}"),
        ("\u{13f8}", "\u{13f0}"),
        ("run /doc. now", "/doc"),
        ("a/doc now", "/doc"),
        ("10 m² test", "m²"),
    ];

    let validate_cases = vec![
        ("Keep 42", "  Keep 42.  ", Some("stop")),
        ("Keep 42", "Keep 43.", Some("stop")),
        ("\u{0378}/doc", "\u{0378}", Some("stop")),
        ("Keep 42", "   ", Some("stop")),
        ("Keep 42", "ok\u{fffd}", Some("stop")),
        ("Keep 42", "partial", Some("length")),
        ("Keep 42", "partial", None),
    ];

    let round_tenths_cases: Vec<f64> = vec![
        0.0,
        -0.0,
        -0.01,
        0.05,
        Duration::from_micros(50).as_secs_f64() * 1000.0,
        0.15,
        0.25,
        0.35,
        0.45,
        0.55,
        0.65,
        0.75,
        0.85,
        0.95,
        12.55,
        1234.45,
        -0.05,
        -0.15,
        1e-20,
        -1e-20,
        1e15 + 0.15,
    ];

    let until_4300 = format!("{}200", "0".repeat(4_297));
    let until_4300_underscored_ok = format!("{}1_01", "0".repeat(4_297));
    let until_4301 = format!("{}200", "0".repeat(4_298));
    let until_4300_underscored = format!("1_{}", "0".repeat(4_299));
    let until_values: Vec<String> = vec![
        "0".to_owned(),
        "100".to_owned(),
        "101".to_owned(),
        "86500".to_owned(),
        "86501".to_owned(),
        "invalid".to_owned(),
        "1_01".to_owned(),
        "+101".to_owned(),
        " 101\n".to_owned(),
        "1__0".to_owned(),
        "_1".to_owned(),
        "1_".to_owned(),
        "1000000000000000000000000000000".to_owned(),
        "-5".to_owned(),
        "\u{0661}\u{0660}\u{0661}".to_owned(),
        "\u{001c}200".to_owned(),
        "200\u{001d}".to_owned(),
        "\u{001e}200".to_owned(),
        "\u{001f}200".to_owned(),
        until_4300,
        until_4300_underscored_ok,
        until_4301,
        until_4300_underscored,
    ];
    let py: Value = reference::load(
        include_str!("fixtures/reference/diagnostics.json"),
        &json!({
            "budgets": budget_owned,
            "word_bounds": word_bound_cases,
            "validate": validate_cases,
            "round_tenths_bits": round_tenths_cases.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "until_values": until_values,
        }),
    )?;

    let py_budgets = py["budgets"].as_array().context("budgets")?;
    assert_eq!(budget_owned.len(), py_budgets.len());
    for (raw, expected) in budget_owned.iter().zip(py_budgets.iter()) {
        assert_eq!(
            json!([estimated_input_tokens(raw), proofread_token_budget(raw)]),
            *expected
        );
    }

    let py_word_bounds = py["word_bounds"].as_array().context("word_bounds")?;
    assert_eq!(word_bound_cases.len(), py_word_bounds.len());
    for ((text, term), expected) in word_bound_cases.iter().zip(py_word_bounds.iter()) {
        let folded_text = py_casefold(text);
        let folded_term = py_casefold(term.trim());
        assert_eq!(
            contains_word_bounded(&folded_text, &folded_term),
            expected.as_bool().context("bool")?,
            "word_bound({text:?}, {term:?})"
        );
    }

    let py_validate = py["validate"].as_array().context("validate")?;
    assert_eq!(validate_cases.len(), py_validate.len());
    for ((raw, out_str, reason), expected) in validate_cases.iter().zip(py_validate.iter()) {
        let (text, status, len_stop) = validate_correction_output(raw, out_str, *reason);
        assert_eq!(
            json!([text, status.as_str(), len_stop]),
            *expected,
            "validate({raw:?}, {out_str:?}, {reason:?})"
        );
    }

    let py_round_tenths = py["round_tenths_bits"]
        .as_array()
        .context("round_tenths_bits")?;
    assert_eq!(round_tenths_cases.len(), py_round_tenths.len());
    for (&val, expected) in round_tenths_cases.iter().zip(py_round_tenths.iter()) {
        let py_bits = expected.as_u64().context("round_tenths_bits u64")?;
        assert_eq!(
            round_tenths(val).to_bits(),
            py_bits,
            "round_tenths({val:?})"
        );
    }

    let py_trace_enabled = py["trace_enabled"].as_array().context("trace_enabled")?;
    assert_eq!(until_values.len(), py_trace_enabled.len());
    for (until_str, expected) in until_values.iter().zip(py_trace_enabled.iter()) {
        let cfg = TraceConfig::parse(until_str);
        assert_eq!(
            cfg.enabled_at(100.0),
            expected.as_bool().context("bool")?,
            "until={until_str:?}"
        );
    }

    // Reproduce the exact trace sequence in Rust and compare each recorded event.
    struct MicroClock(AtomicU64);
    impl TraceClock for MicroClock {
        fn now_epoch_secs(&self) -> f64 {
            100.0
        }
        fn now_monotonic(&self) -> Duration {
            Duration::from_micros(self.0.load(Ordering::Acquire))
        }
    }
    let mclock = Arc::new(MicroClock(AtomicU64::new(10_000_000)));
    let msink = Arc::new(VecSink::new());
    let mtracer = Arc::new(Tracer::new(
        TraceConfig::until(200),
        Arc::clone(&mclock) as Arc<dyn TraceClock>,
        Arc::clone(&msink) as Arc<dyn TraceSink>,
    ));
    let dec_mclock = Arc::clone(&mclock);
    let mut mtimings = Timings::new(
        FnRecognizer(move |_pcm: &[u8], _final: bool| {
            dec_mclock.0.fetch_add(12_500, Ordering::AcqRel);
            Ok(DecodedSegment {
                text: String::new(),
                valid: true,
                status: SegmentStatus::Normal,
                verified_tokens: 3,
            })
        }),
        &[
            "private-sentinel".to_owned(),
            "ate".to_owned(),
            "Straße".to_owned(),
        ],
        Arc::clone(&mtracer),
    );
    mclock.0.store(10_250_400, Ordering::Release);
    mtimings.observe(&Update::preview(0, 320, "private-sentinel"));
    let _ = mtimings.decode(&[0, 1], true)?;
    mtimings.observe(&Update::commit(
        0,
        1234,
        "private-sentinel STRASSE.",
        Some(BoundaryReason::Pause),
        SegmentStatus::RetriedEmpty,
    ));
    mtimings.observe(&Update::commit(
        1234,
        2468,
        "suite minuscule",
        Some(BoundaryReason::Release),
        SegmentStatus::Normal,
    ));
    let mut gen_rec = Generation::start(&mtracer);
    gen_rec.input_tokens = 10;
    gen_rec.prompt_tokens = 120;
    gen_rec.budget = 64;
    gen_rec.output_tokens = 64;
    gen_rec.usage_reported = true;
    gen_rec.length_stop = true;
    mclock.0.fetch_add(45_600, Ordering::AcqRel);
    gen_rec.finish(&mtracer, "incomplete", false);
    mtracer.log_decode("graph", 3);
    mtracer.log_end(&EndTrace {
        review: false,
        status: "ok",
        correction_ms: 45.6,
        retries: mtimings.retries(),
        early_jobs: 0,
        progressive: None,
    });
    mtracer.log_cancel();

    let rust_trace_events = msink.events()?;
    assert_eq!(json!(rust_trace_events), py["trace_events"]);

    // Also verify GenerationStats recorded through CorrectionWindow::apply_checked.
    let wclock = Arc::new(ManualClock::new(100, 1000));
    let wsink = Arc::new(VecSink::new());
    let wtracer = Arc::new(Tracer::new(
        TraceConfig::until(200),
        Arc::clone(&wclock) as Arc<dyn TraceClock>,
        Arc::clone(&wsink) as Arc<dyn TraceSink>,
    ));
    let wbackend = Arc::new(FnBackend(
        |_raw: &str, _terms: &[String], _profile: WritingProfile, ctx: &CorrectionContext<'_>| {
            ctx.record_generation(GenerationStats {
                input_tokens: 4,
                prompt_tokens: 120,
                budget: 64,
                output_tokens: 2,
                usage_reported: true,
                length_stop: false,
            });
            Ok(("Edited.".to_owned(), CorrectionStatus::Ok))
        },
    ));
    let window = CorrectionWindow::new(wbackend, wclock as Arc<dyn Clock>, Some(wtracer));
    assert_eq!(
        window.apply("raw", &[], WritingProfile::Codex),
        ("Edited.".to_owned(), CorrectionStatus::Ok)
    );
    let wevents = wsink.events()?;
    assert_eq!(wevents.len(), 1);
    assert_eq!(wevents[0]["lexis_trace"], "correction");
    assert_eq!(wevents[0]["cause"], "ok");
    assert_eq!(wevents[0]["prompt_tokens"], 120);
    assert_eq!(wevents[0]["output_tokens"], 2);
    assert_eq!(wevents[0]["usage_reported"], true);
    Ok(())
}

#[test]
fn differential_proofreader_state_machine_scenarios() -> Result<()> {
    // Each scenario defines a sequence of updates (with optional sync-wait flag after an update),
    // scripted backend responses, and the final `raw` string passed to `apply()`.
    let scenarios = json!([
        {
            "name": "prefix_reuse_on_two_stable_previews",
            "events": [
                {"kind": "preview", "start": 0, "end": 320, "text": "Text here. Second draft", "wait": false},
                {"kind": "preview", "start": 0, "end": 640, "text": "Text here. Second draft grows.", "wait": true},
                {"kind": "preview", "start": 0, "end": 960, "text": "Text here. Another wrong ending.", "wait": false},
                {"kind": "commit", "start": 0, "end": 1280, "text": "Text here. Actual ending.", "reason": "release", "wait": false}
            ],
            "responses": [["Edited text.", "ok"], ["Actual ending.", "ok"]],
            "raw": "Text here. Actual ending."
        },
        {
            "name": "single_speculative_replacement_per_segment",
            "events": [
                {"kind": "preview", "start": 0, "end": 320, "text": "Text here. Second draft", "wait": false},
                {"kind": "preview", "start": 0, "end": 640, "text": "Text here. Second draft grows.", "wait": true},
                {"kind": "preview", "start": 0, "end": 960, "text": "Text here, now longer. Next item", "wait": false},
                {"kind": "preview", "start": 0, "end": 1280, "text": "Text here, now longer. Next item grows.", "wait": true},
                {"kind": "preview", "start": 0, "end": 1600, "text": "Third choice. Next item.", "wait": false},
                {"kind": "preview", "start": 0, "end": 1920, "text": "Third choice. Next item.", "wait": false},
                {"kind": "commit", "start": 0, "end": 2240, "text": "Text here, now longer. Confirmed ending.", "reason": "release", "wait": false}
            ],
            "responses": [["Text here.", "ok"], ["Text here, now longer.", "ok"], ["Confirmed ending.", "ok"]],
            "raw": "Text here, now longer. Confirmed ending."
        },
        {
            "name": "rejected_crossing_and_dependent_prefix_rollback",
            "events": [
                {"kind": "commit", "start": 0, "end": 320, "text": "First sentence.", "reason": "pause", "wait": false},
                {"kind": "preview", "start": 320, "end": 640, "text": "This continues. More text", "wait": true},
                {"kind": "preview", "start": 320, "end": 960, "text": "This continues. More text", "wait": true},
                {"kind": "commit", "start": 320, "end": 1280, "text": "this continues. Actual ending.", "reason": "release", "wait": false}
            ],
            "responses": [["Obsolete.", "ok"], ["Obsolete prefix.", "ok"], ["First sentence. this continues. Actual ending.", "ok"]],
            "raw": "First sentence. this continues. Actual ending."
        },
        {
            "name": "protected_fallback_block_preserves_other_edits",
            "events": [
                {"kind": "commit", "start": 0, "end": 320, "text": "Keep all 3 records.", "reason": "pause", "wait": false},
                {"kind": "preview", "start": 320, "end": 640, "text": "Next step. Actual ending.", "wait": true},
                {"kind": "preview", "start": 320, "end": 960, "text": "Next step. Actual ending.", "wait": true},
                {"kind": "commit", "start": 320, "end": 1280, "text": "Next step. Actual ending.", "reason": "release", "wait": false}
            ],
            "responses": [["Keep all 3 records.", "protected_value"], ["Edited step.", "ok"], ["Actual ending.", "ok"]],
            "raw": "Keep all 3 records. Next step. Actual ending."
        },
        {
            "name": "review_blocks_all_work",
            "events": [
                {"kind": "commit", "start": 0, "end": 320, "text": "First.", "reason": "pause", "wait": false},
                {"kind": "review", "start": 320, "end": 640, "text": "", "reason": "release", "wait": false},
                {"kind": "preview", "start": 640, "end": 960, "text": "Next sentence.", "wait": false}
            ],
            "responses": [],
            "raw": "First."
        }
    ]);

    let py: Value = reference::load(
        include_str!("fixtures/reference/proofreader.json"),
        &json!({"scenarios": scenarios}),
    )?;
    let py_rows = py.as_array().context("proofreader scenarios array")?;
    let sc_list = scenarios.as_array().context("scenarios")?;
    assert_eq!(sc_list.len(), py_rows.len());

    for (sc, expected) in sc_list.iter().zip(py_rows.iter()) {
        let name = sc["name"].as_str().context("name")?;
        let raw = sc["raw"].as_str().context("raw")?;
        let calls = Arc::new(Mutex::new(Vec::<String>::new()));
        let responses: Vec<(String, CorrectionStatus)> = sc["responses"]
            .as_array()
            .context("responses")?
            .iter()
            .map(|item| {
                let text = item[0].as_str().unwrap_or("").to_owned();
                let status = match item[1].as_str().unwrap_or("") {
                    "ok" => CorrectionStatus::Ok,
                    "protected_value" => CorrectionStatus::ProtectedValue,
                    "invalid" => CorrectionStatus::Invalid,
                    "incomplete" => CorrectionStatus::Incomplete,
                    _ => CorrectionStatus::Unavailable,
                };
                (text, status)
            })
            .collect();
        let resp_queue = Arc::new(Mutex::new(responses));
        let calls_ref = Arc::clone(&calls);
        let resp_ref = Arc::clone(&resp_queue);

        let backend = Arc::new(FnBackend(
            move |text: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  _ctx: &CorrectionContext<'_>| {
                if let Ok(mut g) = calls_ref.lock() {
                    g.push(text.to_owned());
                }
                let mut q = match resp_ref.lock() {
                    Ok(g) => g,
                    Err(p) => p.into_inner(),
                };
                if q.is_empty() {
                    return Err(ProofreadError::new("no response"));
                }
                Ok(q.remove(0))
            },
        ));

        let mut reader = Proofreader::with_backend(backend, Vec::new(), WritingProfile::Codex)?;
        for ev in sc["events"].as_array().context("events")? {
            let kind = match ev["kind"].as_str().context("kind")? {
                "preview" => UpdateKind::Preview,
                "commit" => UpdateKind::Commit,
                "review" => UpdateKind::Review,
                _ => UpdateKind::End,
            };
            let reason = match ev["reason"].as_str() {
                Some("pause") => Some(BoundaryReason::Pause),
                Some("limit") => Some(BoundaryReason::Limit),
                Some("release") => Some(BoundaryReason::Release),
                _ => None,
            };
            let update = Update {
                kind,
                start: ev["start"].as_u64().context("start")? as usize,
                end: ev["end"].as_u64().context("end")? as usize,
                text: ev["text"].as_str().context("text")?.to_owned(),
                reason,
                status: if kind == UpdateKind::Review {
                    SegmentStatus::Unresolved
                } else {
                    SegmentStatus::Normal
                },
            };
            reader.observe(&update);
            if ev["wait"].as_bool() == Some(true) {
                assert!(
                    reader.wait_active(Duration::from_secs(2)),
                    "timeout in {name}"
                );
            }
        }
        let (text, status) = reader.apply(raw, &[], WritingProfile::Codex);
        let counters = reader.counters(status);
        let recorded_calls = match calls.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        };
        let actual = json!({
            "text": text,
            "status": status.as_str(),
            "calls": recorded_calls,
            "counters": {
                "early_jobs": counters.early_jobs,
                "prefix_attempts": counters.prefix_attempts,
                "prefix_reused": counters.prefix_reused,
                "prefix_rejected": counters.prefix_rejected,
                "protected_fallback_blocks": counters.protected_fallback_blocks,
            },
        });
        assert_eq!(actual, *expected, "scenario {name}");
    }
    Ok(())
}

// ===========================================================================
// Axis 7: Exhaustive Unicode 1,112,064 scalar-value parity + Astra regressions
// ===========================================================================

#[test]
fn differential_unicode_exhaustive_all_scalar_values_and_regressions() -> Result<()> {
    // The verified request includes the full eight-bit mask and every non-identity
    // casefold mapping. A change to any scalar invalidates the reference digest.
    let mut rle: Vec<[u32; 3]> = Vec::new();
    let mut casefolds: BTreeMap<String, String> = BTreeMap::new();
    let mut buf = [0u8; 4];

    for cp in 0u32..=0x10_FFFF {
        let Some(ch) = char::from_u32(cp) else {
            continue;
        };
        let mut mask = 0u32;
        if is_py_decimal(ch) {
            mask |= 1 << 0;
        }
        if is_py_alpha(ch) {
            mask |= 1 << 1;
        }
        if is_py_alnum(ch) {
            mask |= 1 << 2;
        }
        if is_py_word(ch) {
            mask |= 1 << 3;
        }
        if is_py_whitespace(ch) {
            mask |= 1 << 4;
        }
        if is_py_printable(ch) {
            mask |= 1 << 5;
        }
        if is_unicode_assigned(ch) {
            mask |= 1 << 6;
        }
        if is_py_lower(ch) {
            mask |= 1 << 7;
        }
        if let Some(last) = rle.last_mut()
            && last[1] + 1 == cp
            && last[2] == mask
        {
            last[1] = cp;
        } else {
            rle.push([cp, cp, mask]);
        }

        let s: &str = ch.encode_utf8(&mut buf);
        let folded = py_casefold(s);
        if folded != s {
            casefolds.insert(cp.to_string(), folded);
        }
    }

    let cherokee_pairs = [
        ("\u{13a0}", "\u{ab70}"),
        ("\u{ab70}", "\u{13a0}"),
        ("\u{13f0}", "\u{13f8}"),
        ("\u{13f8}", "\u{13f0}"),
    ];

    let py: Value = reference::load(
        include_str!("fixtures/reference/unicode.json"),
        &json!({
            "rle": rle,
            "casefolds": casefolds,
            "cherokee_pairs": cherokee_pairs,
        }),
    )?;

    let scalars: u32 = rle.iter().map(|[first, last, _]| last - first + 1).sum();
    assert_eq!(scalars, 1_112_064);
    assert_eq!(py["checked"].as_u64(), Some(u64::from(scalars)));
    assert_eq!(
        py["assigned_mismatches"].as_array().map(Vec::len),
        Some(0),
        "assigned Unicode mismatches: {}",
        py["assigned_mismatches"]
    );
    assert_eq!(
        py["non_cn_diffs"].as_array().map(Vec::len),
        Some(0),
        "non-Cn Unicode diffs: {}",
        py["non_cn_diffs"]
    );

    // U+0378 is unassigned (`Cn`) in both Unicode 17 and ICU4X 2.4.0 (Unicode 18):
    // non-printable, rejected by parse_profiles, and does not suppress `(?<!\w)/doc`.
    assert_eq!(py["u0378_printable"].as_bool(), Some(false));
    assert!(!is_unicode_assigned('\u{0378}'));
    assert!(!is_py_printable('\u{0378}'));
    assert!(!is_py_word('\u{0378}'));
    assert!(parse_profiles(r#"{"codex":["\u0378"]}"#).is_err());
    assert_eq!(
        validate_correction_output("\u{0378}/doc", "\u{0378}", Some("stop")),
        (
            "\u{0378}/doc".to_owned(),
            CorrectionStatus::ProtectedValue,
            false
        )
    );

    // U+0558 is newly assigned as a Letter in ICU4X 2.4.0 (Unicode 18.0); any
    // divergence against an older Python Unicode database (where it is `Cn`) is
    // accounted for by the documented assigned-in-both parity scope above.
    assert!(is_unicode_assigned('\u{0558}'));
    assert!(is_py_alpha('\u{0558}'));
    assert!(is_py_word('\u{0558}'));
    if py["u0558_category"].as_str() == Some("Cn") {
        assert!(py["unassigned_diffs"].as_u64().unwrap_or(0) > 0);
    }

    // U+0295 was reclassified in Unicode 17.0 (UAX #44 Revision 36) from `Ll`
    // (Unicode 15.0 / Python 3.12) to `Lo` (Unicode 17.0 / Python 3.15 and
    // ICU4X 2.4.0 / Unicode 18.0). Verify both `is_py_lower` and
    // `Timings::observe` `broken_join` non-vacuously.
    assert!(!is_py_lower('\u{0295}'));
    let py_u0295_islower = py["u0295_islower"].as_bool().context("u0295_islower")?;
    assert_eq!(
        py["u0295_broken_join"].as_bool(),
        Some(py_u0295_islower),
        "Python broken_join must match Python islower() for U+0295"
    );
    match py["u0295_category"].as_str() {
        Some("Ll") => {
            assert_eq!(py["u0295_reclass_diff"].as_bool(), Some(true));
            assert!(py_u0295_islower);
        }
        Some("Lo") => {
            assert_eq!(py["u0295_reclass_diff"].as_bool(), Some(false));
            assert!(!py_u0295_islower);
        }
        other => anyhow::bail!("unexpected Python category for U+0295: {other:?}"),
    }
    {
        let clock = Arc::new(ManualClock::new(100, 0));
        let sink = Arc::new(VecSink::new());
        let tracer = Arc::new(Tracer::new(
            TraceConfig::until(200),
            clock as Arc<dyn TraceClock>,
            Arc::clone(&sink) as Arc<dyn TraceSink>,
        ));
        let mut timings = Timings::new(
            FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal(String::new()))),
            &[],
            tracer,
        );
        timings.observe(&Update::commit(
            0,
            320,
            "First.",
            Some(BoundaryReason::Pause),
            SegmentStatus::Normal,
        ));
        timings.observe(&Update::commit(
            320,
            640,
            "\u{0295}next",
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        let events = sink.events()?;
        let segs: Vec<&Value> = events
            .iter()
            .filter(|ev| ev["lexis_trace"] == "segment")
            .collect();
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[1]["broken_join"], json!(false));
    }

    // Spot-check re.UNICODE \w parity on code points assigned (or unassigned) in both DBs.
    let re_spot_chars = [
        '\u{0378}', '\u{0558}', '_', '\u{203f}', '\u{00b2}', '\u{13a0}', '\u{ab70}',
    ];
    let py_re_spot = py["re_word_spot"].as_array().context("re_word_spot")?;
    assert_eq!(re_spot_chars.len(), py_re_spot.len());
    for (ch, expected) in re_spot_chars.iter().zip(py_re_spot.iter()) {
        if *ch == '\u{0558}' && py["u0558_category"].as_str() == Some("Cn") {
            continue;
        }
        assert_eq!(is_py_word(*ch), expected.as_bool().context("bool")?);
    }

    // Cherokee bidirectional deduplication in with_profile and hit counting in Timings.
    let py_cherokee_wp = py["cherokee_wp"].as_array().context("cherokee_wp")?;
    assert_eq!(cherokee_pairs.len(), py_cherokee_wp.len());
    for ((term, addition), expected) in cherokee_pairs.iter().zip(py_cherokee_wp.iter()) {
        let merged = with_profile(&[(*term).to_owned()], &[(*addition).to_owned()])?;
        assert_eq!(merged.len(), 1);
        assert_eq!(json!(merged), *expected);
    }

    let py_cherokee_hits = py["cherokee_hits"].as_array().context("cherokee_hits")?;
    assert_eq!(cherokee_pairs.len(), py_cherokee_hits.len());
    for ((term, transcript), expected) in cherokee_pairs.iter().zip(py_cherokee_hits.iter()) {
        let clock = Arc::new(ManualClock::new(100, 0));
        let sink = Arc::new(VecSink::new());
        let tracer = Arc::new(Tracer::new(
            TraceConfig::until(200),
            clock as Arc<dyn TraceClock>,
            Arc::clone(&sink) as Arc<dyn TraceSink>,
        ));
        let mut timings = Timings::new(
            FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal((*transcript).to_owned()))),
            &[(*term).to_owned()],
            tracer,
        );
        timings.observe(&Update::commit(
            0,
            320,
            *transcript,
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        let events = sink.events()?;
        let seg = events
            .iter()
            .find(|ev| ev["lexis_trace"] == "segment")
            .context("missing cherokee segment trace")?;
        assert_eq!(seg["dictionary_hits"], json!(1));
        assert_eq!(seg["dictionary_hits"], *expected);
    }
    Ok(())
}
