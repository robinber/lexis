//! Sentence boundaries, speculative prefixes and progressive proofreading.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Duration,
};

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::json;

use lexis_server::{
    diagnostics::Tracer,
    language::segment,
    progressive::{
        Clock, CorrectionContext, CorrectionStatus, ProofreadBackend, ProofreadError,
        SessionConfig, SessionEvent,
    },
    prompts::{TranscriptionMode, WritingProfile},
    streaming::{BoundaryReason, DecodedSegment, FRAME, SegmentStatus, Update, UpdateKind},
};

use crate::{
    golden,
    support::{
        FnBackend, FnRecognizer, ManualClock, french, open_session, pcm_samples, proofreader,
    },
};

#[test]
fn boundaries_lookahead_and_progressive() -> Result<()> {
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

    let inputs: Inputs = serde_json::from_str(include_str!("../fixtures/boundary_inputs.json"))?;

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

    let pack = french();
    let completes: Vec<bool> = complete_inputs
        .iter()
        .map(|text| segment::complete(&pack, text))
        .collect();
    let boundaries: Vec<bool> = boundary_cases
        .iter()
        .map(|(left, right, committed)| segment::boundary(&pack, left, right, *committed))
        .collect();
    let prefixes: Vec<Option<&str>> = prefix_inputs
        .iter()
        .map(|text| segment::split(&pack, text).map(|split| split.prefix))
        .collect();
    golden::check(
        "boundaries",
        &json!({"complete": completes, "boundary": boundaries, "prefix": prefixes}),
    )?;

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
        let mut reader = proofreader(backend)?;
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
        let (final_text, status) = reader.apply(&raw);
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
        let mut reader = proofreader(backend)?;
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
            reader.apply(&raw),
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
        let mut reader = proofreader(backend)?;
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
            reader.apply(raw),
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
        let mut reader = proofreader(backend)?;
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
            reader.apply(raw),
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
        let mut session = open_session(
            cfg,
            &BTreeMap::new(),
            |_m, _p, _t| {
                Ok(FnRecognizer(|_pcm: &[u8], _final: bool| {
                    Ok(DecodedSegment::normal("Text here. Next task."))
                }))
            },
            Some(backend as Arc<dyn ProofreadBackend>),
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

#[test]
fn proofreader_state_machine_scenarios() -> Result<()> {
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

    let mut rows = Vec::new();
    for sc in scenarios.as_array().context("scenarios")? {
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

        let mut reader = proofreader(backend)?;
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
        let (text, status) = reader.apply(raw);
        let counters = reader.counters(status);
        let recorded_calls = match calls.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        };
        rows.push(json!({
            "name": name,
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
        }));
    }
    golden::check("proofreader", &rows)
}
