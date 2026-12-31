//! Token budgets, output validation and the content-free trace records.

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use anyhow::Result;
use serde_json::json;

use lexis_server::{
    config::Budget,
    diagnostics::{
        EndTrace, Generation, Timings, TraceClock, TraceConfig, TraceSink, Tracer, VecSink,
        contains_word_bounded,
    },
    progressive::{
        Clock, CorrectionContext, CorrectionStatus, CorrectionWindow, GenerationStats,
        validate_correction_output,
    },
    prompts::WritingProfile,
    streaming::{BoundaryReason, DecodedSegment, SegmentRecognizer, SegmentStatus, Update},
    text::casefold,
};

use crate::{
    golden,
    support::{FnBackend, FnRecognizer, ManualClock, release},
};

#[test]
fn budgets_validation_and_trace_records() -> Result<()> {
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

    let validate_cases = [
        ("Keep 42", "  Keep 42.  ", true),
        ("Keep 42", "Keep 43.", true),
        ("\u{0378}/doc", "\u{0378}", true),
        ("Keep 42", "   ", true),
        ("Keep 42", "ok\u{fffd}", true),
        ("Keep 42", "partial", false),
    ];

    let budget = Budget::default();
    let budgets: Vec<_> = budget_owned
        .iter()
        .map(|raw| [budget.input_tokens(raw), budget.output_tokens(raw)])
        .collect();
    let word_bounds: Vec<_> = word_bound_cases
        .iter()
        .map(|(text, term)| contains_word_bounded(&casefold(text), &casefold(term.trim())))
        .collect();
    let validated: Vec<_> = validate_cases
        .iter()
        .map(|(raw, output, finished)| {
            let (text, status) = validate_correction_output(raw, output, *finished);
            json!([text, status.as_str()])
        })
        .collect();

    // One record of every kind, with a controlled clock.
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
    gen_rec.truncated = true;
    mclock.0.fetch_add(45_600, Ordering::AcqRel);
    gen_rec.finish(&mtracer, gen_rec.cause(CorrectionStatus::Incomplete), false);
    mtracer.log_end(&EndTrace {
        review: false,
        status: "ok",
        correction_ms: 45.6,
        cleanup: None,
        retries: 1,
        early_jobs: 0,
        progressive: None,
    });
    mtracer.log_cancel();

    let rust_trace_events = msink.events()?;
    golden::check(
        "diagnostics",
        &json!({
            "budgets": budgets,
            "word_bounds": word_bounds,
            "validate": validated,
            "trace_events": rust_trace_events,
        }),
    )?;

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
                truncated: false,
            });
            Ok(("Edited.".to_owned(), CorrectionStatus::Ok))
        },
    ));
    let window =
        CorrectionWindow::new(wbackend, wclock as Arc<dyn Clock>, Some(wtracer), release());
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
    Ok(())
}
