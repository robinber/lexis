use std::{
    collections::BTreeMap,
    error::Error,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use serde::Deserialize;

use super::{
    test_support::{open_session, proofreader},
    *,
};
use crate::{
    config::{Config, Proofreading},
    diagnostics::{TraceClock, TraceConfig, Tracer, VecSink},
    language::{self, LanguagePack, segment},
    prompts::{ContextTooLong, PromptError, TranscriptionMode, WritingProfile},
    streaming::{
        BoundaryReason, DecodedSegment, FRAME, FRAME_BYTES, Policy, SegmentRecognizer,
        SegmentStatus, StreamError, Update,
    },
};

fn complete(text: &str) -> bool {
    segment::complete(&language::french(), text)
}

fn sentence_prefix(text: &str) -> Option<&str> {
    segment::split(&language::french(), text).map(|split| split.prefix)
}

fn release() -> Duration {
    Proofreading::default().release()
}

struct FakeClock {
    ms: AtomicU64,
}

impl FakeClock {
    fn new(ms: u64) -> Self {
        Self {
            ms: AtomicU64::new(ms),
        }
    }

    fn set_ms(&self, ms: u64) {
        self.ms.store(ms, Ordering::Release);
    }
}

impl Clock for FakeClock {
    fn now(&self) -> Duration {
        Duration::from_millis(self.ms.load(Ordering::Acquire))
    }
}

impl TraceClock for FakeClock {
    fn now_epoch_secs(&self) -> f64 {
        100.0
    }

    fn now_monotonic(&self) -> Duration {
        self.now()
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

struct ConstDecoder(DecodedSegment);

impl SegmentRecognizer for ConstDecoder {
    fn decode(&mut self, _pcm: &[u8], _final: bool) -> Result<DecodedSegment, StreamError> {
        Ok(self.0.clone())
    }
}

#[test]
fn speculative_split_retains_committed_separator_and_utf8_tail() -> Result<(), Box<dyn Error>> {
    let cases: Vec<[String; 4]> =
        serde_json::from_str(include_str!("../../tests/fixtures/assembly.json"))?;
    for [join, prefix, separator, tail] in cases {
        let mut data = language::test_pack();
        data["code"] = "xx".into();
        data["join"] = join.into();
        let pack = Arc::new(LanguagePack::parse(&serde_json::to_vec(&data)?)?);
        let backend = Arc::new(FnBackend(
            |raw: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                Ok((format!("({raw})"), CorrectionStatus::Ok))
            },
        ));
        let window = Arc::new(CorrectionWindow::with_system_clock(backend));
        let mut reader = Proofreader::new(window, vec![], WritingProfile::Codex, pack)?;
        let raw = format!("{prefix}{separator}{tail}");
        let preview = format!("{prefix} {tail}");
        for end in [320, 640] {
            reader.observe(&Update::preview(0, end, &preview));
        }
        assert!(reader.wait_active(Duration::from_secs(2)));
        assert_eq!(reader.sent_early(), 1);
        reader.observe(&Update::commit(
            0,
            960,
            &raw,
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        assert_eq!(
            reader.apply(&raw),
            (
                format!("({prefix}){separator}({tail})"),
                CorrectionStatus::Ok
            )
        );
    }
    Ok(())
}

#[test]
fn oversized_final_block_retries_the_middle_sentence_break_once() -> Result<(), Box<dyn Error>> {
    let mut cases: Vec<[String; 4]> =
        serde_json::from_str(include_str!("../../tests/fixtures/assembly.json"))?;
    cases.push([
        "space".into(),
        "First sentence. Second sentence.".into(),
        " ".into(),
        "Third sentence. Last sentence.".into(),
    ]);
    for [join, prefix, separator, tail] in cases {
        let raw = format!("{prefix}{separator}{tail}");
        let capacity = prefix.len().max(tail.len());
        let mut data = language::test_pack();
        data["join"] = join.into();
        let pack = Arc::new(LanguagePack::parse(&serde_json::to_vec(&data)?)?);
        for preview in [false, true] {
            let (sent, calls) = std::sync::mpsc::channel();
            let backend = Arc::new(FnBackend(
                move |text: &str,
                      terms: &[String],
                      profile: WritingProfile,
                      _: &CorrectionContext<'_>| {
                    assert_eq!(profile, WritingProfile::Codex);
                    assert_eq!(terms, ["term"]);
                    assert!(sent.send(text.to_owned()).is_ok());
                    if text.len() > capacity {
                        return Ok((String::new(), CorrectionStatus::ContextTooLong));
                    }
                    Ok((format!("({text})"), CorrectionStatus::Ok))
                },
            ));
            let window = Arc::new(CorrectionWindow::with_system_clock(backend));
            let mut reader = Proofreader::new(
                Arc::clone(&window),
                vec!["term".into()],
                WritingProfile::Codex,
                Arc::clone(&pack),
            )?;
            if preview {
                reader.observe(&Update::preview(0, FRAME, &raw));
            }
            reader.observe(&Update::commit(
                0,
                2 * FRAME,
                &raw,
                Some(BoundaryReason::Release),
                SegmentStatus::Normal,
            ));
            window.release();
            assert_eq!(
                reader.apply(&raw),
                (
                    format!("({prefix}){separator}({tail})"),
                    CorrectionStatus::Ok
                )
            );
            reader.close()?;
            assert_eq!(reader.sent_early(), 0);
            assert_eq!(
                calls.try_iter().collect::<Vec<_>>(),
                [raw.as_str(), prefix.as_str(), tail.as_str()]
            );
        }
    }
    Ok(())
}

#[test]
fn oversized_final_block_respects_session_deadline_and_cancellation() -> Result<(), Box<dyn Error>>
{
    let raw = "First sentence. Second sentence.";
    let release_ms = u64::try_from(release().as_millis())?;
    for cancel in [false, true] {
        let gate = Arc::new(std::sync::OnceLock::<Arc<CancelGate>>::new());
        let worker_gate = Arc::clone(&gate);
        let clock = Arc::new(FakeClock::new(0));
        let worker_clock = Arc::clone(&clock);
        let (sent, calls) = std::sync::mpsc::channel();
        let backend = Arc::new(FnBackend(
            move |text: &str, _: &[String], _: WritingProfile, ctx: &CorrectionContext<'_>| {
                assert!(sent.send(text.to_owned()).is_ok());
                assert_eq!(ctx.deadline(), Some(release()));
                if text == raw {
                    worker_clock.set_ms(1);
                    return Ok((String::new(), CorrectionStatus::ContextTooLong));
                }
                if cancel {
                    worker_gate
                        .get()
                        .ok_or_else(|| ProofreadError::new("missing gate"))?
                        .cancel();
                } else {
                    worker_clock.set_ms(release_ms);
                }
                Ok((format!("({text})"), CorrectionStatus::Ok))
            },
        ));
        let mut config = SessionConfig::new("budget");
        config.correction = true;
        let mut session = open_session(
            config,
            &BTreeMap::new(),
            |_, _, _| Ok(ConstDecoder(DecodedSegment::normal(raw))),
            Some(backend),
            clock,
            Arc::new(Tracer::disabled()),
            |_| {},
        )?;
        assert!(
            gate.set(session.window().ok_or("missing window")?.cancel_gate())
                .is_ok()
        );
        session.push_packet(&1000i16.to_le_bytes().repeat(FRAME), false, None, |_| {})?;
        let mut events = Vec::new();
        session.finish(None, |event| events.push(event))?;
        assert_eq!(
            calls.try_iter().collect::<Vec<_>>(),
            [raw, "First sentence."]
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, SessionEvent::Raw {text, ..} if text == raw))
        );
        if cancel {
            assert!(matches!(
                events.last(),
                Some(SessionEvent::EndCancelled { .. })
            ));
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e, SessionEvent::Final { .. }))
            );
        } else {
            assert!(events.iter().any(|e| matches!(e,
                SessionEvent::Final { text, status: CorrectionStatus::Incomplete, .. } if text == raw
            )));
        }
    }
    Ok(())
}

#[test]
fn oversized_final_block_keeps_the_whole_transcript_on_failure() -> Result<(), SessionError> {
    let left = "First sentence. Second sentence.";
    let right = "Third sentence. Last sentence.";
    let raw = "First sentence. Second sentence. Third sentence. Last sentence.";
    for (reject, status, count) in [
        (raw, CorrectionStatus::Incomplete, 1),
        (raw, CorrectionStatus::Invalid, 1),
        (raw, CorrectionStatus::Unavailable, 1),
        (left, CorrectionStatus::ContextTooLong, 2),
        (right, CorrectionStatus::ContextTooLong, 3),
        (right, CorrectionStatus::Invalid, 3),
    ] {
        let (sent, calls) = std::sync::mpsc::channel();
        let backend = Arc::new(FnBackend(
            move |text: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                assert!(sent.send(text.to_owned()).is_ok());
                if text == reject {
                    return Ok((String::new(), status));
                }
                if text == raw {
                    return Ok((String::new(), CorrectionStatus::ContextTooLong));
                }
                Ok((format!("({text})"), CorrectionStatus::Ok))
            },
        ));
        let mut reader = proofreader(backend, vec![], WritingProfile::Codex)?;
        for (start, text) in [(0, left), (FRAME, right)] {
            reader.observe(&Update::commit(
                start,
                start + FRAME,
                text,
                Some(BoundaryReason::Pause),
                SegmentStatus::Normal,
            ));
        }
        assert_eq!(reader.apply(raw), (raw.to_owned(), status));
        reader.close()?;
        assert_eq!(
            calls.try_iter().collect::<Vec<_>>(),
            [raw, left, right][..count]
        );
    }
    Ok(())
}

#[test]
fn oversized_early_block_is_never_retried() -> Result<(), SessionError> {
    let (sent, calls) = std::sync::mpsc::channel();
    let backend = Arc::new(FnBackend(
        move |text: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
            assert!(sent.send(text.to_owned()).is_ok());
            Ok((String::new(), CorrectionStatus::ContextTooLong))
        },
    ));
    let mut reader = proofreader(backend, vec![], WritingProfile::Codex)?;
    let first = "First sentence. Second sentence.";
    let next = "Next words";
    reader.observe(&Update::commit(
        0,
        FRAME,
        first,
        Some(BoundaryReason::Pause),
        SegmentStatus::Normal,
    ));
    reader.observe(&Update::preview(FRAME, 2 * FRAME, next));
    assert_eq!(reader.sent_early(), 1);
    reader.observe(&Update::commit(
        FRAME,
        3 * FRAME,
        next,
        Some(BoundaryReason::Release),
        SegmentStatus::Normal,
    ));
    let raw = format!("{first} {next}");
    assert_eq!(reader.apply(&raw), (raw, CorrectionStatus::ContextTooLong));
    reader.close()?;
    assert_eq!(calls.try_iter().collect::<Vec<_>>(), [first]);
    Ok(())
}

#[test]
fn compact_commits_join_without_spaces_with_and_without_final_correction()
-> Result<(), Box<dyn Error>> {
    let mut data = language::test_pack();
    data["code"] = "xx".into();
    data["join"] = "compact".into();
    data["progressive"] = false.into();
    let pack = Arc::new(LanguagePack::parse(&serde_json::to_vec(&data)?)?);
    for correction in [false, true] {
        let mut config = SessionConfig::new("compact");
        config.correction = correction;
        let backend = Arc::new(FnBackend(
            |raw: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                Ok((format!("{raw}!"), CorrectionStatus::Ok))
            },
        ));
        let mut tuning = Config::default();
        tuning.segmentation.policy = Policy::Fixed;
        tuning.segmentation.min_ms = 10;
        tuning.segmentation.max_ms = 20;
        tuning.segmentation.threshold = 0.0;
        tuning.modes.clean.quiet_ms = 10;
        let mut session = DictationSession::open(
            config,
            SessionResources {
                pack: Some(Arc::clone(&pack)),
                profiles: &BTreeMap::new(),
                corrector: Some(backend),
                clock: Arc::new(FakeClock::new(0)),
                tracer: Arc::new(Tracer::disabled()),
                config: &tuning,
            },
            |_, _, _| Ok(ConstDecoder(DecodedSegment::normal("b"))),
            |_| {},
        )?;
        assert!(session.progressive.is_none());
        for _ in 0..2 {
            session.push_packet(&1000i16.to_le_bytes().repeat(FRAME), true, None, |_| {})?;
        }
        let mut events = Vec::new();
        session.finish(None, |event| events.push(event))?;
        assert!(
            events
                .iter()
                .any(|e| matches!(e, SessionEvent::Raw {text, ..} if text == "bb"))
        );
        let expected = if correction {
            ("bb!", CorrectionStatus::Ok)
        } else {
            ("bb", CorrectionStatus::Disabled)
        };
        assert!(events.iter().any(|e| matches!(e, SessionEvent::Final {text, status, early_jobs: 0, ..} if (text.as_str(), *status) == expected)));
    }
    Ok(())
}

#[test]
fn embedded_abbreviations_load_cleanly() -> Result<(), language::LanguagePackError> {
    let pack = language::french();
    let abbrevs = pack.abbreviations();
    assert!(abbrevs.contains("mme"));
    assert!(abbrevs.contains("etc"));
    assert!(abbrevs.contains("réf"));
    Ok(())
}

#[test]
fn sentence_prefix_and_boundary_handle_abbreviations_quotes_and_commands() {
    assert!(complete("First sentence."));
    assert!(!complete("Mme."));
    assert!(!complete("Wait.."));
    assert!(!complete("Wait\u{2026}."));
    assert!(!complete("Dr."));
    assert!(complete("OK!"));

    assert_eq!(
        sentence_prefix("I've installed 5.2 today. Next step."),
        Some("I've installed 5.2 today.")
    );
    assert_eq!(
        sentence_prefix("Run /read now. Next task."),
        Some("Run /read now.")
    );
    assert_eq!(sentence_prefix("Run /folder/file now. Next task."), None);
    assert_eq!(sentence_prefix("Run \"/read\" now. Next task."), None);
    assert_eq!(sentence_prefix("Je contacte Mme. Martin en premier."), None);
    assert_eq!(
        sentence_prefix("Visit example.org to continue. Next step."),
        None
    );
}

#[test]
fn only_a_finished_answer_that_keeps_every_literal_is_used() {
    for (output, finished, text, status) in [
        ("Keep 42.", true, "Keep 42.", CorrectionStatus::Ok),
        ("  Keep 42.  ", true, "Keep 42.", CorrectionStatus::Ok),
        (
            "Keep 43.",
            true,
            "Keep 42",
            CorrectionStatus::ProtectedValue,
        ),
        ("bad\u{fffd}", true, "Keep 42", CorrectionStatus::Invalid),
        ("   ", true, "Keep 42", CorrectionStatus::Invalid),
        ("\u{1c}", true, "Keep 42", CorrectionStatus::Invalid),
        ("\u{1d}", true, "Keep 42", CorrectionStatus::Invalid),
        ("\u{1e}", true, "Keep 42", CorrectionStatus::Invalid),
        ("\u{1f}", true, "Keep 42", CorrectionStatus::Invalid),
        ("\0 \u{7f}", true, "Keep 42", CorrectionStatus::Invalid),
        (
            "Keep \x1b[31m42\x1b[0m.",
            true,
            "Keep 42",
            CorrectionStatus::Invalid,
        ),
        (
            "\u{1c}Keep 42.\u{1f}\n",
            true,
            "Keep 42.",
            CorrectionStatus::Ok,
        ),
        ("Keep 42.", false, "Keep 42", CorrectionStatus::Incomplete),
    ] {
        assert_eq!(
            validate_correction_output("Keep 42", output, finished),
            (text.to_owned(), status),
            "{output:?}"
        );
    }
}

#[test]
fn a_correction_without_visible_text_never_replaces_the_transcript() -> Result<(), SessionError> {
    let raw = "Keep this sentence.";
    for control in ["\u{1c}", "\u{1d}", "\u{1e}", "\u{1f}"] {
        let backend = || {
            Arc::new(FnBackend(
                move |_: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                    Ok((control.to_owned(), CorrectionStatus::Ok))
                },
            ))
        };
        let window = CorrectionWindow::with_system_clock(backend());
        assert_eq!(
            window.apply(raw, &[], WritingProfile::Codex),
            (raw.to_owned(), CorrectionStatus::Invalid),
            "{control:?}"
        );

        let mut reader = proofreader(backend(), Vec::new(), WritingProfile::Codex)?;
        reader.observe(&Update::commit(
            0,
            320,
            raw,
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        assert_eq!(
            reader.apply(raw),
            (raw.to_owned(), CorrectionStatus::Invalid),
            "{control:?}"
        );
    }
    Ok(())
}

#[test]
fn a_reply_that_expires_during_validation_cannot_publish_edits() -> Result<(), SessionError> {
    // The first clock read after inference is just inside the deadline.
    // Time crosses it while the returned text is checked and assembled.
    struct ValidationClock(AtomicU64);
    impl Clock for ValidationClock {
        fn now(&self) -> Duration {
            if self.0.load(Ordering::Relaxed) == 0 {
                return Duration::ZERO;
            }
            Duration::from_millis(self.0.fetch_add(2, Ordering::Relaxed))
        }
    }
    for mode in [TranscriptionMode::Verbatim, TranscriptionMode::Clean] {
        let clock = Arc::new(ValidationClock(AtomicU64::new(0)));
        let backend_clock = Arc::clone(&clock);
        let backend = Arc::new(FnBackend(
            move |_: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                let last_ms = u64::try_from(release().as_millis()).expect("test budget") - 1;
                backend_clock.0.store(last_ms, Ordering::Relaxed);
                Ok(("Edited text.".to_owned(), CorrectionStatus::Ok))
            },
        ));
        let mut cfg = SessionConfig::new("expiry");
        cfg.correction = true;
        cfg.mode = mode;
        let mut session = open_session(
            cfg,
            &BTreeMap::new(),
            |_, _, _| Ok(ConstDecoder(DecodedSegment::normal("raw text"))),
            Some(backend),
            clock,
            Arc::new(Tracer::disabled()),
            |_| {},
        )?;
        let mut result = None;
        session.push_packet(&1000i16.to_le_bytes().repeat(FRAME), true, None, |_| {})?;
        session.finish(None, |event| {
            if let SessionEvent::Final { text, status, .. } = event {
                result = Some((text, status));
            }
        })?;
        assert_eq!(
            result,
            Some(("raw text".to_owned(), CorrectionStatus::Incomplete)),
            "{mode:?}"
        );
    }
    Ok(())
}

#[test]
fn deadline_starts_on_release_and_discards_late_result() {
    let clock = Arc::new(FakeClock::new(100_000));
    let clock_clone = Arc::clone(&clock);
    let backend = Arc::new(FnBackend(
        move |raw: &str,
              _terms: &[String],
              _profile: WritingProfile,
              ctx: &CorrectionContext<'_>| {
            assert!(!ctx.stopped());
            clock_clone.set_ms(115_000);
            assert_eq!(ctx.stop_reason(), Some(StopReason::Deadline));
            Ok((format!("edited {raw}"), CorrectionStatus::Ok))
        },
    ));
    let window = CorrectionWindow::new(
        backend,
        Arc::clone(&clock) as Arc<dyn Clock>,
        None,
        release(),
    );
    assert_eq!(window.deadline(), None);
    window.release();
    assert_eq!(window.deadline(), Some(Duration::from_secs(115)));
    assert_eq!(
        window.apply("text", &[], WritingProfile::Codex),
        ("text".to_owned(), CorrectionStatus::Incomplete)
    );
    // Subsequent call after expiry does not invoke backend.
    assert_eq!(window.stop_reason(), Some(StopReason::Deadline));
}

#[test]
fn progressive_lookahead_reuses_stable_prefix_and_replaces_at_most_once() -> Result<(), SessionError>
{
    let calls = Arc::new(Mutex::new(Vec::<String>::new()));
    let calls_ref = Arc::clone(&calls);
    let backend = Arc::new(FnBackend(
        move |raw: &str,
              _terms: &[String],
              _profile: WritingProfile,
              _ctx: &CorrectionContext<'_>| {
            if let Ok(mut guard) = calls_ref.lock() {
                guard.push(raw.to_owned());
            }
            Ok((raw.to_owned(), CorrectionStatus::Ok))
        },
    ));
    let mut reader = proofreader(backend, Vec::new(), WritingProfile::Codex)?;
    reader.observe(&Update::preview(0, 320, "Text here. Second draft"));
    reader.observe(&Update::preview(0, 640, "Text here. Second draft grows."));
    assert!(reader.wait_active(Duration::from_secs(2)));
    reader.observe(&Update::preview(0, 960, "Text here, now longer. Next item"));
    reader.observe(&Update::preview(
        0,
        1280,
        "Text here, now longer. Next item grows.",
    ));
    assert!(reader.wait_active(Duration::from_secs(2)));
    // Third revision must NOT trigger a second replacement in the same segment.
    reader.observe(&Update::preview(0, 1600, "Third choice. Next item."));
    reader.observe(&Update::preview(0, 1920, "Third choice. Next item."));
    let raw = "Text here, now longer. Confirmed ending.";
    reader.observe(&Update::commit(
        0,
        2240,
        raw,
        Some(BoundaryReason::Release),
        SegmentStatus::Normal,
    ));
    assert_eq!(reader.apply(raw), (raw.to_owned(), CorrectionStatus::Ok));
    let counters = reader.counters(CorrectionStatus::Ok);
    assert_eq!(counters.prefix_attempts, 2);
    assert_eq!(counters.prefix_reused, 1);
    assert_eq!(counters.prefix_rejected, 1);
    if let Ok(guard) = calls.lock() {
        // The third opening sentence is never sent on its own. Corrections of
        // whole previews, made in case of a release, are not lookahead jobs.
        let blocks = [
            "Text here.",
            "Text here, now longer.",
            "Third choice.",
            "Confirmed ending.",
        ];
        let sent: Vec<_> = guard
            .iter()
            .filter(|call| blocks.contains(&call.as_str()))
            .collect();
        assert_eq!(
            sent,
            ["Text here.", "Text here, now longer.", "Confirmed ending."]
        );
    }
    reader.close()?;
    Ok(())
}

#[test]
fn busy_proofreader_promotes_the_committed_tail_and_keeps_only_the_latest_preview()
-> Result<(), Box<dyn Error>> {
    let (called, calls) = std::sync::mpsc::channel();
    let (resume, held) = std::sync::mpsc::channel();
    let held = Mutex::new(held);
    let backend = Arc::new(FnBackend(
        move |raw: &str, _: &[String], _: WritingProfile, ctx: &CorrectionContext<'_>| {
            called.send(raw.to_owned()).unwrap();
            if raw == "Discard this." {
                held.lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(3))
                    .unwrap();
                assert_eq!(ctx.stop_reason(), Some(StopReason::Superseded));
            }
            Ok((raw.to_uppercase(), CorrectionStatus::Ok))
        },
    ));
    let clock = Arc::new(FakeClock::new(0));
    let sink = Arc::new(VecSink::new());
    let tracer = Tracer::new(TraceConfig::until(200), clock.clone(), sink.clone());
    let window = CorrectionWindow::new(backend, clock, Some(Arc::new(tracer)), release());
    let mut reader = Proofreader::new(
        Arc::new(window),
        vec![],
        WritingProfile::Codex,
        language::french(),
    )?;
    reader.observe(&Update::preview(0, FRAME, "Discard this."));
    assert_eq!(calls.recv_timeout(Duration::from_secs(2))?, "Discard this.");
    // The recognition thread must be able to finish both segments before the
    // backend returns. The last preview of the first segment becomes a crossing.
    for (start, last, reason) in [
        (0, "First sentence.", BoundaryReason::Pause),
        (64 * FRAME, "Next sentence.", BoundaryReason::Release),
    ] {
        for i in 2..63 {
            let preview = format!("Candidate {i} here.");
            reader.observe(&Update::preview(start, start + i * FRAME, &preview));
        }
        reader.observe(&Update::preview(start, start + 63 * FRAME, last));
        reader.observe(&Update::commit(
            start,
            start + 64 * FRAME,
            last,
            Some(reason),
            SegmentStatus::Normal,
        ));
    }
    resume.send(())?;
    assert_eq!(
        reader.apply("First sentence. Next sentence."),
        (
            "FIRST SENTENCE. NEXT SENTENCE.".to_owned(),
            CorrectionStatus::Ok
        )
    );
    reader.close()?;
    assert_eq!(
        calls.try_iter().collect::<Vec<_>>(),
        ["First sentence.", "Next sentence."]
    );
    assert_eq!(reader.sent_early(), 1);
    // A discarded job that reaches the correction window still emits a trace,
    // even if its stop flag prevents a call to the backend.
    let events = sink.events()?;
    assert_eq!(events.len(), 3);
    assert_eq!(events[0]["cause"], "superseded");
    assert_eq!(events[1]["early"], true);
    assert_eq!(events[2]["early"], true);
    Ok(())
}

#[test]
fn cancellation_stops_a_busy_proofreader_with_both_jobs_queued() -> Result<(), Box<dyn Error>> {
    for panic_on_cancel in [false, true] {
        let (called, calls) = std::sync::mpsc::channel();
        let backend = Arc::new(FnBackend(
            move |raw: &str, _: &[String], _: WritingProfile, ctx: &CorrectionContext<'_>| {
                called.send(raw.to_owned()).unwrap();
                assert!(ctx.wait_cancelled(Duration::from_secs(3)));
                assert_eq!(ctx.stop_reason(), Some(StopReason::Cancelled));
                if panic_on_cancel {
                    std::panic::resume_unwind(Box::new("discarded preview panicked"));
                }
                Ok((raw.to_owned(), CorrectionStatus::Ok))
            },
        ));
        let window = Arc::new(CorrectionWindow::with_system_clock(backend));
        let mut reader = Proofreader::new(
            Arc::clone(&window),
            vec![],
            WritingProfile::Codex,
            language::french(),
        )?;
        reader.observe(&Update::preview(0, FRAME, "Discard this."));
        assert_eq!(calls.recv_timeout(Duration::from_secs(2))?, "Discard this.");
        reader.observe(&Update::commit(
            0,
            2 * FRAME,
            "Confirmed text.",
            Some(BoundaryReason::Pause),
            SegmentStatus::Normal,
        ));
        reader.observe(&Update::preview(2 * FRAME, 3 * FRAME, "Next sentence."));
        assert_eq!(reader.sent_early(), 1);
        window.cancel();
        if panic_on_cancel {
            // The worker died in a discarded job. The queued crossing must
            // disconnect even though the session still owns the queue.
            assert!(reader.wait_active(Duration::from_secs(2)));
            assert!(matches!(reader.close(), Err(SessionError::WorkerPanicked)));
        } else {
            reader.close()?;
        }
        assert!(calls.try_recv().is_err());
        assert!(reader.parts().is_empty());
    }
    Ok(())
}

#[test]
fn a_panic_in_a_discarded_preview_correction_never_reenters_the_backend() {
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let backend = Arc::new(FnBackend(
        move |raw: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
            counter.fetch_add(1, Ordering::AcqRel);
            if raw == "Text here." {
                std::panic::resume_unwind(Box::new("simulated panic"));
            }
            Ok((raw.to_uppercase(), CorrectionStatus::Ok))
        },
    ));
    let mut reader = proofreader(backend, Vec::new(), WritingProfile::Codex).expect("proofreader");
    reader.observe(&Update::preview(0, 320, "Text here."));
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while calls.load(Ordering::Acquire) == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "no correction before the commit"
        );
        std::thread::yield_now();
    }
    reader.observe(&Update::commit(
        0,
        640,
        "Text there.",
        Some(BoundaryReason::Release),
        SegmentStatus::Normal,
    ));
    assert_eq!(
        reader.apply("Text there."),
        ("Text there.".to_owned(), CorrectionStatus::Unavailable)
    );
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert!(matches!(reader.close(), Err(SessionError::WorkerPanicked)));
}

#[test]
fn a_preview_correction_is_used_only_for_the_identical_final_block() -> Result<(), SessionError> {
    // Earlier commit, last preview, last commit, whether the preview is corrected
    // and whether its correction serves the final text.
    for (earlier, preview, last, anticipated, reused) in [
        (None, "Text here.", "Text here.", true, true),
        (Some("First part"), "ends here.", "ends here.", true, true),
        (Some("Text here"), ".", ".", true, true),
        (Some("Text here."), "!", "!", false, false),
        (None, "Text here.", "Text there.", true, false),
        (None, "Text here", "Text here", false, false),
    ] {
        let (sent, calls) = std::sync::mpsc::channel();
        let sent = Mutex::new(sent);
        let backend = Arc::new(FnBackend(
            move |raw: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                if let Ok(sent) = sent.lock() {
                    let _ = sent.send(raw.to_owned());
                }
                Ok((format!("({raw})"), CorrectionStatus::Ok))
            },
        ));
        let mut reader = proofreader(backend, Vec::new(), WritingProfile::Codex)?;
        let commit = |start, end, text, reason| {
            Update::commit(start, end, text, Some(reason), SegmentStatus::Normal)
        };
        if let Some(text) = earlier {
            reader.observe(&commit(0, 320, text, BoundaryReason::Pause));
        }
        reader.observe(&Update::preview(320, 640, preview));
        let block = |text: &str| earlier.map_or(text.to_owned(), |first| format!("{first} {text}"));
        if anticipated {
            let call = calls.recv_timeout(Duration::from_secs(2));
            assert_eq!(call, Ok(block(preview)), "no correction before the commit");
            reader.observe(&Update::preview(320, 800, preview));
        }
        reader.observe(&commit(320, 960, last, BoundaryReason::Release));
        let raw = block(last);
        assert_eq!(
            reader.apply(&raw),
            (format!("({raw})"), CorrectionStatus::Ok)
        );
        assert_eq!(reader.sent_early(), 0);
        reader.close()?;
        let after: Vec<_> = calls.try_iter().collect();
        assert_eq!(after, if reused { vec![] } else { vec![raw] });
    }
    Ok(())
}

#[test]
fn dictation_session_isolates_cancellation_and_context_fallback() -> Result<(), SessionError> {
    let clock = Arc::new(FakeClock::new(100_000));
    let sink = Arc::new(VecSink::new());
    let tracer = Arc::new(Tracer::new(
        TraceConfig::until(200),
        Arc::clone(&clock) as Arc<dyn TraceClock>,
        Arc::clone(&sink) as Arc<dyn crate::diagnostics::TraceSink>,
    ));
    let mut profiles = BTreeMap::new();
    profiles.insert(WritingProfile::Codex, vec!["Rust".to_owned()]);

    let backend = Arc::new(FnBackend(
        |raw: &str, _terms: &[String], _profile: WritingProfile, _ctx: &CorrectionContext<'_>| {
            Ok((raw.to_uppercase(), CorrectionStatus::Ok))
        },
    ));

    // First session: ContextTooLong on expanded terms falls back to requested terms, then cancels.
    let mut cfg1 = SessionConfig::new("shared");
    cfg1.dictionary = vec!["git".to_owned()];
    cfg1.correction = true;
    let mut events1 = Vec::new();
    let mut session1 = open_session(
        cfg1,
        &profiles,
        |_mode, _profile, terms| {
            if terms.len() > 1 {
                return Err(SessionError::ContextTooLong(ContextTooLong::new("budget")));
            }
            Ok(ConstDecoder(DecodedSegment::normal("stale text")))
        },
        Some(Arc::clone(&backend) as Arc<dyn ProofreadBackend>),
        Arc::clone(&clock) as Arc<dyn Clock>,
        Arc::clone(&tracer),
        |ev| events1.push(ev),
    )?;
    assert_eq!(session1.effective_terms(), &["git"]);
    session1.push_audio_chunk(&vec![1u8; FRAME * 2], true, None, |ev| events1.push(ev))?;
    session1.cancel(|ev| events1.push(ev))?;
    assert!(matches!(
        events1.last(),
        Some(SessionEvent::EndCancelled { id }) if id == "shared"
    ));

    // Second session with identical ID starts clean with fresh dictionary.
    let mut cfg2 = SessionConfig::new("shared");
    cfg2.dictionary = vec!["fresh".to_owned()];
    cfg2.correction = true;
    let mut events2 = Vec::new();
    let mut session2 = open_session(
        cfg2,
        &profiles,
        |_mode, _profile, _terms| Ok(ConstDecoder(DecodedSegment::normal("new"))),
        Some(backend as Arc<dyn ProofreadBackend>),
        clock as Arc<dyn Clock>,
        tracer,
        |ev| events2.push(ev),
    )?;
    session2.push_audio_chunk(&vec![1u8; FRAME * 2], true, None, |ev| events2.push(ev))?;
    session2.finish(None, |ev| events2.push(ev))?;

    let final_ev = events2.iter().find_map(|ev| match ev {
        SessionEvent::Final { text, status, .. } => Some((text.as_str(), *status)),
        _ => None,
    });
    assert_eq!(final_ev, Some(("NEW", CorrectionStatus::Ok)));
    Ok(())
}

#[test]
fn only_an_unfinished_session_forgets_its_vocabulary() -> Result<(), SessionError> {
    struct Resident(AtomicU64);
    impl ProofreadBackend for Resident {
        fn forget_session(&self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }

        fn apply(
            &self,
            raw: &str,
            _: &[String],
            _: WritingProfile,
            _: &CorrectionContext<'_>,
        ) -> Result<(String, CorrectionStatus), ProofreadError> {
            Ok((raw.to_owned(), CorrectionStatus::Ok))
        }
    }

    for (end, forgotten) in [("finish", 0), ("cancel", 1), ("drop", 1)] {
        let backend = Arc::new(Resident(AtomicU64::new(0)));
        let mut config = SessionConfig::new(end);
        config.correction = true;
        let mut session = open_session(
            config,
            &BTreeMap::new(),
            |_, _, _| Ok(ConstDecoder(DecodedSegment::normal("text"))),
            Some(Arc::clone(&backend) as Arc<dyn ProofreadBackend>),
            Arc::new(FakeClock::new(0)),
            Arc::new(Tracer::disabled()),
            |_| {},
        )?;
        session.push_audio_chunk(&vec![1u8; FRAME * 2], true, None, |_| {})?;
        match end {
            "finish" => session.finish(None, |_| {})?,
            "cancel" => session.cancel(|_| {})?,
            _ => {}
        }
        drop(session);
        assert_eq!(backend.0.load(Ordering::Relaxed), forgotten, "{end}");
    }
    Ok(())
}

#[test]
fn a_cancelled_session_forgets_after_its_last_correction_stops() -> Result<(), SessionError> {
    struct Slow {
        started: std::sync::mpsc::SyncSender<()>,
        stopped: AtomicBool,
        forgotten: AtomicBool,
    }
    impl ProofreadBackend for Slow {
        fn forget_session(&self) {
            assert!(self.stopped.load(Ordering::Acquire));
            self.forgotten.store(true, Ordering::Release);
        }

        fn apply(
            &self,
            raw: &str,
            _: &[String],
            _: WritingProfile,
            ctx: &CorrectionContext<'_>,
        ) -> Result<(String, CorrectionStatus), ProofreadError> {
            let _ = self.started.try_send(());
            assert!(ctx.wait_cancelled(Duration::from_secs(2)));
            std::thread::sleep(Duration::from_millis(50));
            self.stopped.store(true, Ordering::Release);
            Ok((raw.to_owned(), CorrectionStatus::Incomplete))
        }
    }

    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    for end in ["cancel", "drop", "error"] {
        let (started, running) = std::sync::mpsc::sync_channel(1);
        let backend = Arc::new(Slow {
            started,
            stopped: AtomicBool::new(false),
            forgotten: AtomicBool::new(false),
        });
        let mut config = SessionConfig::new(end);
        config.mode = TranscriptionMode::Clean;
        config.correction = true;
        config.preview_ms = 20;
        config.first_preview_ms = Some(20);
        let mut session = open_session(
            config,
            &BTreeMap::new(),
            |_, _, _| {
                Ok(ConstDecoder(DecodedSegment::normal(
                    "Text here. Next task.",
                )))
            },
            Some(Arc::clone(&backend) as Arc<dyn ProofreadBackend>),
            Arc::new(FakeClock::new(1000)),
            Arc::new(Tracer::disabled()),
            |_| {},
        )?;
        // Two previews start an active background proofreader job.
        session.push_packet(&loud, true, None, |_| {})?;
        session.push_packet(&loud, true, None, |_| {})?;
        assert!(running.recv_timeout(Duration::from_secs(2)).is_ok());
        match end {
            "cancel" => session.cancel(|_| {})?,
            "error" => {
                let oversized = vec![0u8; FRAME_BYTES + 1];
                assert!(session.push_packet(&oversized, true, None, |_| {}).is_err());
            }
            _ => {}
        }
        drop(session);
        assert!(backend.forgotten.load(Ordering::Acquire), "{end}");
    }
    Ok(())
}

#[test]
fn session_stream_errors_cancel_and_join_proofreader_and_stay_terminal() -> Result<(), SessionError>
{
    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    for trigger_at_finish in [false, true] {
        let started = Arc::new((Mutex::new(false), Condvar::new()));
        let finished = Arc::new(AtomicBool::new(false));
        let started_bg = Arc::clone(&started);
        let finished_bg = Arc::clone(&finished);

        let backend = Arc::new(FnBackend(
            move |_raw: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  ctx: &CorrectionContext<'_>| {
                {
                    let (lock, cvar) = &*started_bg;
                    if let Ok(mut guard) = lock.lock() {
                        *guard = true;
                        cvar.notify_all();
                    }
                }
                assert!(ctx.wait_cancelled(Duration::from_secs(2)));
                finished_bg.store(true, Ordering::Release);
                Ok(("discarded".to_owned(), CorrectionStatus::Ok))
            },
        ));

        let mut cfg = SessionConfig::new("err-terminal");
        cfg.mode = TranscriptionMode::Clean;
        cfg.correction = true;
        cfg.preview_ms = 20;
        cfg.first_preview_ms = Some(20);
        let mut events = Vec::new();
        let flushed = AtomicBool::new(false);
        let mut obs = |_frame: &[u8], flush: bool| {
            if flush {
                flushed.store(true, Ordering::Release);
            }
        };
        let mut session = open_session(
            cfg,
            &BTreeMap::new(),
            |_m, _p, _t| {
                Ok(ConstDecoder(DecodedSegment::normal(
                    "Text here. Next task.",
                )))
            },
            Some(backend as Arc<dyn ProofreadBackend>),
            Arc::new(FakeClock::new(1000)) as Arc<dyn Clock>,
            Arc::new(Tracer::disabled()),
            |ev| events.push(ev),
        )?;
        let win = session.window();
        // Two previews start an active background proofreader job.
        session.push_packet(&loud, true, Some(&mut obs), |ev| events.push(ev))?;
        session.push_packet(&loud, true, Some(&mut obs), |ev| events.push(ev))?;
        {
            let (lock, cvar) = &*started;
            if let Ok(guard) = lock.lock() {
                let waited = cvar.wait_timeout_while(guard, Duration::from_secs(2), |s| !*s);
                assert!(waited.is_ok_and(|(g, _)| *g));
            }
        }

        events.clear();
        if trigger_at_finish {
            // Append one unpaired byte, then finish.
            session.push_packet(&[0x01], true, Some(&mut obs), |ev| events.push(ev))?;
            let err = session.finish(Some(&mut obs), |ev| events.push(ev));
            assert!(matches!(
                err,
                Err(SessionError::Stream(StreamError::UnpairedTrailingByte))
            ));
        } else {
            let oversized = vec![0u8; FRAME_BYTES + 1];
            let err = session.push_packet(&oversized, true, Some(&mut obs), |ev| events.push(ev));
            assert!(matches!(
                err,
                Err(SessionError::Stream(StreamError::PacketTooLarge { .. }))
            ));
        }

        // Worker must already be cancelled and joined BEFORE the error returned.
        assert!(win.as_ref().is_some_and(|w| w.is_cancelled()));
        assert!(finished.load(Ordering::Acquire));
        assert!(!flushed.load(Ordering::Acquire));
        assert!(events.is_empty());

        // Subsequent push/finish calls must return Terminated with zero events/flushes.
        assert!(matches!(
            session.push_packet(&loud, true, Some(&mut obs), |ev| events.push(ev)),
            Err(SessionError::Terminated)
        ));
        assert!(matches!(
            session.finish(Some(&mut obs), |ev| events.push(ev)),
            Err(SessionError::Terminated)
        ));
        assert!(!flushed.load(Ordering::Acquire));
        assert!(events.is_empty());
    }
    Ok(())
}

#[test]
fn proofreader_close_surfaces_worker_panic_and_drop_is_non_panicking() -> Result<(), SessionError> {
    let panicking_backend = Arc::new(FnBackend(
        |_raw: &str,
         _terms: &[String],
         _profile: WritingProfile,
         _ctx: &CorrectionContext<'_>|
         -> Result<(String, CorrectionStatus), ProofreadError> {
            std::panic::resume_unwind(Box::new("simulated proofreader panic"));
        },
    ));

    // 1. Explicit close() returns Err(SessionError::WorkerPanicked).
    let mut reader = proofreader(
        Arc::clone(&panicking_backend) as Arc<dyn ProofreadBackend>,
        Vec::new(),
        WritingProfile::Codex,
    )?;
    reader.observe(&Update::preview(0, 320, "Text here. Second draft"));
    reader.observe(&Update::preview(0, 640, "Text here. Second draft grows."));
    assert!(reader.wait_active(Duration::from_secs(2)));
    assert!(matches!(reader.close(), Err(SessionError::WorkerPanicked)));

    // 2. Drop on a panicked worker does not double-panic.
    {
        let mut dropped_reader = proofreader(
            panicking_backend as Arc<dyn ProofreadBackend>,
            Vec::new(),
            WritingProfile::Codex,
        )?;
        dropped_reader.observe(&Update::preview(0, 320, "Text here. Second draft"));
        dropped_reader.observe(&Update::preview(0, 640, "Text here. Second draft grows."));
        assert!(dropped_reader.wait_active(Duration::from_secs(2)));
    }
    Ok(())
}

#[test]
fn session_closes_panicked_proofreader_before_emitting_final_25x() -> Result<(), SessionError> {
    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    for _ in 0..25 {
        let early_started = Arc::new((Mutex::new(false), Condvar::new()));
        let early_bg = Arc::clone(&early_started);
        let backend = Arc::new(FnBackend(
            move |raw: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  _ctx: &CorrectionContext<'_>| {
                if raw == "Text here." {
                    let (lock, cvar) = &*early_bg;
                    if let Ok(mut guard) = lock.lock() {
                        *guard = true;
                        cvar.notify_all();
                    }
                    std::panic::resume_unwind(Box::new("simulated superseded draft panic"));
                }
                Ok((raw.to_uppercase(), CorrectionStatus::Ok))
            },
        ));

        struct ScriptedDecoder(usize);
        impl SegmentRecognizer for ScriptedDecoder {
            fn decode(
                &mut self,
                _pcm: &[u8],
                final_decode: bool,
            ) -> Result<DecodedSegment, StreamError> {
                if final_decode {
                    return Ok(DecodedSegment::normal("Revised sentence. Actual ending."));
                }
                self.0 += 1;
                let text = if self.0 == 1 {
                    "Text here. Second draft"
                } else {
                    "Text here. Second draft grows."
                };
                Ok(DecodedSegment::normal(text))
            }
        }

        let clock = Arc::new(FakeClock::new(1000));
        let sink = Arc::new(VecSink::new());
        let tracer = Arc::new(Tracer::new(
            TraceConfig::until(200),
            Arc::clone(&clock) as Arc<dyn TraceClock>,
            Arc::clone(&sink) as Arc<dyn crate::diagnostics::TraceSink>,
        ));
        let mut cfg = SessionConfig::new("panic-before-final");
        cfg.mode = TranscriptionMode::Clean;
        cfg.correction = true;
        cfg.preview_ms = 20;
        cfg.first_preview_ms = Some(20);
        let mut events = Vec::new();
        let mut session = open_session(
            cfg,
            &BTreeMap::new(),
            |_m, _p, _t| Ok(ScriptedDecoder(0)),
            Some(backend as Arc<dyn ProofreadBackend>),
            clock as Arc<dyn Clock>,
            tracer,
            |ev| events.push(ev),
        )?;
        session.push_packet(&loud, true, None, |ev| events.push(ev))?;
        session.push_packet(&loud, true, None, |ev| events.push(ev))?;
        {
            let (lock, cvar) = &*early_started;
            if let Ok(guard) = lock.lock() {
                let waited = cvar.wait_timeout_while(guard, Duration::from_secs(2), |s| !*s);
                assert!(waited.is_ok_and(|(g, _)| *g));
            }
        }

        let err = session.finish(None, |ev| events.push(ev));
        assert!(matches!(err, Err(SessionError::WorkerPanicked)));
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, SessionEvent::Final { .. } | SessionEvent::End { .. }))
        );
        let trace_lines = sink.lines();
        assert!(
            !trace_lines
                .iter()
                .any(|l| l.contains(r#""lexis_trace":"end""#))
        );

        // Session is permanently terminated after worker panic.
        assert!(matches!(
            session.finish(None, |ev| events.push(ev)),
            Err(SessionError::Terminated)
        ));
        assert!(matches!(
            session.push_packet(&loud, true, None, |ev| events.push(ev)),
            Err(SessionError::Terminated)
        ));
    }
    Ok(())
}

#[test]
fn poisoned_backend_never_reentered_and_watched_abort_propagates_worker_panic_25x()
-> Result<(), SessionError> {
    use std::sync::atomic::AtomicUsize;

    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    for abort_on_raw in [false, true] {
        for _ in 0..25 {
            let early_started = Arc::new((Mutex::new(false), Condvar::new()));
            let early_bg = Arc::clone(&early_started);
            let poison_lock = Arc::new(Mutex::new(()));
            let calls = Arc::new(AtomicUsize::new(0));
            let calls_bg = Arc::clone(&calls);

            let backend = Arc::new(FnBackend(
                move |raw: &str,
                      _terms: &[String],
                      _profile: WritingProfile,
                      _ctx: &CorrectionContext<'_>| {
                    let call_idx = calls_bg.fetch_add(1, Ordering::AcqRel);
                    let Ok(_guard) = poison_lock.lock() else {
                        std::panic::resume_unwind(Box::new(
                            "backend must never be reentered after poison",
                        ));
                    };
                    if call_idx == 0 && raw == "Text here." {
                        let (lock, cvar) = &*early_bg;
                        if let Ok(mut guard) = lock.lock() {
                            *guard = true;
                            cvar.notify_all();
                        }
                        std::panic::resume_unwind(Box::new("simulated poisoned mutex panic"));
                    }
                    Ok((raw.to_uppercase(), CorrectionStatus::Ok))
                },
            ));

            struct ScriptedDecoder(usize);
            impl SegmentRecognizer for ScriptedDecoder {
                fn decode(
                    &mut self,
                    _pcm: &[u8],
                    final_decode: bool,
                ) -> Result<DecodedSegment, StreamError> {
                    if final_decode {
                        return Ok(DecodedSegment::normal("Revised sentence. Actual ending."));
                    }
                    self.0 += 1;
                    let text = if self.0 == 1 {
                        "Text here. Second draft"
                    } else {
                        "Text here. Second draft grows."
                    };
                    Ok(DecodedSegment::normal(text))
                }
            }

            let clock = Arc::new(FakeClock::new(1000));
            let sink = Arc::new(VecSink::new());
            let tracer = Arc::new(Tracer::new(
                TraceConfig::until(200),
                Arc::clone(&clock) as Arc<dyn TraceClock>,
                Arc::clone(&sink) as Arc<dyn crate::diagnostics::TraceSink>,
            ));
            let mut cfg = SessionConfig::new("poisoned-backend");
            cfg.mode = TranscriptionMode::Clean;
            cfg.correction = true;
            cfg.preview_ms = 20;
            cfg.first_preview_ms = Some(20);
            let mut events = Vec::new();
            let mut session = open_session(
                cfg,
                &BTreeMap::new(),
                |_m, _p, _t| Ok(ScriptedDecoder(0)),
                Some(backend as Arc<dyn ProofreadBackend>),
                clock as Arc<dyn Clock>,
                tracer,
                |ev| events.push(ev),
            )?;
            let window = session.window();
            session.push_packet(&loud, true, None, |ev| events.push(ev))?;
            session.push_packet(&loud, true, None, |ev| events.push(ev))?;
            {
                let (lock, cvar) = &*early_started;
                if let Ok(guard) = lock.lock() {
                    let waited = cvar.wait_timeout_while(guard, Duration::from_secs(2), |s| !*s);
                    assert!(waited.is_ok_and(|(g, _)| *g));
                }
            }

            let err = session.finish(None, |ev| {
                if abort_on_raw
                    && matches!(ev, SessionEvent::Raw { .. })
                    && let Some(w) = &window
                {
                    w.cancel();
                }
                events.push(ev);
            });
            assert!(matches!(err, Err(SessionError::WorkerPanicked)));
            assert_eq!(calls.load(Ordering::Acquire), 1);
            assert!(!events.iter().any(|e| matches!(
                e,
                SessionEvent::Final { .. }
                    | SessionEvent::End { .. }
                    | SessionEvent::EndCancelled { .. }
            )));
            let trace_lines = sink.lines();
            assert!(
                !trace_lines
                    .iter()
                    .any(|l| l.contains(r#""lexis_trace":"end""#))
            );
            assert!(matches!(
                session.finish(None, |ev| events.push(ev)),
                Err(SessionError::Terminated)
            ));
            assert!(matches!(
                session.push_packet(&loud, true, None, |ev| events.push(ev)),
                Err(SessionError::Terminated)
            ));
        }
    }
    Ok(())
}

#[test]
fn compact_assembly_rejects_locally_valid_edits_that_merge_numbers() -> Result<(), Box<dyn Error>> {
    check_compact_assembly(true)
}

#[test]
fn oversized_final_block_rechecks_numbers_after_assembly() -> Result<(), Box<dyn Error>> {
    check_compact_assembly(false)
}

fn check_compact_assembly(preview: bool) -> Result<(), Box<dyn Error>> {
    #[derive(Deserialize)]
    struct Example {
        raw: String,
        parts: [String; 2],
    }
    let Example { raw, parts } =
        serde_json::from_str(include_str!("../../tests/fixtures/compact_values.json"))?;
    let mut data = language::test_pack();
    data["code"] = "xx".into();
    data["join"] = "compact".into();
    let pack = Arc::new(LanguagePack::parse(&serde_json::to_vec(&data)?)?);
    let replies = parts.clone();
    let whole = raw.clone();
    let backend = Arc::new(FnBackend(
        move |text: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
            if !preview && text == whole {
                return Ok((String::new(), CorrectionStatus::ContextTooLong));
            }
            let idx = usize::from(!text.starts_with(&replies[0]));
            Ok((replies[idx].clone(), CorrectionStatus::Ok))
        },
    ));
    let window = Arc::new(CorrectionWindow::with_system_clock(backend));
    let mut reader = Proofreader::new(window, vec![], WritingProfile::Codex, pack)?;
    if preview {
        for end in [FRAME, 2 * FRAME] {
            reader.observe(&Update::preview(0, end, &raw));
        }
        assert!(reader.wait_active(Duration::from_secs(2)));
    }
    reader.observe(&Update::commit(
        0,
        3 * FRAME,
        &raw,
        Some(BoundaryReason::Release),
        SegmentStatus::Normal,
    ));
    let outcome = reader.apply(&raw);
    assert_eq!(reader.parts(), parts);
    assert_eq!(reader.protected_fallback_blocks, 0);
    assert_eq!(outcome, (raw, CorrectionStatus::ProtectedValue));
    Ok(())
}

#[test]
fn multilingual_values_revert_even_when_the_backend_reports_success() -> Result<(), Box<dyn Error>>
{
    let cases: Vec<[String; 2]> =
        serde_json::from_str(include_str!("../../tests/fixtures/protected_replay.json"))?;
    assert!(!cases.is_empty());
    for [raw, changed] in cases {
        let backend = Arc::new(FnBackend(
            move |_: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                Ok((changed.clone(), CorrectionStatus::Ok))
            },
        ));
        let window = Arc::new(CorrectionWindow::with_system_clock(backend));
        let expected = (raw.clone(), CorrectionStatus::ProtectedValue);
        assert_eq!(window.apply(&raw, &[], WritingProfile::Codex), expected);
        let mut reader =
            Proofreader::new(window, vec![], WritingProfile::Codex, language::french())?;
        reader.observe(&Update::commit(
            0,
            FRAME,
            &raw,
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        assert_eq!(reader.apply(&raw), expected);
    }
    Ok(())
}

#[test]
fn verbatim_session_enforces_literal_protection_in_correction_window() -> Result<(), SessionError> {
    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    let backend = Arc::new(FnBackend(
        |_raw: &str, _terms: &[String], _profile: WritingProfile, _ctx: &CorrectionContext<'_>| {
            Ok(("Run /test 43".to_owned(), CorrectionStatus::Ok))
        },
    ));
    let clock = Arc::new(FakeClock::new(1000));
    let sink = Arc::new(VecSink::new());
    let tracer = Arc::new(Tracer::new(
        TraceConfig::until(200),
        Arc::clone(&clock) as Arc<dyn TraceClock>,
        Arc::clone(&sink) as Arc<dyn crate::diagnostics::TraceSink>,
    ));
    let mut cfg = SessionConfig::new("verbatim-literals");
    cfg.mode = TranscriptionMode::Verbatim;
    cfg.correction = true;
    let mut events = Vec::new();
    struct VerbatimDecoder;
    impl SegmentRecognizer for VerbatimDecoder {
        fn decode(
            &mut self,
            _pcm: &[u8],
            _final_decode: bool,
        ) -> Result<DecodedSegment, StreamError> {
            Ok(DecodedSegment::normal("Run /doc 42"))
        }
    }
    let mut session = open_session(
        cfg,
        &BTreeMap::new(),
        |_m, _p, _t| Ok(VerbatimDecoder),
        Some(backend as Arc<dyn ProofreadBackend>),
        clock as Arc<dyn Clock>,
        tracer,
        |ev| events.push(ev),
    )?;
    session.push_packet(&loud, true, None, |ev| events.push(ev))?;
    session.finish(None, |ev| events.push(ev))?;

    let final_event = events.iter().find_map(|ev| match ev {
        SessionEvent::Final { text, status, .. } => Some((text.as_str(), *status)),
        _ => None,
    });
    assert_eq!(
        final_event,
        Some(("Run /doc 42", CorrectionStatus::ProtectedValue))
    );
    Ok(())
}

#[test]
fn non_ok_backend_status_always_forces_raw_text_across_window_and_sessions()
-> Result<(), SessionError> {
    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    struct FixedRawDecoder;
    impl SegmentRecognizer for FixedRawDecoder {
        fn decode(
            &mut self,
            _pcm: &[u8],
            _final_decode: bool,
        ) -> Result<DecodedSegment, StreamError> {
            Ok(DecodedSegment::normal("Run /doc 42"))
        }
    }

    for status in [
        CorrectionStatus::ProtectedValue,
        CorrectionStatus::Invalid,
        CorrectionStatus::Incomplete,
    ] {
        let backend = Arc::new(FnBackend(
            move |_raw: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  _ctx: &CorrectionContext<'_>| {
                Ok(("Run /test 43".to_owned(), status))
            },
        ));

        // 1. Direct CorrectionWindow::apply
        let window =
            CorrectionWindow::with_system_clock(Arc::clone(&backend) as Arc<dyn ProofreadBackend>);
        assert_eq!(
            window.apply("Run /doc 42", &[], WritingProfile::Codex),
            ("Run /doc 42".to_owned(), status)
        );

        // 2. DictationSession in both Verbatim and Clean modes
        for mode in [TranscriptionMode::Verbatim, TranscriptionMode::Clean] {
            let clock = Arc::new(FakeClock::new(1000));
            let sink = Arc::new(VecSink::new());
            let tracer = Arc::new(Tracer::new(
                TraceConfig::until(200),
                Arc::clone(&clock) as Arc<dyn TraceClock>,
                Arc::clone(&sink) as Arc<dyn crate::diagnostics::TraceSink>,
            ));
            let mut cfg = SessionConfig::new("non-ok-forces-raw");
            cfg.mode = mode;
            cfg.correction = true;
            let mut events = Vec::new();
            let mut session = open_session(
                cfg,
                &BTreeMap::new(),
                |_m, _p, _t| Ok(FixedRawDecoder),
                Some(Arc::clone(&backend) as Arc<dyn ProofreadBackend>),
                clock as Arc<dyn Clock>,
                tracer,
                |ev| events.push(ev),
            )?;
            session.push_packet(&loud, true, None, |ev| events.push(ev))?;
            session.finish(None, |ev| events.push(ev))?;
            let final_event = events.iter().find_map(|ev| match ev {
                SessionEvent::Final { text, status, .. } => Some((text.as_str(), *status)),
                _ => None,
            });
            assert_eq!(final_event, Some(("Run /doc 42", status)));
        }
    }
    Ok(())
}

#[test]
fn explicit_cancel_surfaces_panicked_proofreader_without_end_cancelled_25x()
-> Result<(), SessionError> {
    use std::sync::atomic::AtomicUsize;

    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    for _ in 0..25 {
        let early_started = Arc::new((Mutex::new(false), Condvar::new()));
        let early_bg = Arc::clone(&early_started);
        let poison_lock = Arc::new(Mutex::new(()));
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_bg = Arc::clone(&calls);

        let backend = Arc::new(FnBackend(
            move |raw: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  _ctx: &CorrectionContext<'_>| {
                let call_idx = calls_bg.fetch_add(1, Ordering::AcqRel);
                let Ok(_guard) = poison_lock.lock() else {
                    std::panic::resume_unwind(Box::new(
                        "backend must never be reentered after poison",
                    ));
                };
                if call_idx == 0 && raw == "Text here." {
                    let (lock, cvar) = &*early_bg;
                    if let Ok(mut guard) = lock.lock() {
                        *guard = true;
                        cvar.notify_all();
                    }
                    std::panic::resume_unwind(Box::new("simulated cancel panic with mutex"));
                }
                Ok((raw.to_uppercase(), CorrectionStatus::Ok))
            },
        ));

        struct ScriptedDecoder(usize);
        impl SegmentRecognizer for ScriptedDecoder {
            fn decode(
                &mut self,
                _pcm: &[u8],
                _final_decode: bool,
            ) -> Result<DecodedSegment, StreamError> {
                self.0 += 1;
                let text = if self.0 == 1 {
                    "Text here. Second draft"
                } else {
                    "Text here. Second draft grows."
                };
                Ok(DecodedSegment::normal(text))
            }
        }

        let clock = Arc::new(FakeClock::new(1000));
        let sink = Arc::new(VecSink::new());
        let tracer = Arc::new(Tracer::new(
            TraceConfig::until(200),
            Arc::clone(&clock) as Arc<dyn TraceClock>,
            Arc::clone(&sink) as Arc<dyn crate::diagnostics::TraceSink>,
        ));
        let mut cfg = SessionConfig::new("explicit-cancel-panic");
        cfg.mode = TranscriptionMode::Clean;
        cfg.correction = true;
        cfg.preview_ms = 20;
        cfg.first_preview_ms = Some(20);
        let mut events = Vec::new();
        let mut session = open_session(
            cfg,
            &BTreeMap::new(),
            |_m, _p, _t| Ok(ScriptedDecoder(0)),
            Some(backend as Arc<dyn ProofreadBackend>),
            clock as Arc<dyn Clock>,
            tracer,
            |ev| events.push(ev),
        )?;
        session.push_packet(&loud, true, None, |ev| events.push(ev))?;
        session.push_packet(&loud, true, None, |ev| events.push(ev))?;
        {
            let (lock, cvar) = &*early_started;
            if let Ok(guard) = lock.lock() {
                let waited = cvar.wait_timeout_while(guard, Duration::from_secs(2), |s| !*s);
                assert!(waited.is_ok_and(|(g, _)| *g));
            }
        }

        let err = session.cancel(|ev| events.push(ev));
        assert!(matches!(err, Err(SessionError::WorkerPanicked)));
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert!(!events.iter().any(|e| matches!(
            e,
            SessionEvent::EndCancelled { .. }
                | SessionEvent::Final { .. }
                | SessionEvent::End { .. }
        )));
        assert!(matches!(
            session.cancel(|ev| events.push(ev)),
            Err(SessionError::Terminated)
        ));
        assert!(matches!(
            session.finish(None, |ev| events.push(ev)),
            Err(SessionError::Terminated)
        ));
        assert!(matches!(
            session.push_packet(&loud, true, None, |ev| events.push(ev)),
            Err(SessionError::Terminated)
        ));
    }
    Ok(())
}

#[test]
fn earlier_paths_and_addresses_allow_a_later_confirmed_boundary() -> Result<(), SessionError> {
    for first in [
        "Open src/main.rs",
        "Contact user@example.org",
        "Run /cmd",
        "See example.org",
    ] {
        let (sent, calls) = std::sync::mpsc::channel();
        let backend = Arc::new(FnBackend(
            move |raw: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                sent.send(raw.to_owned()).unwrap();
                Ok((raw.to_owned(), CorrectionStatus::Ok))
            },
        ));
        let mut reader = proofreader(backend, Vec::new(), WritingProfile::Codex)?;
        let second = "and continue here.";
        let third = "Next sentence.";
        let commit = |start, text| {
            Update::commit(
                start,
                start + 2 * FRAME,
                text,
                Some(BoundaryReason::Pause),
                SegmentStatus::Normal,
            )
        };
        reader.observe(&commit(0, first));
        reader.observe(&commit(2 * FRAME, second));
        reader.observe(&Update::preview(4 * FRAME, 5 * FRAME, third));
        assert_eq!(reader.sent_early(), 1, "{first}");
        assert!(reader.wait_active(Duration::from_secs(2)));
        reader.observe(&commit(4 * FRAME, third));
        let raw = format!("{first} {second} {third}");
        assert_eq!(reader.apply(&raw), (raw, CorrectionStatus::Ok));
        reader.close()?;
        assert_eq!(
            calls.try_iter().collect::<Vec<_>>(),
            [format!("{first} {second}"), third.to_owned()]
        );
    }
    Ok(())
}

#[test]
fn a_later_boundary_needs_a_preview_and_confirmation_after_a_path() -> Result<(), SessionError> {
    for (preview, final_text) in [
        (None, "Next sentence."),
        (Some("Next sentence"), "next sentence."),
        (Some("Next sentence"), "Next src/lib.rs."),
    ] {
        let backend = Arc::new(FnBackend(
            |raw: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                Ok((format!("({raw})"), CorrectionStatus::Ok))
            },
        ));
        let mut reader = proofreader(backend, Vec::new(), WritingProfile::Codex)?;
        for (start, text) in [(0, "Open src/main.rs"), (FRAME, "and continue here.")] {
            reader.observe(&Update::commit(
                start,
                start + FRAME,
                text,
                Some(BoundaryReason::Pause),
                SegmentStatus::Normal,
            ));
        }
        if let Some(text) = preview {
            reader.observe(&Update::preview(2 * FRAME, 3 * FRAME, text));
            assert!(reader.wait_active(Duration::from_secs(2)));
        }
        assert_eq!(reader.sent_early(), usize::from(preview.is_some()));
        reader.observe(&Update::commit(
            2 * FRAME,
            4 * FRAME,
            final_text,
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        let raw = format!("Open src/main.rs and continue here. {final_text}");
        assert_eq!(
            reader.apply(&raw),
            (format!("({raw})"), CorrectionStatus::Ok)
        );
        reader.close()?;
    }
    Ok(())
}

#[test]
fn earlier_pending_literal_blocks_crossing_across_clean_trailing_segment()
-> Result<(), SessionError> {
    for (first, second, third) in [
        ("He said \"hello", "and then left.", "Next sentence here."),
        ("Run `cargo", "test now.", "Next sentence here."),
        (
            "Read src/main.rs then «read “this”",
            "before leaving.",
            "Next sentence here.",
        ),
        (
            "Write user@example.org and `use",
            "this command.",
            "Next sentence here.",
        ),
        (
            "Visit example.org",
            "and open src/main.rs now.",
            "Next sentence here.",
        ),
        (
            "Open src/main.rs",
            "and continue here...",
            "Next sentence here.",
        ),
        ("Open src/main.rs", "version 5.2.", "Next sentence here."),
    ] {
        let calls = Arc::new(Mutex::new(Vec::<String>::new()));
        let calls_ref = Arc::clone(&calls);
        let backend = Arc::new(FnBackend(
            move |raw: &str,
                  _terms: &[String],
                  _profile: WritingProfile,
                  _ctx: &CorrectionContext<'_>| {
                if let Ok(mut guard) = calls_ref.lock() {
                    guard.push(raw.to_owned());
                }
                Ok((raw.to_owned(), CorrectionStatus::Ok))
            },
        ));
        let mut reader = proofreader(backend, Vec::new(), WritingProfile::Codex)?;
        reader.observe(&Update::commit(
            0,
            320,
            first,
            Some(BoundaryReason::Limit),
            SegmentStatus::Normal,
        ));
        reader.observe(&Update::commit(
            320,
            640,
            second,
            Some(BoundaryReason::Pause),
            SegmentStatus::Normal,
        ));
        reader.observe(&Update::preview(640, 960, third));
        assert_eq!(reader.sent_early(), 0);
        reader.observe(&Update::commit(
            640,
            1280,
            third,
            Some(BoundaryReason::Release),
            SegmentStatus::Normal,
        ));
        let raw = format!("{first} {second} {third}");
        assert_eq!(reader.apply(&raw), (raw.clone(), CorrectionStatus::Ok));
        assert_eq!(reader.sent_early(), 0);
        let recorded = calls.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert_eq!(recorded, vec![raw]);
        reader.close()?;
    }

    // Clean multi-segment pending blocks still cross and reset state for later crossings.
    let calls = Arc::new(Mutex::new(Vec::<String>::new()));
    let calls_ref = Arc::clone(&calls);
    let backend = Arc::new(FnBackend(
        move |raw: &str,
              _terms: &[String],
              _profile: WritingProfile,
              _ctx: &CorrectionContext<'_>| {
            if let Ok(mut guard) = calls_ref.lock() {
                guard.push(raw.to_owned());
            }
            Ok((raw.to_owned(), CorrectionStatus::Ok))
        },
    ));
    let mut reader = proofreader(backend, Vec::new(), WritingProfile::Codex)?;
    reader.observe(&Update::commit(
        0,
        320,
        "First clause",
        Some(BoundaryReason::Limit),
        SegmentStatus::Normal,
    ));
    reader.observe(&Update::commit(
        320,
        640,
        "ends cleanly.",
        Some(BoundaryReason::Pause),
        SegmentStatus::Normal,
    ));
    reader.observe(&Update::preview(640, 960, "Next sentence here."));
    assert!(reader.wait_active(Duration::from_secs(2)));
    assert_eq!(reader.sent_early(), 1);
    reader.observe(&Update::commit(
        640,
        1280,
        "Next sentence here.",
        Some(BoundaryReason::Pause),
        SegmentStatus::Normal,
    ));
    reader.observe(&Update::preview(1280, 1600, "Final sentence here."));
    assert!(reader.wait_active(Duration::from_secs(2)));
    assert_eq!(reader.sent_early(), 2);
    reader.observe(&Update::commit(
        1280,
        1920,
        "Final sentence here.",
        Some(BoundaryReason::Release),
        SegmentStatus::Normal,
    ));
    let raw = "First clause ends cleanly. Next sentence here. Final sentence here.";
    assert_eq!(reader.apply(raw), (raw.to_owned(), CorrectionStatus::Ok));
    reader.close()?;
    Ok(())
}

#[test]
fn session_error_reports_each_cause_once() {
    let ctx_err = SessionError::ContextTooLong(ContextTooLong::new("budget exceeded"));
    assert!(ctx_err.source().is_none());
    assert_eq!(
        format!("{:#}", anyhow::Error::from(ctx_err)),
        "budget exceeded"
    );

    let prompt_err = SessionError::Prompt(PromptError::InvalidSessionVocabulary);
    assert!(prompt_err.source().is_none());
    assert_eq!(
        format!("{:#}", anyhow::Error::from(prompt_err)),
        "invalid session vocabulary"
    );

    let io_prompt_err = SessionError::Prompt(PromptError::Io {
        path: std::path::PathBuf::from("profiles.json"),
        source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing file"),
    });
    assert_eq!(
        io_prompt_err.source().map(ToString::to_string),
        Some("missing file".to_owned())
    );
    assert_eq!(
        format!("{:#}", anyhow::Error::from(io_prompt_err)),
        "failed to read profiles file profiles.json: missing file"
    );

    let stream_err = SessionError::Stream(StreamError::Decode("boom".to_owned()));
    assert!(stream_err.source().is_none());
    assert_eq!(
        format!("{:#}", anyhow::Error::from(stream_err)),
        "decode error: boom"
    );
}

#[test]
fn repeated_previews_do_not_spend_the_joined_transcript_budget() -> Result<(), SessionError> {
    use lexis_protocol::MAX_SERVER_EVENT_BYTES;
    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    let mut cfg = SessionConfig::new("preview-budget");
    cfg.first_preview_ms = Some(20);
    cfg.preview_ms = 20;
    let mut session = open_session(
        cfg,
        &BTreeMap::new(),
        |_, _, _| {
            Ok(ConstDecoder(DecodedSegment::normal(
                "x".repeat(MAX_SERVER_EVENT_BYTES / 2),
            )))
        },
        None,
        Arc::new(FakeClock::new(0)),
        Arc::new(Tracer::disabled()),
        |_| {},
    )?;
    for _ in 0..3 {
        session.push_packet(&loud, true, None, |_| {})?;
    }
    let remaining = Config::default().segmentation.max_segment_samples() - 3 * FRAME;
    session.push_audio_chunk(
        &1000i16.to_le_bytes().repeat(remaining),
        false,
        None,
        |_| {},
    )?;
    session.push_packet(&loud, true, None, |_| {})?;
    // Both halves fit independently. The joining space is one byte too many.
    assert!(matches!(
        session.finish(None, |_| {}),
        Err(SessionError::TranscriptTooLong)
    ));
    Ok(())
}

#[test]
fn oversized_replacements_abort_capture_and_release_before_proofreading() -> Result<(), SessionError>
{
    use lexis_protocol::{MAX_SERVER_EVENT_BYTES, MAX_TERM_BYTES};
    let segment = 1000i16
        .to_le_bytes()
        .repeat(Config::default().segmentation.max_segment_samples());
    let half = MAX_SERVER_EVENT_BYTES / (MAX_TERM_BYTES * 2);
    for (count, during_capture) in [(2 * half, true), (half, false)] {
        let mut cfg = SessionConfig::new("expansion");
        cfg.correction = true;
        cfg.replacements.push(crate::replacements::Replacement {
            heard: "a".into(),
            written: "x".repeat(MAX_TERM_BYTES),
        });
        let calls = Arc::new(AtomicU64::new(0));
        let observed = Arc::clone(&calls);
        let backend = Arc::new(FnBackend(
            move |raw: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                observed.fetch_add(1, Ordering::Relaxed);
                Ok((raw.to_owned(), CorrectionStatus::Ok))
            },
        ));
        let mut session = open_session(
            cfg,
            &BTreeMap::new(),
            |_, _, _| Ok(ConstDecoder(DecodedSegment::normal("a ".repeat(count)))),
            Some(backend),
            Arc::new(FakeClock::new(0)),
            Arc::new(Tracer::disabled()),
            |_| {},
        )?;
        let window = session.window().expect("correction enabled");
        let mut emitted = false;
        let result = if during_capture {
            session.push_audio_chunk(&segment, false, None, |_| emitted = true)
        } else {
            // The first expansion fits. The second commit would exceed the
            // cumulative limit even though it also fits on its own.
            session.push_audio_chunk(&segment, false, None, |_| {})?;
            session.push_packet(&segment[..FRAME_BYTES], false, None, |_| {})?;
            session.finish(None, |_| emitted = true)
        };
        assert!(matches!(result, Err(SessionError::TranscriptTooLong)));
        assert!(!emitted);
        assert!(window.is_cancelled());
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert!(matches!(
            session.finish(None, |_| {}),
            Err(SessionError::Terminated)
        ));
    }
    Ok(())
}

#[test]
fn replacements_rewrite_every_update_and_guard_the_proofread() -> Result<(), SessionError> {
    use crate::replacements::{Replacement, ReplacementError};

    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    let pair = |heard: &str, written: &str| Replacement {
        heard: heard.to_owned(),
        written: written.to_owned(),
    };
    let rewritten = "Open Zorca and the TangoDelta";
    for (proofread, expected, status) in [
        (
            "Open Zorca and the TangoDelta.",
            "Open Zorca and the TangoDelta.",
            CorrectionStatus::Ok,
        ),
        (
            "Open the zebra and the TangoDelta.",
            rewritten,
            CorrectionStatus::ProtectedValue,
        ),
    ] {
        let proofread_inputs = Arc::new(Mutex::new(Vec::new()));
        let inputs = Arc::clone(&proofread_inputs);
        let backend = Arc::new(FnBackend(
            move |raw: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                inputs.lock().unwrap().push(raw.to_owned());
                Ok((proofread.to_owned(), CorrectionStatus::Ok))
            },
        ));
        let mut cfg = SessionConfig::new("pairs");
        cfg.mode = TranscriptionMode::Verbatim;
        cfg.correction = true;
        cfg.replacements = vec![pair("zorka", "Zorca"), pair("tango delta", "TangoDelta")];
        let mut events = Vec::new();
        let mut session = open_session(
            cfg,
            &BTreeMap::new(),
            |_m, _p, _t| {
                Ok(ConstDecoder(DecodedSegment::normal(
                    "Open Zorka and the Tango  delta",
                )))
            },
            Some(backend as Arc<dyn ProofreadBackend>),
            Arc::new(FakeClock::new(1000)) as Arc<dyn Clock>,
            Arc::new(Tracer::disabled()),
            |ev| events.push(ev),
        )?;
        session.push_packet(&loud, true, None, |ev| events.push(ev))?;
        session.finish(None, |ev| events.push(ev))?;

        assert!(matches!(
            events.first(),
            Some(SessionEvent::Opened {
                replacement_count: 2,
                ..
            })
        ));
        let mut updates = 0;
        for event in &events {
            match event {
                SessionEvent::Update { update, .. } if !update.text.is_empty() => {
                    assert_eq!(update.text, rewritten);
                    updates += 1;
                }
                SessionEvent::Raw { text, .. } => assert_eq!(text, rewritten),
                SessionEvent::Final {
                    text,
                    status: actual,
                    ..
                } => assert_eq!((text.as_str(), *actual), (expected, status)),
                _ => {}
            }
        }
        assert!(updates > 0);
        assert_eq!(*proofread_inputs.lock().unwrap(), [rewritten]);
    }

    let mut invalid = SessionConfig::new("invalid-pairs");
    invalid.replacements = vec![pair("...", "x")];
    let opened = open_session(
        invalid,
        &BTreeMap::new(),
        |_m, _p, _t| Ok(ConstDecoder(DecodedSegment::normal("x"))),
        None,
        Arc::new(FakeClock::new(1000)) as Arc<dyn Clock>,
        Arc::new(Tracer::disabled()),
        |_| {},
    );
    assert!(matches!(
        opened,
        Err(SessionError::InvalidReplacements(
            ReplacementError::InvalidForm
        ))
    ));
    Ok(())
}

#[test]
fn replacements_protect_a_written_form_overlapping_the_previous_word() -> Result<(), SessionError> {
    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    for mode in [TranscriptionMode::Verbatim, TranscriptionMode::Clean] {
        let backend = Arc::new(FnBackend(
            |raw: &str, _: &[String], _: WritingProfile, _: &CorrectionContext<'_>| {
                assert_eq!(raw, "Hugo go go");
                Ok(("Hugo go".to_owned(), CorrectionStatus::Ok))
            },
        ));
        let mut cfg = SessionConfig::new("overlap");
        cfg.mode = mode;
        cfg.correction = true;
        cfg.replacements.push(crate::replacements::Replacement {
            heard: "double go".to_owned(),
            written: "go go".to_owned(),
        });
        let mut session = open_session(
            cfg,
            &BTreeMap::new(),
            |_, _, _| Ok(ConstDecoder(DecodedSegment::normal("Hugo double go"))),
            Some(backend),
            Arc::new(FakeClock::new(0)),
            Arc::new(Tracer::disabled()),
            |_| {},
        )?;
        session.push_packet(&loud, true, None, |_| {})?;
        let mut result = None;
        session.finish(None, |event| {
            if let SessionEvent::Final { text, status, .. } = event {
                result = Some((text, status));
            }
        })?;
        assert_eq!(
            result,
            Some(("Hugo go go".to_owned(), CorrectionStatus::ProtectedValue)),
            "{mode:?}"
        );
    }
    Ok(())
}

#[test]
fn failed_crossing_skips_subsequent_speculative_prefix_job() -> Result<(), SessionError> {
    let backend = Arc::new(FnBackend(
        |raw: &str, _terms: &[String], _profile: WritingProfile, _ctx: &CorrectionContext<'_>| {
            if raw == "First sentence." {
                return Ok((String::new(), CorrectionStatus::Invalid));
            }
            Ok((raw.to_owned(), CorrectionStatus::Ok))
        },
    ));
    let mut reader = proofreader(backend, Vec::new(), WritingProfile::Codex)?;
    reader.observe(&Update::commit(
        0,
        320,
        "First sentence.",
        Some(BoundaryReason::Pause),
        SegmentStatus::Normal,
    ));
    reader.observe(&Update::preview(320, 640, "Second sentence. Third part"));
    assert_eq!(reader.sent_early(), 1);
    assert!(reader.wait_active(Duration::from_secs(2)));
    // Crossing failed with Invalid; preview 2 must not speculate on a prefix.
    reader.observe(&Update::preview(
        320,
        960,
        "Second sentence. Third part grows.",
    ));
    assert_eq!(reader.sent_early(), 1);
    reader.close()?;
    Ok(())
}

#[test]
fn session_trims_terms_keeps_replacements_out_of_them_and_counts_retries_without_tracer()
-> Result<(), SessionError> {
    use crate::replacements::Replacement;

    let loud = 1000i16.to_le_bytes().repeat(FRAME);
    let captured_decoder_terms = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured_proofread_terms = Arc::new(Mutex::new(Vec::<String>::new()));
    let proofread_terms_ref = Arc::clone(&captured_proofread_terms);
    let backend = Arc::new(FnBackend(
        move |raw: &str,
              terms: &[String],
              _profile: WritingProfile,
              _ctx: &CorrectionContext<'_>| {
            if let Ok(mut guard) = proofread_terms_ref.lock() {
                *guard = terms.to_vec();
            }
            Ok((raw.to_owned(), CorrectionStatus::Ok))
        },
    ));
    let mut cfg = SessionConfig::new("trimmed-terms");
    cfg.mode = TranscriptionMode::Verbatim;
    cfg.correction = true;
    cfg.dictionary = vec!["  alpha  ".to_owned(), "Zorca".to_owned()];
    cfg.replacements = vec![
        Replacement {
            heard: "zorka".to_owned(),
            written: "Zorca".to_owned(),
        },
        Replacement {
            heard: "tango".to_owned(),
            written: "TangoDelta".to_owned(),
        },
    ];
    let mut events = Vec::new();
    let clock = Arc::new(FakeClock::new(1000));
    let sink = Arc::new(VecSink::new());
    let tracer = Arc::new(Tracer::new(
        TraceConfig::until(200),
        Arc::clone(&clock) as Arc<dyn TraceClock>,
        Arc::clone(&sink) as Arc<dyn crate::diagnostics::TraceSink>,
    ));
    let decoder_terms_ref = Arc::clone(&captured_decoder_terms);
    let mut session = open_session(
        cfg,
        &BTreeMap::new(),
        |_m, _p, terms| {
            if let Ok(mut guard) = decoder_terms_ref.lock() {
                *guard = terms.to_vec();
            }
            Ok(ConstDecoder(DecodedSegment {
                text: "see zorka tango".to_owned(),
                valid: true,
                status: SegmentStatus::RetriedEmpty,
                verified_tokens: 1,
            }))
        },
        Some(backend as Arc<dyn ProofreadBackend>),
        clock as Arc<dyn Clock>,
        tracer,
        |ev| events.push(ev),
    )?;
    assert_eq!(session.effective_terms(), &["alpha", "Zorca"]);
    session.push_packet(&loud, true, None, |ev| events.push(ev))?;
    session.finish(None, |ev| events.push(ev))?;

    assert_eq!(
        captured_decoder_terms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_slice(),
        &["alpha", "Zorca"]
    );
    assert_eq!(
        captured_proofread_terms
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_slice(),
        &["alpha", "Zorca"]
    );
    let trace_events = sink.events().unwrap_or_default();
    let seg = trace_events
        .iter()
        .find(|ev| ev["lexis_trace"] == "segment")
        .expect("segment event");
    // Pre-replacement ASR text is "see zorka tango" (no "Zorca" hit).
    assert_eq!(seg["dictionary_hits"], 0);
    let end = trace_events
        .iter()
        .find(|ev| ev["lexis_trace"] == "end")
        .expect("end event");
    assert_eq!(end["retries"], 1);
    assert_eq!(end["cleanup_ms"], 0.0);
    Ok(())
}
