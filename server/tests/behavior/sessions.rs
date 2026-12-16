//! Release deadline, cancellation and isolation between sessions.

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::Duration,
};

use anyhow::{Context, Result};

use lexis_server::{
    diagnostics::{TraceClock, TraceConfig, TraceSink, Tracer, VecSink},
    progressive::{
        Clock, CorrectionContext, CorrectionStatus, CorrectionWindow, ProofreadBackend,
        Proofreader, SessionConfig, SessionEvent, StopReason,
    },
    prompts::{TranscriptionMode, WritingProfile},
    streaming::{BoundaryReason, DecodedSegment, FRAME, SegmentStatus, Update},
};

use crate::support::{
    FnBackend, FnRecognizer, ManualClock, Signal, french, open_session, pcm_samples, release,
};

#[test]
fn deadlines_cancellation_and_session_isolation() -> Result<()> {
    // 1. The final recognition does not consume the release deadline.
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
                assert_eq!(ctx.deadline(), Some(Duration::from_secs(110) + release()));
                gen_clock.set_mono_ms(124_000);
                assert!(!ctx.stopped());
                Ok(("edited".to_owned(), CorrectionStatus::Ok))
            },
        ));

        let mut cfg = SessionConfig::new("deadline-asr");
        cfg.mode = mode;
        cfg.correction = true;
        let mut events = Vec::new();
        let mut session = open_session(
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
            release(),
        ));
        let mut reader = Proofreader::new(
            Arc::clone(&window),
            Vec::new(),
            WritingProfile::Codex,
            french(),
        )?;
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
            reader.apply(raw),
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
        let mut sess1 = open_session(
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
            let mut sess_mid = open_session(
                cfg_mid,
                &BTreeMap::new(),
                |_m, _p, _t| {
                    Ok(FnRecognizer(|_pcm: &[u8], _| {
                        Ok(DecodedSegment::normal("stale-post-raw-text"))
                    }))
                },
                Some(blocking_backend as Arc<dyn ProofreadBackend>),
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
        let mut sess2 = open_session(
            cfg2,
            &BTreeMap::new(),
            |_m, _p, _t| {
                Ok(FnRecognizer(|_pcm: &[u8], _| {
                    Ok(DecodedSegment::normal("hello"))
                }))
            },
            Some(backend as Arc<dyn ProofreadBackend>),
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
    Ok(())
}
