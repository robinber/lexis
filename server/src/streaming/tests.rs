use std::{error::Error, sync::Arc};

use crate::{config::Config, prompts::TranscriptionMode};

use super::{
    test_support::{FnRecognizer, pcm_sample},
    *,
};

fn segmenter(policy: Policy) -> Result<Segmenter, StreamError> {
    Segmenter::new(policy, 3700, 9000, 240, 115.0)
}

fn clean_segmenter() -> Result<Segmenter, StreamError> {
    Config::default().segmenter(TranscriptionMode::Clean)
}

fn chunk_irregular(pcm: &[u8], sizes: &[usize]) -> Vec<Result<(Vec<u8>, bool), StreamError>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < pcm.len() {
        let n = sizes[pos % sizes.len()];
        let end = (pos + n).min(pcm.len());
        out.push(Ok((pcm[pos..end].to_vec(), true)));
        pos = end;
    }
    out
}

#[test]
fn long_stream_splits_on_nine_second_limit() -> Result<(), StreamError> {
    let pcm = pcm_sample(1300, 22 * RATE + 13);
    for policy in [Policy::Fixed, Policy::Pause] {
        let mut cfg = StreamConfig::new(segmenter(policy)?);
        cfg.first_preview_ms = None;
        let updates = stream_packets(
            chunk_irregular(&pcm, &[333, 77, 640]),
            cfg,
            FnRecognizer(|buf: &[u8], _| Ok(DecodedSegment::normal(buf.len().to_string()))),
            None,
        )?;
        let commits: Vec<&Update> = updates
            .iter()
            .filter(|u| u.kind == UpdateKind::Commit)
            .collect();
        let reasons: Vec<Option<BoundaryReason>> = commits.iter().map(|u| u.reason).collect();
        assert_eq!(
            reasons,
            vec![
                Some(BoundaryReason::Limit),
                Some(BoundaryReason::Limit),
                Some(BoundaryReason::Release),
            ]
        );
        assert_eq!(
            updates.last().map(|u| (u.kind, u.end)),
            Some((UpdateKind::End, 22 * RATE + 13))
        );
    }
    Ok(())
}

#[test]
fn quiet_tail_skips_asr_and_preserves_offsets() -> Result<(), StreamError> {
    let mut prefix = pcm_sample(1300, 4 * RATE);
    prefix.extend_from_slice(&vec![0u8; 240 * 32]);
    for duration in [1usize, 208, 319, 320, 1600] {
        let mut full = prefix.clone();
        full.extend_from_slice(&pcm_sample(20, duration));
        let mut calls = 0usize;
        let cfg = StreamConfig::new(segmenter(Policy::Pause)?);
        let updates = stream_packets(
            chunk_irregular(&full, &[333, 77, 640]),
            cfg,
            FnRecognizer(|_: &[u8], final_decode: bool| {
                if final_decode {
                    calls += 1;
                }
                Ok(DecodedSegment::normal("ok"))
            }),
            None,
        )?;
        let commits: Vec<&Update> = updates
            .iter()
            .filter(|u| u.kind == UpdateKind::Commit)
            .collect();
        assert_eq!(commits.len(), 2);
        assert_eq!(calls, 1);
        assert_eq!(commits[0].reason, Some(BoundaryReason::Pause));
        assert_eq!(commits[1].status, SegmentStatus::QuietTail);
        assert_eq!(commits[1].text, "");
        assert_eq!(commits[1].end, prefix.len() / 2 + duration);
    }
    Ok(())
}

#[test]
fn digital_silence_never_invokes_recognizer() -> Result<(), StreamError> {
    let packets: Vec<Result<(Vec<u8>, bool), StreamError>> = (0..50)
        .map(|_| Ok((vec![0u8; FRAME_BYTES], true)))
        .collect();
    let mut called = false;
    let updates = stream_packets(
        packets,
        StreamConfig::new(segmenter(Policy::Pause)?),
        FnRecognizer(|_: &[u8], _| {
            called = true;
            Ok(DecodedSegment::normal("unexpected"))
        }),
        None,
    )?;
    assert!(!called);
    let commits: Vec<&str> = updates
        .iter()
        .filter(|u| u.kind == UpdateKind::Commit)
        .map(|u| u.text.as_str())
        .collect();
    assert_eq!(commits, vec![""]);
    Ok(())
}

#[test]
fn retry_decoder_forwards_draft_and_retries_without_dictionary() -> Result<(), StreamError> {
    #[derive(Default)]
    struct FakeBackend {
        encodes: usize,
        calls: Vec<(Vec<String>, Vec<u32>)>,
        responses: Vec<RawDecode>,
    }

    impl RawBackend for FakeBackend {
        type Features = usize;

        fn encode(&mut self, pcm: &[u8]) -> Result<Self::Features, StreamError> {
            self.encodes += 1;
            Ok(pcm.len())
        }

        fn decode(
            &mut self,
            _features: &Self::Features,
            terms: &[String],
            draft: &[u32],
        ) -> Result<RawDecode, StreamError> {
            self.calls.push((terms.to_vec(), draft.to_vec()));
            if self.responses.is_empty() {
                return Err(StreamError::Decode("no response".to_owned()));
            }
            Ok(self.responses.remove(0))
        }
    }

    let backend = FakeBackend {
        encodes: 0,
        calls: Vec::new(),
        responses: vec![
            RawDecode {
                text: "draft".to_owned(),
                eos: true,
                tokens: vec![10, 11, 3],
                verified: 0,
            },
            RawDecode {
                text: "bad\u{fffd}".to_owned(),
                eos: true,
                tokens: vec![10, 12],
                verified: 1,
            },
            RawDecode {
                text: "recovered".to_owned(),
                eos: true,
                tokens: vec![20, 3],
                verified: 0,
            },
        ],
    };
    let mut decoder = RetryDecoder::new(backend, vec!["Tokio".to_owned()], true);
    let pcm1 = pcm_sample(500, 320);
    let p1 = decoder.decode(&pcm1, false)?;
    assert!(p1.valid);
    assert_eq!(p1.text, "draft");

    let mut pcm2 = pcm1.clone();
    pcm2.extend_from_slice(&pcm_sample(500, 320));
    let final_seg = decoder.decode(&pcm2, true)?;
    assert!(final_seg.valid);
    assert_eq!(final_seg.text, "recovered");
    assert_eq!(final_seg.status, SegmentStatus::RetriedEmpty);
    assert_eq!(decoder.backend().encodes, 2);
    assert_eq!(
        decoder.backend().calls,
        vec![
            (vec!["Tokio".to_owned()], vec![]),
            (vec!["Tokio".to_owned()], vec![10, 11, 3]),
            (vec![], vec![]),
        ]
    );
    Ok(())
}

#[test]
fn preview_cadence_and_backlog_suppression() -> Result<(), StreamError> {
    let mut cfg = StreamConfig::new(segmenter(Policy::Pause)?);
    cfg.first_preview_ms = Some(240);
    cfg.preview_ms = 480;
    let mut processor = StreamProcessor::new(
        cfg,
        FnRecognizer(|buf: &[u8], _| Ok(DecodedSegment::normal(format!("len={}", buf.len())))),
    )?;
    let frame = pcm_sample(800, FRAME);
    let mut events = Vec::new();
    // 12 frames = 240 ms; suppress preview with backlog_empty = false.
    for _ in 0..12 {
        processor.push_packet(&frame, false, None, |u| events.push(u))?;
    }
    assert!(events.is_empty());
    // Next frame with empty backlog fires the first preview.
    processor.push_packet(&frame, true, None, |u| events.push(u))?;
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].kind, UpdateKind::Preview);
    assert_eq!(events[0].end, 13 * FRAME);
    // Next 23 frames (460 ms < 480 ms) produce no preview; 24th frame (480 ms) fires.
    for _ in 0..23 {
        processor.push_packet(&frame, true, None, |u| events.push(u))?;
    }
    assert_eq!(events.len(), 1);
    processor.push_packet(&frame, true, None, |u| events.push(u))?;
    assert_eq!(events.len(), 2);
    assert_eq!(events[1].end, 37 * FRAME);
    Ok(())
}

#[test]
fn each_due_preview_uses_new_audio_and_a_cut_wins_over_the_last_preview() -> Result<(), StreamError>
{
    let frame = pcm_sample(800, FRAME);
    for (interval, count, input_ms) in [(480, 20, 95_640), (720, 14, 68_280), (960, 11, 54_600)] {
        let mut cfg = StreamConfig::new(segmenter(Policy::Fixed)?);
        cfg.first_preview_ms = Some(240);
        cfg.preview_ms = interval;
        let mut calls = Vec::new();
        let mut updates = Vec::new();
        let mut processor = StreamProcessor::new(
            cfg,
            FnRecognizer(|buf: &[u8], final_decode| {
                calls.push((buf.len() / 2, final_decode));
                Ok(DecodedSegment::normal("same words"))
            }),
        )?;
        for _ in 0..(9 * RATE / FRAME) {
            processor.push_packet(&frame, true, None, |u| updates.push(u))?;
            processor.push_packet(&[], true, None, |u| updates.push(u))?;
        }
        assert_eq!(calls.len(), count);
        assert_eq!(updates.len(), count);
        assert_eq!(calls.first(), Some(&(12 * FRAME, false)));
        assert_eq!(calls.last(), Some(&(9 * RATE, true)));
        assert!(calls.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(
            calls.iter().map(|(n, _)| n).sum::<usize>(),
            input_ms * RATE / 1000
        );
    }
    Ok(())
}

#[test]
fn quiet_frames_keep_the_preview_that_can_confirm_a_sentence() -> Result<(), StreamError> {
    // At 2,640 ms the proofreader can see a sentence for the first time.
    // It needs the 3,120 ms preview to confirm it before release at 3,500 ms.
    let mut pcm = pcm_sample(800, 132 * FRAME);
    pcm.extend(pcm_sample(20, 43 * FRAME));
    let mut calls = Vec::new();
    let events = stream_packets(
        chunk_irregular(&pcm, &[FRAME_BYTES]),
        StreamConfig::new(clean_segmenter()?),
        FnRecognizer(|buf: &[u8], final_decode| {
            calls.push((buf.len() / FRAME_BYTES, final_decode));
            Ok(DecodedSegment::normal("draft"))
        }),
        None,
    )?;
    let previews: Vec<_> = events
        .iter()
        .filter(|update| update.kind == UpdateKind::Preview)
        .map(|update| update.end / FRAME)
        .collect();
    assert_eq!(previews, [12, 36, 60, 84, 108, 132, 156]);
    assert!(calls.ends_with(&[(132, false), (156, false), (175, true)]));
    Ok(())
}

#[test]
fn pause_cut_takes_priority_over_a_due_preview() -> Result<(), StreamError> {
    let mut pcm = pcm_sample(800, 12 * FRAME);
    pcm.extend(pcm_sample(20, 24 * FRAME));
    pcm.extend(pcm_sample(800, 24 * FRAME));
    for policy in [Policy::Pause, Policy::Fixed] {
        let events = stream_packets(
            chunk_irregular(&pcm, &[FRAME_BYTES]),
            StreamConfig::new(Segmenter::new(policy, 720, 9000, 440, 115.0)?),
            FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal("draft"))),
            None,
        )?;
        assert_eq!(events[0], Update::preview(0, 12 * FRAME, "draft"));
        if policy == Policy::Pause {
            assert_eq!(events[1].reason, Some(BoundaryReason::Pause));
            assert_eq!(events[1].end, 36 * FRAME);
            assert_eq!(events[2], Update::preview(36 * FRAME, 60 * FRAME, "draft"));
        } else {
            assert_eq!(events[1], Update::preview(0, 36 * FRAME, "draft"));
            assert_eq!(events[2], Update::preview(0, 60 * FRAME, "draft"));
        }
    }
    Ok(())
}

#[test]
fn release_after_quiet_preview_decodes_all_samples() -> Result<(), StreamError> {
    let mut pcm = pcm_sample(800, 12 * FRAME);
    pcm.extend(pcm_sample(0, 24 * FRAME + 13));
    let mut calls = Vec::new();
    let events = stream_packets(
        chunk_irregular(&pcm, &[127, 640, 301]),
        StreamConfig::new(clean_segmenter()?),
        FnRecognizer(|buf: &[u8], final_decode| {
            calls.push((buf.len(), final_decode));
            assert_eq!(buf, &pcm[..buf.len()]);
            Ok(DecodedSegment::normal("draft"))
        }),
        None,
    )?;
    assert_eq!(
        calls,
        [
            (12 * FRAME_BYTES, false),
            (36 * FRAME_BYTES, false),
            (pcm.len(), true)
        ]
    );
    assert_eq!(events[1], Update::preview(0, 36 * FRAME, "draft"));
    assert_eq!(events[2].reason, Some(BoundaryReason::Release));
    assert_eq!(events[2].end, pcm.len() / 2);
    Ok(())
}

#[test]
fn quiet_frames_do_not_hide_new_speech_or_delay_an_empty_preview() -> Result<(), StreamError> {
    // At 13 loud frames there is new speech after the first preview,
    // even though the trailing quiet period exceeds the pause threshold.
    for (loud_frames, text) in [(0, "soft"), (12, ""), (13, "draft")] {
        let mut pcm = pcm_sample(800, loud_frames * FRAME);
        pcm.extend(pcm_sample(20, (36 - loud_frames) * FRAME));
        let events = stream_packets(
            chunk_irregular(&pcm, &[FRAME_BYTES]),
            StreamConfig::new(clean_segmenter()?),
            FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal(text))),
            None,
        )?;
        assert_eq!(events[0], Update::preview(0, 12 * FRAME, text));
        assert_eq!(events[1], Update::preview(0, 36 * FRAME, text));
    }
    Ok(())
}

#[test]
fn retry_decoder_preserves_cached_features_across_decode_error() -> Result<(), StreamError> {
    struct FeatureEchoBackend {
        fail_on_b: bool,
    }

    impl RawBackend for FeatureEchoBackend {
        type Features = Vec<u8>;

        fn encode(&mut self, pcm: &[u8]) -> Result<Self::Features, StreamError> {
            Ok(pcm.to_vec())
        }

        fn decode(
            &mut self,
            features: &Self::Features,
            terms: &[String],
            _draft: &[u32],
        ) -> Result<RawDecode, StreamError> {
            if features == &[2, 0] && self.fail_on_b {
                return Err(StreamError::Decode(
                    "transient decode error on B".to_owned(),
                ));
            }
            if !terms.is_empty() {
                return Ok(RawDecode {
                    text: String::new(),
                    eos: false,
                    tokens: vec![],
                    verified: 0,
                });
            }
            Ok(RawDecode {
                text: format!("feat={features:?}"),
                eos: true,
                tokens: vec![3],
                verified: 0,
            })
        }
    }

    let mut decoder = RetryDecoder::new(
        FeatureEchoBackend { fail_on_b: true },
        vec!["x".to_owned()],
        true,
    );
    let preview_a = decoder.decode(&[1, 0], false)?;
    assert!(!preview_a.valid);
    let preview_b = decoder.decode(&[2, 0], false);
    assert!(matches!(preview_b, Err(StreamError::Decode(_))));
    let final_a = decoder.decode(&[1, 0], true)?;
    assert!(final_a.valid);
    assert_eq!(final_a.status, SegmentStatus::RetriedEmpty);
    assert_eq!(final_a.text, "feat=[1, 0]");
    Ok(())
}

#[test]
fn retry_decoder_propagates_primary_verified_count_to_timings_trace() -> Result<(), Box<dyn Error>>
{
    use crate::diagnostics::{SystemTraceClock, Timings, TraceConfig, Tracer, VecSink};

    struct VerifiedRetryBackend {
        fallback_ok: bool,
    }

    impl RawBackend for VerifiedRetryBackend {
        type Features = usize;

        fn encode(&mut self, pcm: &[u8]) -> Result<Self::Features, StreamError> {
            Ok(pcm.len())
        }

        fn decode(
            &mut self,
            features: &Self::Features,
            terms: &[String],
            draft: &[u32],
        ) -> Result<RawDecode, StreamError> {
            if !terms.is_empty() {
                if draft.is_empty() {
                    Ok(RawDecode {
                        text: format!("preview-{features}"),
                        eos: true,
                        tokens: vec![10, 11, 3],
                        verified: 0,
                    })
                } else {
                    Ok(RawDecode {
                        text: "truncated".to_owned(),
                        eos: false,
                        tokens: vec![10, 11],
                        verified: 2,
                    })
                }
            } else if self.fallback_ok {
                Ok(RawDecode {
                    text: "recovered".to_owned(),
                    eos: true,
                    tokens: vec![20, 3],
                    verified: 0,
                })
            } else {
                Ok(RawDecode {
                    text: "bad\u{fffd}".to_owned(),
                    eos: true,
                    tokens: vec![20, 3],
                    verified: 0,
                })
            }
        }
    }

    for (reuse_drafts, fallback_ok, expected_status, expected_verified) in [
        (true, true, "retried_empty", 2usize),
        (true, false, "unresolved", 2usize),
        (false, true, "normal", 0usize),
    ] {
        let sink = Arc::new(VecSink::new());
        let clock = Arc::new(SystemTraceClock::new());
        let until = (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs())
            + 3600) as i64;
        let tracer = Arc::new(Tracer::new(TraceConfig::until(until), clock, sink.clone()));
        let terms = vec!["Tokio".to_owned()];
        let decoder = RetryDecoder::new(
            VerifiedRetryBackend { fallback_ok },
            terms.clone(),
            reuse_drafts,
        );
        let mut timings = Timings::new(decoder, &terms, tracer);
        let pcm1 = pcm_sample(500, 320);
        let _ = timings.decode(&pcm1, false)?;
        let mut pcm2 = pcm1.clone();
        pcm2.extend_from_slice(&pcm_sample(500, 320));
        let res = timings.decode(&pcm2, true)?;
        assert_eq!(res.verified_tokens, expected_verified);
        let update = if res.valid {
            Update::commit(0, 640, res.text, Some(BoundaryReason::Release), res.status)
        } else {
            Update {
                kind: UpdateKind::Review,
                ..Update::commit(0, 640, res.text, Some(BoundaryReason::Release), res.status)
            }
        };
        timings.observe(&update);
        let events = sink.events()?;
        let seg = events
            .iter()
            .find(|ev| ev["lexis_trace"] == "segment")
            .ok_or("missing segment trace")?;
        assert_eq!(seg["status"], expected_status);
        assert_eq!(seg["verified_tokens"], expected_verified);
    }
    Ok(())
}

#[test]
fn stream_processor_errors_are_strictly_terminal() -> Result<(), StreamError> {
    let mut proc = StreamProcessor::new(
        StreamConfig::new(segmenter(Policy::Pause)?),
        FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal("ok"))),
    )?;
    let mut events = Vec::new();
    let mut flushed = false;
    let mut obs = |_frame: &[u8], flush: bool| {
        if flush {
            flushed = true;
        }
    };
    proc.push_packet(&pcm_sample(900, FRAME), false, Some(&mut obs), |u| {
        events.push(u)
    })?;
    let err = proc.push_packet(&vec![0u8; FRAME_BYTES + 1], true, Some(&mut obs), |u| {
        events.push(u)
    });
    assert!(matches!(err, Err(StreamError::PacketTooLarge { .. })));
    assert_eq!(
        proc.push_packet(&pcm_sample(900, FRAME), true, Some(&mut obs), |u| {
            events.push(u)
        }),
        Err(StreamError::Terminated)
    );
    assert_eq!(
        proc.finish(Some(&mut obs), |u| events.push(u)),
        Err(StreamError::Terminated)
    );
    // Cancelling after an error must not clear the terminal error state.
    proc.cancel();
    assert_eq!(
        proc.push_packet(&pcm_sample(900, FRAME), true, Some(&mut obs), |u| {
            events.push(u)
        }),
        Err(StreamError::Terminated)
    );
    assert_eq!(
        proc.finish(Some(&mut obs), |u| events.push(u)),
        Err(StreamError::Terminated)
    );
    assert!(!flushed);
    assert!(events.is_empty());
    Ok(())
}

#[test]
fn stream_processor_cancel_and_finish_are_idempotent_no_ops() -> Result<(), StreamError> {
    let frame = pcm_sample(900, FRAME);

    // Cancel on an active processor suppresses subsequent pushes and finish.
    let mut cancelled = StreamProcessor::new(
        StreamConfig::new(segmenter(Policy::Pause)?),
        FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal("ok"))),
    )?;
    let mut events = Vec::new();
    cancelled.push_packet(&frame, false, None, |u| events.push(u))?;
    cancelled.cancel();
    cancelled.push_packet(&frame, true, None, |u| events.push(u))?;
    cancelled.finish(None, |u| events.push(u))?;
    assert!(events.is_empty());

    // Finish transitions to closed; subsequent pushes, finish, and cancel emit nothing.
    let mut closed = StreamProcessor::new(
        StreamConfig::new(segmenter(Policy::Pause)?),
        FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal("ok"))),
    )?;
    let mut closed_events = Vec::new();
    closed.push_packet(&frame, false, None, |u| closed_events.push(u))?;
    closed.finish(None, |u| closed_events.push(u))?;
    let count_after_finish = closed_events.len();
    assert_eq!(count_after_finish, 2);
    closed.push_packet(&frame, true, None, |u| closed_events.push(u))?;
    closed.finish(None, |u| closed_events.push(u))?;
    closed.cancel();
    closed.finish(None, |u| closed_events.push(u))?;
    assert_eq!(closed_events.len(), count_after_finish);
    Ok(())
}

#[test]
fn retry_decoder_cache_hit_and_replace_terms_final_decode_reuse_features() -> Result<(), StreamError>
{
    #[derive(Default)]
    struct CountingBackend {
        encodes: usize,
        decodes: usize,
    }

    impl RawBackend for CountingBackend {
        type Features = Vec<u8>;

        fn encode(&mut self, pcm: &[u8]) -> Result<Self::Features, StreamError> {
            self.encodes += 1;
            Ok(pcm.to_vec())
        }

        fn decode(
            &mut self,
            features: &Self::Features,
            terms: &[String],
            _draft: &[u32],
        ) -> Result<RawDecode, StreamError> {
            self.decodes += 1;
            if terms == ["fail"] {
                return Ok(RawDecode {
                    text: "bad\u{fffd}".to_owned(),
                    eos: false,
                    tokens: vec![],
                    verified: 0,
                });
            }
            Ok(RawDecode {
                text: format!("ok:{}:{}", features.len(), terms.join(",")),
                eos: true,
                tokens: vec![10, 3],
                verified: 2,
            })
        }
    }

    let mut decoder = RetryDecoder::new(CountingBackend::default(), vec!["init".to_owned()], true);
    let pcm = pcm_sample(400, 16);
    let first = decoder.decode(&pcm, false)?;
    assert_eq!(first.verified_tokens, 2);
    assert_eq!(decoder.backend().encodes, 1);
    assert_eq!(decoder.backend().decodes, 1);

    // Cache hit on identical preview reports 0 newly verified tokens and runs no backend calls.
    let hit = decoder.decode(&pcm, false)?;
    assert_eq!(hit.verified_tokens, 0);
    assert_eq!(decoder.backend().encodes, 1);
    assert_eq!(decoder.backend().decodes, 1);

    // Replacing terms invalidates cached text while reusing cached encoder features on final decode.
    decoder.replace_terms(vec!["fail".to_owned()]);
    let retried = decoder.decode(&pcm, true)?;
    assert_eq!(retried.status, SegmentStatus::RetriedEmpty);
    assert_eq!(retried.text, format!("ok:{}:", pcm.len()));
    assert_eq!(decoder.backend().encodes, 1);
    assert_eq!(decoder.backend().decodes, 3);

    // Final decode cleared the cached segment, so the next segment encodes fresh.
    let fresh = decoder.decode(&pcm, false)?;
    assert_eq!(fresh.status, SegmentStatus::Unresolved);
    assert_eq!(decoder.backend().encodes, 2);
    Ok(())
}

#[test]
fn push_packet_aligned_and_split_packets_produce_identical_frames_and_events()
-> Result<(), StreamError> {
    let mut pcm = Vec::with_capacity(FRAME_BYTES * 25);
    for idx in 0..25 {
        pcm.extend_from_slice(&pcm_sample(300 + (idx as i16) * 10, FRAME));
    }
    let make_cfg = || -> Result<StreamConfig, StreamError> {
        let mut cfg = StreamConfig::new(segmenter(Policy::Pause)?);
        cfg.first_preview_ms = Some(240);
        cfg.preview_ms = 480;
        Ok(cfg)
    };

    // Aligned fast path: every packet is exactly FRAME_BYTES with empty pending buffer.
    let mut aligned_frames = Vec::new();
    let mut aligned_events = Vec::new();
    {
        let mut proc = StreamProcessor::new(
            make_cfg()?,
            FnRecognizer(|buf: &[u8], fin| {
                Ok(DecodedSegment::normal(format!("{fin}:{}", buf.len())))
            }),
        )?;
        let mut obs = |frame: &[u8], flush: bool| {
            aligned_frames.push((frame.to_vec(), flush));
        };
        for chunk in pcm.chunks(FRAME_BYTES) {
            proc.push_packet(chunk, true, Some(&mut obs), |u| aligned_events.push(u))?;
        }
        proc.finish(Some(&mut obs), |u| aligned_events.push(u))?;
    }

    // Split buffered path: irregular chunks crossing FRAME_BYTES boundaries.
    let mut split_frames = Vec::new();
    let mut split_events = Vec::new();
    {
        let mut proc = StreamProcessor::new(
            make_cfg()?,
            FnRecognizer(|buf: &[u8], fin| {
                Ok(DecodedSegment::normal(format!("{fin}:{}", buf.len())))
            }),
        )?;
        let mut obs = |frame: &[u8], flush: bool| {
            split_frames.push((frame.to_vec(), flush));
        };
        for item in chunk_irregular(&pcm, &[100, 540, 333, 77, 640]) {
            let (chunk, backlog_empty) = item?;
            proc.push_packet(&chunk, backlog_empty, Some(&mut obs), |u| {
                split_events.push(u)
            })?;
        }
        proc.finish(Some(&mut obs), |u| split_events.push(u))?;
    }

    assert_eq!(aligned_frames, split_frames);
    assert_eq!(aligned_events, split_events);
    Ok(())
}

#[test]
fn retry_decoder_reuses_prefix_buffer_and_preserves_cache_on_error() -> Result<(), StreamError> {
    struct ScriptedBackend {
        fail_on_len: Option<usize>,
        encodes: usize,
        drafts: Vec<Vec<u32>>,
    }

    impl RawBackend for ScriptedBackend {
        type Features = Vec<u8>;

        fn encode(&mut self, pcm: &[u8]) -> Result<Self::Features, StreamError> {
            self.encodes += 1;
            Ok(pcm.to_vec())
        }

        fn decode(
            &mut self,
            features: &Self::Features,
            _terms: &[String],
            draft: &[u32],
        ) -> Result<RawDecode, StreamError> {
            self.drafts.push(draft.to_vec());
            if self.fail_on_len == Some(features.len()) {
                return Err(StreamError::Decode("injected failure".to_owned()));
            }
            Ok(RawDecode {
                text: format!("len={}", features.len()),
                eos: true,
                tokens: vec![features.len() as u32, 3],
                verified: draft.len(),
            })
        }
    }

    let mut decoder = RetryDecoder::new(
        ScriptedBackend {
            fail_on_len: None,
            encodes: 0,
            drafts: Vec::new(),
        },
        vec!["Rust".to_owned()],
        true,
    );

    let pcm1 = pcm_sample(500, 16);
    let mut pcm2 = pcm1.clone();
    pcm2.extend_from_slice(&pcm_sample(600, 16));
    let mut pcm3 = pcm2.clone();
    pcm3.extend_from_slice(&pcm_sample(700, 16));

    let r1 = decoder.decode(&pcm1, false)?;
    assert_eq!(r1.text, "len=32");
    let r2 = decoder.decode(&pcm2, false)?;
    assert_eq!(r2.text, "len=64");
    assert_eq!(decoder.backend().drafts.last(), Some(&vec![32, 3]));

    // Inject failure on pcm3: cached pcm2 and its draft must remain intact.
    decoder.backend_mut().fail_on_len = Some(pcm3.len());
    assert!(matches!(
        decoder.decode(&pcm3, false),
        Err(StreamError::Decode(_))
    ));
    decoder.backend_mut().fail_on_len = None;

    // Identical pcm2 hits the preserved cache without re-encoding.
    let encodes_before = decoder.backend().encodes;
    let hit = decoder.decode(&pcm2, false)?;
    assert_eq!(hit.text, "len=64");
    assert_eq!(hit.verified_tokens, 0);
    assert_eq!(decoder.backend().encodes, encodes_before);

    // Non-prefix replacement overwrites cached PCM cleanly and drops the stale draft.
    let other = pcm_sample(900, 8);
    let r_other = decoder.decode(&other, false)?;
    assert_eq!(r_other.text, "len=16");
    assert_eq!(decoder.backend().drafts.last(), Some(&vec![]));

    // Subsequent identical call hits the overwritten cache.
    let encodes_after = decoder.backend().encodes;
    let hit_other = decoder.decode(&other, false)?;
    assert_eq!(hit_other.text, "len=16");
    assert_eq!(decoder.backend().encodes, encodes_after);
    Ok(())
}

#[test]
fn invalid_preview_keeps_previous_draft_without_emitting_blank() -> Result<(), StreamError> {
    struct FlakyBackend {
        calls: usize,
        drafts: Vec<Vec<u32>>,
    }

    impl RawBackend for FlakyBackend {
        type Features = usize;

        fn encode(&mut self, pcm: &[u8]) -> Result<Self::Features, StreamError> {
            Ok(pcm.len())
        }

        fn decode(
            &mut self,
            _features: &Self::Features,
            _terms: &[String],
            draft: &[u32],
        ) -> Result<RawDecode, StreamError> {
            self.calls += 1;
            self.drafts.push(draft.to_vec());
            match self.calls {
                1 => Ok(RawDecode {
                    text: "first draft".to_owned(),
                    eos: true,
                    tokens: vec![1, 2, 3],
                    verified: 0,
                }),
                2 => Ok(RawDecode {
                    text: "bad\u{fffd}".to_owned(),
                    eos: false,
                    tokens: vec![4],
                    verified: 0,
                }),
                _ => Ok(RawDecode {
                    text: "recovered draft".to_owned(),
                    eos: true,
                    tokens: vec![5, 3],
                    verified: 0,
                }),
            }
        }
    }

    let mut cfg = StreamConfig::new(segmenter(Policy::Pause)?);
    cfg.first_preview_ms = Some(20);
    cfg.preview_ms = 20;
    let decoder = RetryDecoder::new(
        FlakyBackend {
            calls: 0,
            drafts: Vec::new(),
        },
        vec!["Rust".to_owned()],
        true,
    );
    let mut processor = StreamProcessor::new(cfg, decoder)?;
    let frame = pcm_sample(800, FRAME);
    let mut previews = Vec::new();
    for _ in 0..3 {
        processor.push_packet(&frame, true, None, |u| {
            if u.kind == UpdateKind::Preview {
                previews.push(u.text);
            }
        })?;
    }
    assert_eq!(previews, vec!["first draft", "recovered draft"]);
    assert_eq!(
        processor.recognizer().backend().drafts,
        vec![vec![], vec![1, 2, 3], vec![]]
    );
    Ok(())
}
