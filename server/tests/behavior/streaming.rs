//! Segmentation boundaries, quiet tails, retries and preview cadence.

use anyhow::Result;
use serde_json::{Value, json};

use lexis_server::streaming::{
    BoundaryReason, DecodedSegment, FRAME, FRAME_BYTES, Policy, RATE, RawBackend, RawDecode,
    RetryDecoder, SegmentStatus, Segmenter, StreamConfig, StreamError, StreamProcessor, UpdateKind,
    stream_packets,
};

use crate::{
    golden,
    support::{FnRecognizer, chunk_pcm, pause_segmenter, pcm_samples},
};

#[test]
fn segmentation_and_streaming() -> Result<()> {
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

    let mut results = Vec::new();
    for sc in &scenarios {
        let seg = Segmenter::new(sc.policy, 3700, 9000, sc.quiet_ms, 115.0)?;
        let mut cfg = StreamConfig::new(seg);
        cfg.first_preview_ms = None;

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

        // The observer receives every byte once and one final flush.
        assert_eq!(
            observed_frames.last(),
            Some(&(0, true)),
            "scenario {}",
            sc.name
        );
        let total_observed: usize = observed_frames.iter().map(|&(n, _)| n).sum();
        assert_eq!(total_observed, sc.pcm.len(), "scenario {}", sc.name);

        if matches!(
            sc.name,
            "quiet_tail_1601_negative" | "limit_then_quiet_negative"
        ) {
            assert!(
                updates.iter().all(|u| u.status != SegmentStatus::QuietTail),
                "scenario {} unexpectedly emitted quiet_tail",
                sc.name
            );
        }

        let commits: Vec<Value> = updates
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
        results.push(json!({"name": sc.name, "updates": commits}));
    }
    golden::check("streaming", &results)?;

    // Verify error handling: oversized packet, odd trailing byte, and capture error discard.
    let err_large = stream_packets(
        [Ok((vec![0u8; FRAME_BYTES + 1], true))],
        StreamConfig::new(pause_segmenter()?),
        FnRecognizer(|_: &[u8], _| Ok(DecodedSegment::normal("x"))),
        None,
    );
    assert!(matches!(err_large, Err(StreamError::PacketTooLarge { .. })));

    let err_odd = stream_packets(
        [Ok((vec![b'z'], true))],
        StreamConfig::new(pause_segmenter()?),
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
        StreamConfig::new(pause_segmenter()?),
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
            fn encode(&mut self, _pcm: &[u8]) -> Result<(), StreamError> {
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
            vec!["Tokio".to_owned()],
            true,
        );
        let updates = stream_packets(
            [Ok((pcm_samples(1300, FRAME), true))],
            StreamConfig::new(pause_segmenter()?),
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
    let mut cfg = StreamConfig::new(pause_segmenter()?);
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
