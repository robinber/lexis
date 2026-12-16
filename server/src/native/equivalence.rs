//! Compare complete wire events with recorded reference sessions, including previews.

#[path = "../../tests/support/reference.rs"]
mod reference;

use super::{Open, event_json};
use crate::{
    diagnostics::Tracer,
    progressive::{
        CorrectionContext, CorrectionStatus, DictationSession, ProofreadBackend, ProofreadError,
        SystemClock,
    },
    prompts::WritingProfile,
    streaming::{DecodedSegment, SegmentRecognizer, SegmentStatus, Segmenter, StreamError},
};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::Arc};

struct Decoder {
    label: String,
    review: bool,
}

impl SegmentRecognizer for Decoder {
    fn decode(&mut self, pcm: &[u8], final_decode: bool) -> Result<DecodedSegment, StreamError> {
        if final_decode && self.review {
            return Ok(DecodedSegment {
                text: String::new(),
                valid: false,
                status: SegmentStatus::Unresolved,
                verified_tokens: 0,
            });
        }
        Ok(DecodedSegment::normal(format!(
            "{} {} {}",
            self.label,
            pcm.len(),
            u8::from(final_decode)
        )))
    }
}

struct Echo;

impl ProofreadBackend for Echo {
    fn apply(
        &self,
        raw: &str,
        _: &[String],
        profile: WritingProfile,
        _: &CorrectionContext<'_>,
    ) -> Result<(String, CorrectionStatus), ProofreadError> {
        // The Rust correction window also validates successful backends.
        let edit = if profile == WritingProfile::Terminal {
            format!("{raw} 9")
        } else {
            raw.to_uppercase()
        };
        Ok((edit, CorrectionStatus::Ok))
    }
}

#[test]
fn differential_full_sessions_include_previews_checked_commits_and_review() -> Result<()> {
    let mut cases = Vec::new();
    let mut actual = Vec::new();
    let profiles = BTreeMap::from([(WritingProfile::Codex, vec!["B".to_owned()])]);
    for (profile, mode, correction, ready, review, cancel, empty) in [
        ("codex", "clean", false, true, false, false, false),
        ("codex", "clean", true, true, false, false, false),
        ("terminal", "clean", true, true, false, false, false),
        ("codex", "verbatim", true, true, false, false, false),
        ("codex", "clean", true, false, false, false, false),
        ("codex", "clean", true, true, true, false, false),
        ("codex", "clean", true, true, false, true, false),
        ("codex", "clean", false, true, false, false, true),
    ] {
        let request = json!({"op":"open","id":"same","dictionary":["A"],"profile":profile,"mode":mode,"correction":correction});
        let open = Open::parse(&request.to_string()).map_err(anyhow::Error::msg)?;
        // Match the validated request recorded by the reference bridge.
        let groups: &[usize] = if empty { &[] } else { &[3840, 7680] };
        cases.push(json!({"request":open,"profiles":profiles,"groups":groups,
            "ready":ready,"review":review,"cancel":cancel}));
        let mut events = Vec::new();
        let mut emit = |event| events.push(event_json(event));
        let mut session = DictationSession::open(
            open.into_config(),
            &profiles,
            |mode, profile, terms| {
                Ok(Decoder {
                    label: format!("{} {profile} {}", mode.as_str(), terms.join(",")),
                    review,
                })
            },
            Some(Arc::new(Echo)),
            Some(&mut || ready),
            None::<fn(u32) -> Result<Segmenter, StreamError>>,
            Arc::new(SystemClock::new()),
            Arc::new(Tracer::disabled()),
            &mut emit,
        )?;
        for &samples in groups {
            session.push_audio_chunk(&vec![1; samples * 2], true, None, &mut emit)?;
        }
        if cancel {
            session.cancel(&mut emit)?;
        } else {
            session.finish(None, &mut emit)?;
        }
        assert_eq!(
            events.iter().filter(|e| e["kind"] == "preview").count(),
            groups.len()
        );
        actual.push(events);
    }
    let mut expected: Vec<Vec<Value>> = reference::load(
        include_str!("../../tests/fixtures/reference/sessions.json"),
        &cases,
    )?;
    // Time varies by host. Check the field and compare every other key and value.
    for event in actual.iter_mut().chain(&mut expected).flatten() {
        if event["kind"] == "final" {
            ensure!(event["correction_ms"].as_f64().is_some_and(|t| t >= 0.0));
            event["correction_ms"] = 0.into();
        }
    }
    assert_eq!(actual, expected);
    Ok(())
}
