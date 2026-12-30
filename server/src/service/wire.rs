//! Complete wire events of whole sessions, including previews.

#[path = "../../tests/support/golden.rs"]
mod golden;

use super::event_wire;
use crate::{
    config::Config,
    diagnostics::Tracer,
    progressive::{
        CorrectionContext, CorrectionStatus, DictationSession, ProofreadBackend, ProofreadError,
        SessionEvent, SessionResources, SystemClock,
    },
    prompts::WritingProfile,
    protocol::Open,
    streaming::{DecodedSegment, SegmentRecognizer, SegmentStatus, StreamError},
};
use anyhow::{Result, ensure};
use lexis_protocol::ServerEvent;
use serde_json::json;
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

struct Echo {
    ready: bool,
}

impl ProofreadBackend for Echo {
    fn prepare_session(&self) -> bool {
        self.ready
    }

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
fn admitted_replacements_are_shared_by_the_session_and_proofreader() -> Result<()> {
    let request = json!({
        "op":"open", "id":"a", "mode":"verbatim", "correction":true,
        "replacements":[{"heard":"zorka", "written":"Zorca"}]
    });
    let open = Open::parse(&request.to_string()).map_err(anyhow::Error::msg)?;
    let rules = Arc::downgrade(&open.replacements);
    let mut events = Vec::new();
    let mut emit = |event| events.extend(event_wire(event));
    let mut session = DictationSession::open_prepared(
        open,
        SessionResources {
            pack: None,
            profiles: &BTreeMap::new(),
            corrector: Some(Arc::new(Echo { ready: true })),
            clock: Arc::new(SystemClock::new()),
            tracer: Arc::new(Tracer::disabled()),
            config: &Config::default(),
        },
        |_, _, _| {
            Ok(Decoder {
                label: "Zorka".into(),
                review: false,
            })
        },
        &mut emit,
    )?;
    // Both owners hold the same rules compiled during admission.
    assert_eq!(rules.strong_count(), 2);
    session.push_packet(&[1, 0], true, None, &mut emit)?;
    session.finish(None, &mut emit)?;
    drop(session);
    assert!(rules.upgrade().is_none());
    assert!(matches!(
        events.as_slice(),
        [
            ServerEvent::Opened { replacement_count: Some(1), .. },
            ServerEvent::Commit { text: committed, .. },
            ServerEvent::Raw { text: raw, .. },
            ServerEvent::Final { text, status: CorrectionStatus::ProtectedValue, .. },
            ServerEvent::End { .. }
        ] if committed == "Zorca 2 1" && raw == committed && text == committed
    ));
    Ok(())
}

#[test]
fn full_sessions_include_previews_checked_commits_and_review() -> Result<()> {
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
        let groups: &[usize] = if empty { &[] } else { &[3840, 7680] };
        let config = Config::default();
        let mut wire_events = Vec::new();
        let mut ended_cancelled = false;
        let mut emit = |event| {
            // The transport reports a cancelled end itself, so it has no wire form here.
            ended_cancelled |= matches!(event, SessionEvent::EndCancelled { .. });
            wire_events.extend(event_wire(event));
        };
        let mut session = DictationSession::open_prepared(
            open,
            SessionResources {
                pack: Some(crate::language::french()),
                profiles: &profiles,
                corrector: Some(Arc::new(Echo { ready })),
                clock: Arc::new(SystemClock::new()),
                tracer: Arc::new(Tracer::disabled()),
                config: &config,
            },
            |mode, profile, terms| {
                Ok(Decoder {
                    label: format!("{} {profile} {}", mode.as_str(), terms.join(",")),
                    review,
                })
            },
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
        drop(session);
        let events = wire_events
            .into_iter()
            .map(serde_json::to_value)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(ended_cancelled, cancel);
        assert_eq!(events.iter().any(|event| event["kind"] == "end"), !cancel);
        assert_eq!(
            events.iter().filter(|e| e["kind"] == "preview").count(),
            groups.len()
        );
        actual.push(events);
    }
    // Time varies by host. Check the field and compare every other key and value.
    for event in actual.iter_mut().flatten() {
        if event["kind"] == "final" {
            ensure!(event["correction_ms"].as_f64().is_some_and(|t| t >= 0.0));
            event["correction_ms"] = 0.into();
        }
    }
    golden::check("wire_sessions", &actual)
}
