//! Paired Cohere measurements. Time only the public synchronous decode call.

use super::{Clip, Measurement};
use anyhow::{Result, ensure};
use lexis_engine::{AsrEngine, AsrOutput, AsrRequest, AsrSession, Cohere, Control};
use std::time::{Duration, Instant};

fn timed_decode(
    session: &mut AsrSession<'_>,
    request: AsrRequest<'_>,
    expected_hit: bool,
) -> Result<(Duration, AsrOutput)> {
    let control = Control::default();
    let start = Instant::now();
    let out = session.transcribe(request, control)?;
    let elapsed = start.elapsed();
    ensure!(
        out.cache_hit == expected_hit,
        "unexpected encoder cache state"
    );
    ensure!(
        out.verified <= request.draft.len() && out.cropped <= request.draft.len() - out.verified,
        "inconsistent draft counters"
    );
    Ok((elapsed, out))
}

pub(super) fn drafts(
    engine: &mut Cohere,
    clips: &[Clip],
    enabled: bool,
) -> Result<Vec<Measurement>> {
    let mut measurements = Vec::new();
    for clip in clips {
        let mut session = engine.session()?;
        let whole = clip.request();
        let mut draft = Vec::new();
        let mut previous = 0;
        for target in &clip.steps {
            ensure!(
                previous < target.samples && target.samples <= whole.pcm.len(),
                "invalid streaming prefix"
            );
            let request = AsrRequest {
                pcm: &whole.pcm[..target.samples],
                draft: &draft,
                ..whole
            };
            let (elapsed, out) = timed_decode(&mut session, request, false)?;
            measurements.push(Measurement::asr(elapsed, &out, target.matches(&out)));
            // Match RetryDecoder: only a complete, well-formed preview from
            // this growing prefix can supply the next step's draft.
            draft = if enabled && out.eos && !out.text.contains(char::REPLACEMENT_CHARACTER) {
                out.tokens
            } else {
                Vec::new()
            };
            previous = target.samples;
        }
        session.close()?;
        ensure!(previous == whole.pcm.len(), "missing final streaming step");
    }
    Ok(measurements)
}

pub(super) fn cache(
    engine: &mut Cohere,
    clips: &[Clip],
    enabled: bool,
) -> Result<Vec<Measurement>> {
    let mut measurements = Vec::with_capacity(clips.len());
    for clip in clips {
        let request = clip.request();
        let mut session = engine.session()?;
        // Change the prompt so the timed request needs fresh decoder work.
        // The PCM is identical. Only the encoder cache scope differs by arm.
        let first = session.transcribe(
            AsrRequest {
                context: "",
                ..request
            },
            Control::default(),
        )?;
        ensure!(
            !first.cache_hit,
            "unexpected encoder cache hit during priming"
        );
        if !enabled {
            session.close()?;
            session = engine.session()?;
        }
        let (elapsed, out) = timed_decode(&mut session, request, enabled)?;
        ensure!(first.prefix != out.prefix, "unchanged dictionary");
        measurements.push(Measurement::asr(elapsed, &out, clip.whole.matches(&out)));
        session.close()?;
    }
    Ok(measurements)
}
