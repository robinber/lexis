//! Correct the previous block and transcribe the next one on resident models.

use super::{Case, Clip, Measurement, open_qwen};
use anyhow::{Result, anyhow, ensure};
use lexis_engine::{
    AsrEngine, Cohere, Control, ProofreadEngine, ProofreadOutput, ProofreadRequest,
};
use std::{
    sync::mpsc::{Receiver, SyncSender, sync_channel},
    thread,
    time::{Duration, Instant},
};

struct Reply {
    output: ProofreadOutput,
    elapsed: Duration,
    finished: Instant,
}

pub(super) fn run(
    engine: &mut Cohere,
    clips: &[Clip],
    cases: &[Case],
    concurrent: bool,
) -> Result<Vec<Measurement>> {
    ensure!(clips.len() == 10 && cases.len() == 10, "expected ten pairs");
    thread::scope(|scope| {
        let (jobs, requests) = sync_channel(1);
        let (report, replies) = sync_channel(1);
        let worker = scope.spawn(move || -> Result<()> {
            let mut model = open_qwen(true)?;
            let control = Control::default();
            for request in requests {
                let start = Instant::now();
                let output = model.proofread(request, control)?;
                let finished = Instant::now();
                let reply = Reply {
                    output,
                    elapsed: finished - start,
                    finished,
                };
                if report.send(reply).is_err() {
                    break; // The ASR owner already ended the pass.
                }
            }
            Ok(())
        });
        // Both endpoints drop on every exit from measure, including ASR errors.
        // Join before propagating a channel error so model failures stay visible.
        let rows = measure(engine, clips, cases, concurrent, jobs, replies);
        worker
            .join()
            .map_err(|_| anyhow!("Qwen worker panicked"))??;
        rows
    })
}

fn measure<'a>(
    engine: &mut Cohere,
    clips: &[Clip],
    cases: &'a [Case],
    concurrent: bool,
    jobs: SyncSender<ProofreadRequest<'a>>,
    replies: Receiver<Reply>,
) -> Result<Vec<Measurement>> {
    let submit = |request| {
        jobs.send(request)
            .map_err(|_| anyhow!("Qwen worker closed"))
    };
    // Cohere is already warm. Wait for Qwen loading and its first complete call.
    submit(cases[0].request())?;
    replies.recv()?;

    let control = Control::default();
    let mut rows = Vec::with_capacity(clips.len());
    for (clip, case) in clips.iter().zip(cases) {
        let mut session = engine.session()?;
        let audio = clip.request();
        let prompt = case.request();
        let start = Instant::now();
        submit(prompt)?;
        let serial = if concurrent {
            None
        } else {
            Some(replies.recv()?)
        };
        let asr_started = Instant::now();
        let out = session.transcribe(audio, control)?;
        let asr_finished = Instant::now();
        let reply = match serial {
            Some(reply) => reply,
            None => replies.recv()?,
        };
        session.close()?;
        ensure!(!out.cache_hit, "unexpected encoder cache hit");
        // Timestamp both model returns on their owners, before validation or cleanup.
        rows.push(Measurement::pair(
            asr_finished.max(reply.finished) - start,
            asr_finished - start,
            asr_finished - asr_started,
            reply.elapsed,
            clip.whole.matches(&out) && case.matches(&reply.output),
        ));
    }
    Ok(rows)
}
