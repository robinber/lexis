//! One synchronous model owner serves dictation outside the HTTP runtime.

mod resident;
#[cfg(test)]
mod tests;
mod transport;
#[cfg(test)]
mod wire;

use std::{
    future::IntoFuture as _,
    io,
    path::PathBuf,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant as StdInstant},
};

use anyhow::{Context, Result};
use axum::body::Bytes;
use lexis_protocol::{FRAME_BYTES, MAX_AUDIO_SAMPLES, ServerEvent};
use serde_json::Value;
use tokio::{
    net::TcpListener,
    sync::{mpsc, watch},
};

use crate::{
    config::{Config, Timeouts},
    progressive::{CancelGate, PreparedSession, SessionEvent},
    protocol::{configure, log_stderr, router, wait_shutdown},
    streaming::UpdateKind,
};

/// Audio packets a session can queue ahead of recognition: the longest
/// dictation in 20 ms frames, so a client can send a recording at once.
const INPUT_CAPACITY: usize = MAX_AUDIO_SAMPLES * size_of::<i16>() / FRAME_BYTES;
/// Events a session can queue ahead of the client.
const EVENT_CAPACITY: usize = 32;
/// Wait for a model owner that ignored its startup deadline.
const STARTUP_ABORT_GRACE: Duration = Duration::from_secs(5);
/// Wait for a model owner that ignored cancellation during shutdown.
const SHUTDOWN_ABORT_GRACE: Duration = Duration::from_secs(5);
/// Wait for open connections to close on shutdown.
const HTTP_SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

/// Files, language and tuning of one resident server.
pub struct ServerConfig {
    /// Speech decoder GGUF.
    pub model: PathBuf,
    /// Matching audio encoder GGUF.
    pub mmproj: PathBuf,
    /// Optional chat GGUF for sessions requesting correction.
    pub proofreader: Option<PathBuf>,
    /// Optional shared writing profile JSON.
    pub profiles: Option<PathBuf>,
    /// Language identifier accepted by the speech model.
    pub language: String,
    /// Optional writing pack replacing the built-in one for `language`.
    pub language_pack: Option<PathBuf>,
    /// Tunable behaviour.
    pub config: Config,
}

struct Job {
    open: PreparedSession,
    input: mpsc::Receiver<Command>,
    events: mpsc::Sender<ServerEvent>,
    stop: Arc<StopSignal>,
}

enum Command {
    Audio(Bytes),
    Finish,
}

// Single-use latch. Cancellation may race model setup, before the session
// has a correction window. Only a weak reference to the lightweight cancel
// gate crosses the thread boundary so no completed session keeps its model or
// vocabulary alive and async cancellation can never drop the backend.
#[derive(Default)]
struct StopSignal {
    cancelled: AtomicBool,
    gate: OnceLock<Option<std::sync::Weak<CancelGate>>>,
}

impl StopSignal {
    fn attach(&self, gate: Option<Arc<CancelGate>>) {
        if let Some(gate) = gate {
            // Cancellation installs None if it wins the race with registration.
            if self.gate.set(Some(Arc::downgrade(&gate))).is_err() {
                gate.cancel();
            }
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
        if let Some(gate) = self
            .gate
            .get_or_init(|| None)
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
        {
            gate.cancel();
        }
    }
}

/// The typed wire form of a session event. The transport itself reports a
/// cancelled end, once the session has released its model.
fn event_wire(event: SessionEvent) -> Option<ServerEvent> {
    Some(match event {
        SessionEvent::Opened {
            id,
            dictionary_size,
            profile_terms_added,
            replacement_count,
            mode,
            correction,
            correction_ready,
        } => ServerEvent::Opened {
            id,
            dictionary_size,
            profile_terms_added,
            // The count answers a request that carried pairs.
            replacement_count: (replacement_count > 0).then_some(replacement_count),
            mode,
            correction,
            correction_ready,
        },
        SessionEvent::Update { id, update } => {
            let reason = update.reason.map_or("", |r| r.as_str()).to_owned();
            let status = update.status.as_str().to_owned();
            match update.kind {
                UpdateKind::Preview => ServerEvent::Preview {
                    id,
                    start: update.start,
                    end: update.end,
                    text: update.text,
                    reason,
                    status,
                },
                UpdateKind::Commit => ServerEvent::Commit {
                    id,
                    start: update.start,
                    end: update.end,
                    text: update.text,
                    reason,
                    status,
                },
                UpdateKind::Review => ServerEvent::Review {
                    id,
                    start: update.start,
                    end: update.end,
                    text: update.text,
                    reason,
                    status,
                },
                UpdateKind::End => ServerEvent::End {
                    id,
                    start: Some(update.start),
                    end: Some(update.end),
                    text: Some(update.text),
                    reason: Some(reason),
                    status,
                },
            }
        }
        SessionEvent::Raw {
            id,
            text,
            needs_review,
        } => ServerEvent::Raw {
            id,
            text,
            needs_review,
        },
        SessionEvent::Final {
            id,
            text,
            status,
            correction_ms,
            early_jobs,
            progressive,
        } => ServerEvent::Final {
            id,
            text,
            status,
            correction_ms,
            early_jobs,
            prefix_attempts: progressive.map(|c| c.prefix_attempts),
            prefix_reused: progressive.map(|c| c.prefix_reused),
            prefix_rejected: progressive.map(|c| c.prefix_rejected),
            protected_fallback_blocks: progressive.map(|c| c.protected_fallback_blocks),
        },
        SessionEvent::End { id, start, end } => ServerEvent::End {
            id,
            start: Some(start),
            end: Some(end),
            text: Some(String::new()),
            reason: Some(String::new()),
            status: "normal".to_owned(),
        },
        SessionEvent::EndCancelled { .. } => return None,
    })
}

/// Load the models, then serve one dictation session at a time on `listener`.
/// The listener must only be accessible to trusted clients.
///
/// # Errors
///
/// Returns a configuration, load, network, shutdown or unrecoverable model
/// owner error. Shutdown cancels active work and waits for model destruction.
pub async fn serve(
    listener: TcpListener,
    config: ServerConfig,
    shutdown: impl Future<Output = io::Result<()>>,
) -> Result<()> {
    let timeouts = config.config.timeouts;
    serve_with(
        listener,
        timeouts,
        move |cancelled, deadline| {
            let mut engine = resident::Resident::load(config, &cancelled, deadline)?;
            Ok((engine.status()?, move |job| engine.handle(job)))
        },
        shutdown,
    )
    .await
}

enum Exit {
    Primary(Result<()>),
    StartupTimeout,
    OwnerStopped(&'static str),
    HttpStopped,
}

async fn serve_with<F, H>(
    listener: TcpListener,
    timeouts: Timeouts,
    load: F,
    shutdown: impl Future<Output = io::Result<()>>,
) -> Result<()>
where
    F: FnOnce(Arc<AtomicBool>, StdInstant) -> Result<(Value, H)> + Send + 'static,
    H: FnMut(Job) -> Result<()> + 'static,
{
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let ready = Arc::new(OnceLock::new());
    let (app, incoming) = router(ready.clone(), shutdown_rx.clone(), timeouts.write());
    let listener = configure(listener)?;
    let (jobs, mut pending) = mpsc::channel(1);
    let (started, startup) = tokio::sync::oneshot::channel();
    let cancelled = Arc::new(AtomicBool::new(false));
    let owner_cancelled = Arc::clone(&cancelled);
    let startup_deadline = StdInstant::now() + timeouts.startup();
    // The handler can own non-Send handles. Construct, use and drop them
    // inside one blocking operation, including all synchronous worker joins.
    let mut owner = tokio::task::spawn_blocking(move || -> Result<()> {
        let (status, mut handle) = match load(Arc::clone(&owner_cancelled), startup_deadline) {
            Ok(loaded) => loaded,
            Err(_) if owner_cancelled.load(Ordering::Acquire) => return Ok(()),
            Err(error) => return Err(error).context("loading models"),
        };
        if started.send(status).is_err() {
            return Ok(());
        }
        while let Some(job) = pending.blocking_recv() {
            handle(job)?;
        }
        Ok(())
    });
    let service = async move {
        let status = match tokio::time::timeout(timeouts.startup(), startup).await {
            Ok(Ok(status)) => status,
            Ok(Err(_)) => return Exit::OwnerStopped("model owner stopped during startup"),
            Err(_) => return Exit::StartupTimeout,
        };
        if ready.set(status).is_err() {
            return Exit::Primary(
                Err(anyhow::anyhow!("duplicate startup")).context("WebSocket transport"),
            );
        }
        log_stderr(format_args!("Lexis engine ready"));
        match transport::run(incoming, jobs, timeouts).await {
            transport::TransportExit::HttpStopped => Exit::HttpStopped,
            transport::TransportExit::WorkerStopped => Exit::OwnerStopped("model owner stopped"),
        }
    };
    let mut http_shutdown = shutdown_rx;
    let mut http = axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            wait_shutdown(&mut http_shutdown).await;
        })
        .into_future();
    let mut http_done = false;
    let mut owner_done = false;
    // Dropping `service` at the end of this scope stops intake, signals any
    // active dictation session via Capture::drop, and closes `jobs` before
    // draining HTTP and joining the model owner.
    let exit = {
        let mut service = std::pin::pin!(service);
        tokio::select! {
            result = shutdown => Exit::Primary(result.context("shutdown signal")),
            result = &mut http => {
                http_done = true;
                Exit::Primary(result.context("HTTP server"))
            }
            outcome = &mut service => outcome,
            result = &mut owner => {
                owner_done = true;
                Exit::Primary(match result {
                    Ok(res) => res,
                    Err(join_err) => Err(join_err).context("model owner panicked"),
                })
            }
        }
    };

    // Signal cancellation to HTTP listener, in-flight on_upgrade tasks, and startup load.
    let _ = shutdown_tx.send(true);
    cancelled.store(true, Ordering::Release);

    let http_result = if http_done {
        Ok(())
    } else {
        match tokio::time::timeout(HTTP_SHUTDOWN_GRACE, &mut http).await {
            Ok(result) => result.context("HTTP server"),
            Err(_) => Ok(()),
        }
    };
    drop(http);

    // Join the synchronous model owner. Bound the wait after a startup timeout
    // or shutdown so a wedged blocking task cannot hang indefinitely.
    let owner_result = if owner_done {
        Ok(())
    } else {
        let grace = if matches!(exit, Exit::StartupTimeout) {
            STARTUP_ABORT_GRACE
        } else {
            SHUTDOWN_ABORT_GRACE
        };
        match tokio::time::timeout(grace, &mut owner).await {
            Ok(Ok(res)) => res,
            Ok(Err(join_err)) => Err(join_err).context("model owner panicked"),
            Err(_) if matches!(exit, Exit::StartupTimeout) => Ok(()),
            Err(_) => Err(anyhow::anyhow!(
                "model owner did not stop within shutdown grace"
            )),
        }
    };

    // Preserve the first meaningful failure while surfacing owner/HTTP root
    // causes behind secondary channel-close symptoms.
    match exit {
        Exit::Primary(Err(primary)) => Err(primary),
        Exit::StartupTimeout => Err(anyhow::anyhow!("startup timed out")),
        Exit::OwnerStopped(msg) => {
            owner_result.and_then(|()| Err(anyhow::anyhow!(msg)).context("WebSocket transport"))
        }
        Exit::HttpStopped => http_result.and(owner_result).and_then(|()| {
            Err(anyhow::anyhow!("HTTP server stopped")).context("WebSocket transport")
        }),
        Exit::Primary(Ok(())) => http_result.and(owner_result),
    }
}
