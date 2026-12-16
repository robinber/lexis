//! Native dictation uses one synchronous model owner outside the HTTP runtime.

#[cfg(test)]
mod equivalence;
mod resident;
#[cfg(test)]
mod tests;
mod transport;

use std::{
    future::IntoFuture as _,
    io,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant as StdInstant},
};

use anyhow::{Context, Result, ensure};
use axum::body::Bytes;
use serde_json::{Value, json};
use tokio::{
    net::TcpListener,
    sync::{mpsc, watch},
};

use crate::{
    progressive::{CancelGate, SessionEvent},
    protocol::{Open, log_stderr, wait_shutdown},
};

const INPUT_CAPACITY: usize = 64;
const EVENT_CAPACITY: usize = 32;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(600);
const STARTUP_ABORT_GRACE: Duration = Duration::from_secs(5);
const HTTP_SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

#[cfg(feature = "native-gpu")]
use std::path::PathBuf;

/// Paths and language for a single resident native worker.
#[cfg(feature = "native-gpu")]
pub struct NativeConfig {
    /// Cohere decoder GGUF.
    pub model: PathBuf,
    /// Matching audio encoder GGUF.
    pub mmproj: PathBuf,
    /// Optional LoRA GGUF applied to the decoder.
    pub adapter: Option<PathBuf>,
    /// Optional Qwen GGUF for correction.
    pub qwen: Option<PathBuf>,
    /// Optional shared writing profile JSON.
    pub profiles: Option<PathBuf>,
    /// Language token identifier accepted by the speech model.
    pub language: String,
}

struct Job {
    open: Open,
    input: mpsc::Receiver<Command>,
    events: mpsc::Sender<Value>,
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

fn event_json(event: SessionEvent) -> Value {
    match event {
        SessionEvent::Opened {
            id,
            dictionary_size,
            profile_terms_added,
            mode,
            correction,
            correction_ready,
        } => json!({"kind":"opened","id":id,"dictionary_size":dictionary_size,
                "profile_terms_added":profile_terms_added,"mode":mode,
                "correction":correction,"correction_ready":correction_ready}),
        SessionEvent::Update { id, update } => {
            json!({"kind":update.kind,"id":id,"start":update.start,"end":update.end,
                   "text":update.text,"reason":update.reason.map_or("", |r| r.as_str()),
                   "status":update.status.as_str()})
        }
        SessionEvent::Raw {
            id,
            text,
            needs_review,
        } => json!({"kind":"raw","id":id,"text":text,"needs_review":needs_review}),
        SessionEvent::Final {
            id,
            text,
            status,
            correction_ms,
            early_jobs,
            progressive,
        } => {
            let mut value = json!({"kind":"final","id":id,"text":text,
                       "status":status.as_str(),"correction_ms":correction_ms,"early_jobs":early_jobs});
            if let Some(counters) = progressive {
                value["prefix_attempts"] = counters.prefix_attempts.into();
                value["prefix_reused"] = counters.prefix_reused.into();
                value["prefix_rejected"] = counters.prefix_rejected.into();
                value["protected_fallback_blocks"] = counters.protected_fallback_blocks.into();
            }
            value
        }
        SessionEvent::End { id, start, end } => {
            json!({"kind":"end","id":id,"start":start,"end":end,"text":"","reason":"","status":"normal"})
        }
        SessionEvent::EndCancelled { id } => json!({"kind":"end","id":id,"status":"cancelled"}),
    }
}

/// Serve the same WebSocket protocol with a dedicated native inference owner.
/// The listener must only be accessible to trusted clients.
///
/// # Errors
///
/// Returns a load, network, shutdown or unrecoverable model owner error.
/// Shutdown cancels active work and waits for model destruction.
#[cfg(feature = "native-gpu")]
pub async fn serve_native(
    listener: TcpListener,
    config: NativeConfig,
    shutdown: impl Future<Output = io::Result<()>>,
) -> Result<()> {
    serve_native_with_pack(listener, config, None, shutdown).await
}

/// Serve dictation using an optional external writing pack. The inference
/// owner reads the file once at startup and retains the validated resources.
///
/// # Errors
///
/// Returns a configuration error for an invalid or mismatched pack, or any
/// load, network, shutdown or worker error documented by [`serve_native`].
#[cfg(feature = "native-gpu")]
pub async fn serve_native_with_pack(
    listener: TcpListener,
    config: NativeConfig,
    language_pack: Option<PathBuf>,
    shutdown: impl Future<Output = io::Result<()>>,
) -> Result<()> {
    serve_with(
        listener,
        move |cancelled, deadline| {
            let mut engine =
                resident::Resident::load(config, language_pack.as_deref(), &cancelled, deadline)?;
            Ok((engine.status(), move |job| engine.handle(job)))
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
    load: F,
    shutdown: impl Future<Output = io::Result<()>>,
) -> Result<()>
where
    F: FnOnce(Arc<AtomicBool>, StdInstant) -> Result<(Value, H)> + Send + 'static,
    H: FnMut(Job) -> Result<()> + 'static,
{
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let ready = Arc::new(OnceLock::new());
    let (app, incoming) = crate::router(ready.clone(), shutdown_rx.clone());
    let listener = crate::configure(listener)?;
    let (jobs, mut pending) = mpsc::channel(1);
    let (started, startup) = tokio::sync::oneshot::channel();
    let cancelled = Arc::new(AtomicBool::new(false));
    let owner_cancelled = Arc::clone(&cancelled);
    let startup_deadline = StdInstant::now() + STARTUP_TIMEOUT;
    // The handler can own non-Send handles. Construct, use and drop them
    // inside one blocking operation, including all synchronous worker joins.
    let mut owner = tokio::task::spawn_blocking(move || -> Result<()> {
        let (status, mut handle) = match load(Arc::clone(&owner_cancelled), startup_deadline) {
            Ok(loaded) => loaded,
            Err(_) if owner_cancelled.load(Ordering::Acquire) => return Ok(()),
            Err(error) => return Err(error).context("loading native models"),
        };
        ensure!(
            status["kind"] == "ready" && status["protocol"] == 1,
            "invalid engine status"
        );
        if started.send(status).is_err() {
            return Ok(());
        }
        while let Some(job) = pending.blocking_recv() {
            handle(job)?;
        }
        Ok(())
    });
    let service = async move {
        let status = match tokio::time::timeout(STARTUP_TIMEOUT, startup).await {
            Ok(Ok(status)) => status,
            Ok(Err(_)) => return Exit::OwnerStopped("model owner stopped during startup"),
            Err(_) => return Exit::StartupTimeout,
        };
        if ready.set(status).is_err() {
            return Exit::Primary(
                Err(anyhow::anyhow!("duplicate startup")).context("native WebSocket transport"),
            );
        }
        log_stderr(format_args!("Lexis native engine ready"));
        match transport::run(incoming, jobs).await {
            transport::TransportExit::HttpStopped => Exit::HttpStopped,
            transport::TransportExit::WorkerStopped => Exit::OwnerStopped("native worker stopped"),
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
                    Err(join_err) => Err(join_err).context("native model owner panicked"),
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
    // so a wedged native load cannot defeat STARTUP_TIMEOUT.
    let owner_result = if owner_done {
        Ok(())
    } else if matches!(exit, Exit::StartupTimeout) {
        match tokio::time::timeout(STARTUP_ABORT_GRACE, &mut owner).await {
            Ok(Ok(res)) => res,
            Ok(Err(join_err)) => Err(join_err).context("native model owner panicked"),
            Err(_) => Ok(()),
        }
    } else {
        match owner.await {
            Ok(res) => res,
            Err(join_err) => Err(join_err).context("native model owner panicked"),
        }
    };

    // Preserve the first meaningful failure while surfacing owner/HTTP root
    // causes behind secondary channel-close symptoms.
    match exit {
        Exit::Primary(Err(primary)) => Err(primary),
        Exit::StartupTimeout => Err(anyhow::anyhow!("startup timed out")),
        Exit::OwnerStopped(msg) => owner_result
            .and_then(|()| Err(anyhow::anyhow!(msg)).context("native WebSocket transport")),
        Exit::HttpStopped => http_result.and(owner_result).and_then(|()| {
            Err(anyhow::anyhow!("HTTP server stopped")).context("native WebSocket transport")
        }),
        Exit::Primary(Ok(())) => http_result.and(owner_result),
    }
}
