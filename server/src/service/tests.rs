//! Exercise the real HTTP and WebSocket paths with a synchronous CPU worker.

#[path = "../runtime.rs"]
mod runtime;

use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::sync_channel,
    },
    time::{Duration, Instant as StdInstant},
};

use anyhow::{Context, Result, bail, ensure};
use futures_util::{FutureExt, SinkExt, StreamExt};
use lexis_protocol::MAX_SERVER_EVENT_BYTES;
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::oneshot,
    time,
};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async,
    tungstenite::{Error, Message, client::IntoClientRequest},
};

use super::{INPUT_CAPACITY, Job, StopSignal, resident::run_session, serve_with};
use crate::{
    config::{Config, Timeouts},
    progressive::{
        CorrectionContext, CorrectionStatus, CorrectionWindow, ProofreadBackend, ProofreadError,
    },
    prompts::WritingProfile,
    streaming::{DecodedSegment, SegmentRecognizer, StreamError},
};

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;
const GUARD: Duration = Duration::from_secs(8);
const ID: &str = "shared";

fn ready() -> Value {
    json!({"proofreader": true})
}

async fn exercise<D, T>(
    extra_time: Duration,
    load: impl FnOnce() -> Result<(Value, D)> + Send + 'static,
    client: impl AsyncFnOnce(SocketAddr) -> Result<T>,
) -> Result<()>
where
    D: FnMut(Job) -> Result<()> + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (shutdown, signal) = oneshot::channel();
    let server = serve_with(listener, Timeouts::default(), move |_, _| load(), async {
        signal.await.map_err(std::io::Error::other)
    });
    let requests = async {
        let result = client(address).await;
        // A failed worker may already have stopped the server.
        let _ = shutdown.send(());
        result
    };
    // Retain any socket returned by the client until shutdown completes.
    let (served, requested) =
        time::timeout(GUARD + extra_time, async { tokio::join!(server, requests) }).await?;
    served?;
    requested?;
    Ok(())
}

async fn health(address: SocketAddr) -> Result<Value> {
    let mut stream = TcpStream::connect(address).await?;
    stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await?;
    let mut response = String::new();
    stream.read_to_string(&mut response).await?;
    let (headers, body) = response.split_once("\r\n\r\n").context("HTTP response")?;
    let status: Value = serde_json::from_str(body)?;
    if status["ready"] == true {
        ensure!(headers.starts_with("HTTP/1.1 200"));
        assert_eq!(status["proofreader"], true);
    } else {
        ensure!(headers.starts_with("HTTP/1.1 503"));
    }
    Ok(status)
}

fn url(address: SocketAddr) -> String {
    format!("ws://{address}/v1/dictation")
}

async fn connect(address: SocketAddr) -> Result<Socket> {
    Ok(connect_async(url(address)).await?.0)
}

async fn available(address: SocketAddr) -> Result<Socket> {
    time::timeout(GUARD, async {
        loop {
            let status = health(address).await?;
            if status["ready"] == true && status["busy"] == false {
                return connect(address).await;
            }
            tokio::task::yield_now().await;
        }
    })
    .await?
}

async fn send(socket: &mut Socket, value: Value) -> Result<()> {
    socket.send(Message::Text(value.to_string().into())).await?;
    Ok(())
}

async fn event(socket: &mut Socket, id: Option<&str>, kind: &str) -> Result<Value> {
    let msg = socket.next().await.context("unexpected websocket EOF")??;
    let value: Value = serde_json::from_str(msg.to_text()?)?;
    assert_eq!(value["kind"], kind, "{value}");
    assert_eq!(value["id"], json!(id));
    Ok(value)
}

async fn error(socket: &mut Socket, id: Option<&str>, message: &str) -> Result<()> {
    assert_eq!(event(socket, id, "error").await?["message"], message);
    Ok(())
}

async fn busy(address: SocketAddr) -> Result<()> {
    assert_eq!(health(address).await?["busy"], true);
    error(&mut connect(address).await?, None, "worker busy").await
}

async fn open(address: SocketAddr, term: &str) -> Result<Socket> {
    let mut socket = available(address).await?;
    send(
        &mut socket,
        json!({"op":"open","id":ID,"correction":true,"dictionary":[term]}),
    )
    .await?;
    let opened = event(&mut socket, Some(ID), "opened").await?;
    assert_eq!(opened["correction"], true);
    assert_eq!(opened["dictionary_size"], 1);
    Ok(socket)
}

async fn audio(socket: &mut Socket, bytes: usize) -> Result<()> {
    socket.send(Message::Binary(vec![1; bytes].into())).await?;
    Ok(())
}

// Keep the real socket and worker thread on real time except for an explicit
// jump after a round trip has established the phase under test.
async fn advance(seconds: u64) {
    time::pause();
    time::advance(Duration::from_secs(seconds)).await;
    time::resume();
}

// Replace only the model calls. The normal session machinery still handles
// segmentation, correction, wire events and cancellation.
struct DecodeGate {
    entered: oneshot::Sender<Arc<StopSignal>>,
    release: std::sync::mpsc::Receiver<()>,
    stop: Arc<StopSignal>,
}

struct Decoder {
    terms: String,
    gate: Option<DecodeGate>,
}

impl SegmentRecognizer for Decoder {
    fn decode(&mut self, pcm: &[u8], _: bool) -> Result<DecodedSegment, StreamError> {
        if let Some(gate) = self.gate.take() {
            gate.entered
                .send(gate.stop)
                .map_err(|_| StreamError::Terminated)?;
            gate.release
                .recv_timeout(GUARD)
                .map_err(|_| StreamError::Terminated)?;
        }
        if self.terms == "fault" {
            return Err(StreamError::Decode("private backend diagnostic".into()));
        }
        if self.terms == "oversized" {
            // JSON escaping alone consumes the entire budget before the envelope.
            return Ok(DecodedSegment::normal(
                "\\".repeat(MAX_SERVER_EVENT_BYTES / 2),
            ));
        }
        Ok(DecodedSegment::normal(format!(
            "{} {}",
            self.terms,
            pcm.len()
        )))
    }
}

struct Corrector(Option<tokio::sync::mpsc::Sender<()>>);

impl ProofreadBackend for Corrector {
    fn apply(
        &self,
        raw: &str,
        _: &[String],
        _: WritingProfile,
        ctx: &CorrectionContext<'_>,
    ) -> Result<(String, CorrectionStatus), ProofreadError> {
        if let Some(started) = &self.0 {
            started
                .try_send(())
                .map_err(|_| ProofreadError::new("observer gone"))?;
            if !ctx.wait_cancelled(GUARD) {
                return Err(ProofreadError::new("cancellation missed"));
            }
            // Only a real cancellation may acknowledge this call.
            started
                .try_send(())
                .map_err(|_| ProofreadError::new("observer gone"))?;
        }
        Ok((format!("{raw}."), CorrectionStatus::Ok))
    }
}

fn dictate(job: Job, mut gate: Option<DecodeGate>, corrector: Corrector) -> Result<()> {
    run_session(
        job,
        &Default::default(),
        crate::language::builtin("fr")?,
        Some(Arc::new(corrector)),
        &Config::default(),
        |_, _, terms| {
            Ok(Decoder {
                terms: terms.join(" "),
                gate: gate.take(),
            })
        },
    )
}

fn normal(job: Job) -> Result<()> {
    dictate(job, None, Corrector(None))
}

async fn completed(socket: &mut Socket, text: &str, samples: usize) -> Result<()> {
    for kind in ["commit", "raw"] {
        assert_eq!(event(socket, Some(ID), kind).await?["text"], text);
    }
    let final_text = event(socket, Some(ID), "final").await?;
    assert_eq!(final_text["status"], "ok");
    assert_eq!(final_text["text"], format!("{text}."));
    let end = event(socket, Some(ID), "end").await?;
    assert_eq!(end["end"], samples);
    assert_eq!(end["status"], "normal");
    Ok(())
}

async fn reuse(address: SocketAddr) -> Result<()> {
    let mut socket = open(address, "fresh").await?;
    audio(&mut socket, 640).await?;
    send(&mut socket, json!({"op":"finish"})).await?;
    completed(&mut socket, "fresh 640", 320).await
}

#[tokio::test]
async fn loading_origin_busy_and_ordered_dictation() -> Result<()> {
    let (release, gate) = sync_channel(1);
    exercise(
        Duration::ZERO,
        move || {
            gate.recv_timeout(GUARD)?;
            let owner = std::thread::current().id();
            Ok((ready(), move |job| {
                ensure!(std::thread::current().id() == owner, "model owner changed");
                normal(job)
            }))
        },
        async move |address| {
            assert_eq!(health(address).await?, json!({"ready":false}));
            error(&mut connect(address).await?, None, "worker loading").await?;
            release.try_send(())?;
            let mut request = url(address).into_client_request()?;
            request.headers_mut().insert("origin", "null".parse()?);
            assert!(
                matches!(connect_async(request).await, Err(Error::Http(r)) if r.status() == 403)
            );
            let mut socket = open(address, "first").await?;
            busy(address).await?;
            audio(&mut socket, 7680).await?;
            assert_eq!(
                event(&mut socket, Some(ID), "preview").await?["text"],
                "first 7680"
            );
            // Exercise both inclusive packet bounds and final partial framing.
            audio(&mut socket, 32_768).await?;
            audio(&mut socket, 2).await?;
            send(&mut socket, json!({"op":"finish"})).await?;
            completed(&mut socket, "first 40450", 20_225).await?;
            reuse(address).await
        },
    )
    .await
}

#[tokio::test]
async fn malformed_frames_and_decoder_failure_leave_the_next_session_clean() -> Result<()> {
    exercise(
        Duration::ZERO,
        || Ok((ready(), normal)),
        async |address| {
            let mut bad = available(address).await?;
            audio(&mut bad, 2).await?;
            error(&mut bad, None, "expected open").await?;
            let mut bad = available(address).await?;
            send(&mut bad, json!({"op":"open","id":ID,"dictionary":[""]})).await?;
            error(&mut bad, None, "invalid dictionary").await?;
            let mut bad = available(address).await?;
            send(
                &mut bad,
                json!({"op":"open","id":ID,"preview_ms":0,"replacements":[
                    {"heard":"Zorka","written":"Zorca"},{"heard":"zorka","written":"Other"}
                ]}),
            )
            .await?;
            error(&mut bad, None, "invalid replacements").await?;
            for size in [0, 3, 32_770] {
                let mut socket = open(address, "bad").await?;
                audio(&mut socket, size).await?;
                error(
                    &mut socket,
                    Some(ID),
                    "expected 2 to 32768 bytes of PCM16 in whole samples",
                )
                .await?;
            }
            let mut socket = open(address, "fault").await?;
            audio(&mut socket, 640).await?;
            send(&mut socket, json!({"op":"finish"})).await?;
            error(&mut socket, Some(ID), "Transcription failed").await?;
            reuse(address).await
        },
    )
    .await
}

#[tokio::test]
async fn oversized_preview_cancels_the_session_and_releases_the_slot() -> Result<()> {
    let (release, gate) = sync_channel(1);
    exercise(
        Duration::ZERO,
        move || {
            let mut gate = Some(gate);
            Ok((ready(), move |job: Job| {
                let Some(gate) = gate.take() else {
                    return normal(job);
                };
                let stop = Arc::clone(&job.stop);
                // Hold the sender to simulate cleanup still running after cancellation.
                let events = job.events.clone();
                normal(job)?;
                ensure!(stop.is_cancelled(), "worker missed cancellation");
                gate.recv_timeout(GUARD)?;
                drop(events);
                Ok(())
            }))
        },
        async move |address| {
            let mut socket = open(address, "oversized").await?;
            audio(&mut socket, 7680).await?;
            let reply = socket.next().await.context("expected an error")??;
            assert!(
                reply.len() <= MAX_SERVER_EVENT_BYTES,
                "sent {} bytes",
                reply.len()
            );
            let value: Value = serde_json::from_str(reply.to_text()?)?;
            assert_eq!(
                value,
                json!({"kind":"error", "id":ID, "message":"server event too large"})
            );
            busy(address).await?;
            release.try_send(())?;
            reuse(address).await
        },
    )
    .await
}

async fn ping(socket: &mut Socket) -> Result<()> {
    socket.send(Message::Ping(Default::default())).await?;
    let pong = socket.next().await.context("missing pong")??;
    assert!(matches!(pong, Message::Pong(_)), "{pong:?}");
    Ok(())
}

#[tokio::test]
async fn only_audio_extends_capture() -> Result<()> {
    exercise(
        Duration::from_secs(32),
        || Ok((ready(), normal)),
        async |address| {
            let mut socket = open(address, "idle").await?;
            advance(10).await;
            audio(&mut socket, 7680).await?;
            event(&mut socket, Some(ID), "preview").await?;
            for _ in 0..2 {
                advance(7).await;
                ping(&mut socket).await?;
            }
            advance(8).await;
            error(&mut socket, Some(ID), "capture idle").await?;
            reuse(address).await
        },
    )
    .await
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Exit {
    Finish,
    Overflow,
    Cancel,
    Disconnect,
    DrainTimeout,
}

#[tokio::test]
async fn blocked_asr_keeps_finish_capacity_and_cancels_out_of_band() -> Result<()> {
    for exit in [
        Exit::Finish,
        Exit::Overflow,
        Exit::Cancel,
        Exit::Disconnect,
        Exit::DrainTimeout,
    ] {
        let (entered, blocked) = oneshot::channel();
        let (release, gate) = sync_channel(1);
        let mut first = Some((entered, gate));
        let extra = if exit == Exit::DrainTimeout {
            Duration::from_secs(46)
        } else {
            Duration::ZERO
        };
        exercise(
            extra,
            move || {
                Ok((ready(), move |job: Job| {
                    let pause = first.take().map(|(entered, release)| DecodeGate {
                        entered,
                        release,
                        stop: Arc::clone(&job.stop),
                    });
                    dictate(job, pause, Corrector(None))
                }))
            },
            async move |address| {
                let mut socket = open(address, "old").await?;
                // Block in either the last ASR call or the first preview.
                if exit == Exit::DrainTimeout {
                    audio(&mut socket, 640).await?;
                    send(&mut socket, json!({"op":"finish"})).await?;
                } else {
                    audio(&mut socket, 7680).await?;
                }
                let stop = blocked.await?;
                if exit != Exit::DrainTimeout {
                    for _ in 0..INPUT_CAPACITY {
                        audio(&mut socket, 2).await?;
                    }
                    // A pong confirms every earlier frame was accepted.
                    ping(&mut socket).await?;
                }
                match exit {
                    Exit::Finish => {
                        send(&mut socket, json!({"op":"finish"})).await?;
                        ping(&mut socket).await?;
                        assert!(!stop.is_cancelled());
                        release.try_send(())?;
                        let bytes = 7680 + 2 * INPUT_CAPACITY;
                        event(&mut socket, Some(ID), "preview").await?;
                        completed(&mut socket, &format!("old {bytes}"), bytes / 2).await?;
                        return reuse(address).await;
                    }
                    Exit::Overflow => {
                        audio(&mut socket, 2).await?;
                        error(&mut socket, Some(ID), "audio queue overflow").await?;
                    }
                    Exit::Cancel => send(&mut socket, json!({"op":"cancel"})).await?,
                    // Close the TCP write half without a WebSocket close handshake.
                    Exit::Disconnect => socket.get_mut().shutdown().await?,
                    Exit::DrainTimeout => {
                        advance(46).await;
                        error(&mut socket, Some(ID), "end timed out").await?;
                    }
                }
                time::timeout(GUARD, async {
                    while !stop.is_cancelled() {
                        tokio::task::yield_now().await;
                    }
                })
                .await?;
                busy(address).await?;
                if exit == Exit::Cancel {
                    assert!(
                        socket.next().now_or_never().is_none(),
                        "premature cancel acknowledgement"
                    );
                }
                release.try_send(())?;
                if exit == Exit::Cancel {
                    assert_eq!(
                        event(&mut socket, Some(ID), "end").await?["status"],
                        "cancelled"
                    );
                }
                reuse(address).await
            },
        )
        .await?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProofreadExit {
    Cancel,
    Disconnect,
    Shutdown,
}

#[tokio::test]
async fn after_raw_cancellation_reaches_the_active_corrector_and_joins_it() -> Result<()> {
    for exit in [
        ProofreadExit::Cancel,
        ProofreadExit::Disconnect,
        ProofreadExit::Shutdown,
    ] {
        let (started, mut entered) = tokio::sync::mpsc::channel(1);
        let (cleaned, mut done) = oneshot::channel();
        let (release, gate) = sync_channel(1);
        let mut first = Some((started, cleaned, gate));
        exercise(
            Duration::ZERO,
            move || {
                Ok((ready(), move |job: Job| {
                    let Some((started, cleaned, gate)) = first.take() else {
                        return normal(job);
                    };
                    let stop = Arc::clone(&job.stop);
                    // Retain the sender until the test releases the owner's cleanup.
                    let _retained = job.events.clone();
                    dictate(job, None, Corrector(Some(started)))?;
                    ensure!(stop.is_cancelled(), "correction ended without cancellation");
                    let _ = cleaned.send(());
                    if exit != ProofreadExit::Shutdown {
                        gate.recv_timeout(GUARD)?;
                    }
                    Ok(())
                }))
            },
            async |address| {
                let mut socket = open(address, "old").await?;
                audio(&mut socket, 640).await?;
                send(&mut socket, json!({"op":"finish"})).await?;
                event(&mut socket, Some(ID), "commit").await?;
                event(&mut socket, Some(ID), "raw").await?;
                entered.recv().await.context("proofreader never entered")?;
                let mut live = match exit {
                    ProofreadExit::Cancel => {
                        send(&mut socket, json!({"op":"cancel"})).await?;
                        Some(socket)
                    }
                    ProofreadExit::Disconnect => {
                        drop(socket);
                        None
                    }
                    ProofreadExit::Shutdown => return Ok(Some(socket)),
                };
                (&mut done).await?;
                busy(address).await?;
                if let Some(socket) = live.as_mut() {
                    assert!(
                        socket.next().now_or_never().is_none(),
                        "late text or early end"
                    );
                }
                release.try_send(())?;
                if let Some(socket) = live.as_mut() {
                    assert_eq!(event(socket, Some(ID), "end").await?["status"], "cancelled");
                }
                reuse(address).await?;
                Ok(None)
            },
        )
        .await?;
        entered
            .try_recv()
            .context("proofreader did not observe cancellation")?;
        if exit == ProofreadExit::Shutdown {
            done.try_recv()
                .context("server returned before correction stopped")?;
        }
    }
    Ok(())
}

#[tokio::test]
async fn fatal_worker_error_stops_the_server() -> Result<()> {
    let result = exercise(
        Duration::ZERO,
        || Ok((ready(), |_: Job| bail!("unrecoverable model failure"))),
        async |address| {
            let mut socket = available(address).await?;
            send(&mut socket, json!({"op":"open","id":ID})).await?;
            // Shutdown must originate from the owner, not the client.
            let _ = socket.next().await;
            Ok(())
        },
    )
    .await;
    assert!(
        matches!(result, Err(ref e) if format!("{e:#}").contains("unrecoverable model failure")),
        "{result:?}"
    );
    Ok(())
}

async fn next_text_event(socket: &mut Socket, id: Option<&str>, kind: &str) -> Result<Value> {
    loop {
        let msg = socket.next().await.context("unexpected websocket EOF")??;
        if matches!(msg, Message::Pong(_) | Message::Ping(_)) {
            continue;
        }
        let value: Value = serde_json::from_str(msg.to_text()?)?;
        assert_eq!(value["kind"], kind, "{value}");
        assert_eq!(value["id"], json!(id));
        return Ok(value);
    }
}

#[tokio::test]
async fn post_finish_flood_and_pings_do_not_starve_outbound_events() -> Result<()> {
    exercise(
        Duration::ZERO,
        || Ok((ready(), normal)),
        async |address| {
            // 1. Continuous post-Finish audio flood while reading drain events.
            let mut socket = open(address, "flood").await?;
            audio(&mut socket, 640).await?;
            send(&mut socket, json!({"op":"finish"})).await?;
            let (mut writer, mut reader) = socket.split();
            let stop_flood = Arc::new(AtomicBool::new(false));
            let stop_flood_task = Arc::clone(&stop_flood);
            let flooder = tokio::spawn(async move {
                for _ in 0..300 {
                    if stop_flood_task.load(Ordering::Acquire) {
                        break;
                    }
                    if writer
                        .send(Message::Binary(vec![1; 64].into()))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                writer
            });
            for kind in ["commit", "raw"] {
                let msg = reader.next().await.context("unexpected websocket EOF")??;
                let value: Value = serde_json::from_str(msg.to_text()?)?;
                assert_eq!(value["kind"], kind, "{value}");
                assert_eq!(value["text"], "flood 640");
            }
            let final_msg = reader.next().await.context("unexpected websocket EOF")??;
            let final_val: Value = serde_json::from_str(final_msg.to_text()?)?;
            assert_eq!(final_val["kind"], "final");
            assert_eq!(final_val["text"], "flood 640.");
            let end_msg = reader.next().await.context("unexpected websocket EOF")??;
            let end_val: Value = serde_json::from_str(end_msg.to_text()?)?;
            assert_eq!(end_val["kind"], "end");
            assert_eq!(end_val["status"], "normal");
            stop_flood.store(true, Ordering::Release);
            let _ = flooder.await;

            // 2. Flood 300 Ping frames immediately after Finish.
            let mut socket = open(address, "pings").await?;
            audio(&mut socket, 640).await?;
            socket
                .feed(Message::Text(json!({"op":"finish"}).to_string().into()))
                .await?;
            for _ in 0..300 {
                socket.feed(Message::Ping(Default::default())).await?;
            }
            socket.flush().await?;
            for kind in ["commit", "raw"] {
                assert_eq!(
                    next_text_event(&mut socket, Some(ID), kind).await?["text"],
                    "pings 640"
                );
            }
            assert_eq!(
                next_text_event(&mut socket, Some(ID), "final").await?["text"],
                "pings 640."
            );
            assert_eq!(
                next_text_event(&mut socket, Some(ID), "end").await?["status"],
                "normal"
            );

            // 3. Pipelined Ping burst before the initial open frame.
            let mut socket = available(address).await?;
            for _ in 0..200 {
                socket.feed(Message::Ping(Default::default())).await?;
            }
            socket
                .feed(Message::Text(
                    json!({"op":"open","id":ID,"dictionary":["ping"]})
                        .to_string()
                        .into(),
                ))
                .await?;
            socket.flush().await?;
            next_text_event(&mut socket, Some(ID), "opened").await?;
            send(&mut socket, json!({"op":"cancel"})).await?;
            assert_eq!(
                next_text_event(&mut socket, Some(ID), "end").await?["status"],
                "cancelled"
            );

            reuse(address).await
        },
    )
    .await
}

#[tokio::test]
async fn positional_json_array_open_request_is_rejected_over_websocket() -> Result<()> {
    exercise(
        Duration::ZERO,
        || Ok((ready(), normal)),
        async |address| {
            let mut socket = available(address).await?;
            send(
                &mut socket,
                json!(["open", ID, "codex", "clean", false, [], 240, 480]),
            )
            .await?;
            error(&mut socket, None, "invalid open request").await?;
            reuse(address).await
        },
    )
    .await
}

#[tokio::test]
async fn shutdown_during_startup_cancels_load_promptly() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (entered_tx, entered_rx) = oneshot::channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let observed_cancel = Arc::new(AtomicBool::new(false));
    let observed_cancel_worker = Arc::clone(&observed_cancel);
    type JobHandler = fn(Job) -> Result<()>;
    let server = serve_with(
        listener,
        Timeouts::default(),
        move |cancelled, deadline| -> Result<(Value, JobHandler)> {
            ensure!(
                deadline > StdInstant::now(),
                "startup deadline must be in the future"
            );
            let _ = entered_tx.send(());
            let guard = StdInstant::now() + GUARD;
            while !cancelled.load(Ordering::Acquire) && StdInstant::now() < guard {
                std::thread::yield_now();
            }
            observed_cancel_worker.store(cancelled.load(Ordering::Acquire), Ordering::Release);
            bail!("startup cancelled")
        },
        async { shutdown_rx.await.map_err(std::io::Error::other) },
    );
    let driver = async {
        entered_rx.await.context("load never started")?;
        assert_eq!(health(address).await?, json!({"ready":false}));
        let _ = shutdown_tx.send(());
        Ok::<(), anyhow::Error>(())
    };
    let (served, driven) = time::timeout(GUARD, async { tokio::join!(server, driver) }).await?;
    driven?;
    served?;
    assert!(
        observed_cancel.load(Ordering::Acquire),
        "shutdown did not propagate cancellation to startup load"
    );
    // Confirm the HTTP listener was shut down cleanly before serve_with returned.
    assert!(TcpStream::connect(address).await.is_err());
    Ok(())
}

async fn serve_with_stalled_loader(
    release: std::sync::mpsc::Receiver<()>,
    observed_cancel: std::sync::mpsc::SyncSender<bool>,
) -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (entered_tx, entered_rx) = oneshot::channel();
    let server = serve_with(
        listener,
        Timeouts::default(),
        move |cancelled, _deadline| {
            let _ = entered_tx.send(());
            // Ignore cancellation until released. Bound this wait even if
            // runtime shutdown regresses and waits for the loader.
            release.recv_timeout(GUARD)?;
            observed_cancel.send(cancelled.load(Ordering::Acquire))?;
            Ok((ready(), normal))
        },
        std::future::pending(),
    );
    let driver = async {
        entered_rx.await.context("load never started")?;
        // Advance past the startup limit.
        advance(601).await;
        // Wait for HTTP shutdown to finish so serve_with is waiting on
        // STARTUP_ABORT_GRACE (5 s), then step virtual time past the grace.
        while TcpStream::connect(address).await.is_ok() {
            tokio::task::yield_now().await;
        }
        for _ in 0..8 {
            advance(1).await;
        }
        std::future::pending::<Result<()>>().await
    };
    time::timeout(GUARD + Duration::from_secs(615), async {
        tokio::select! {
            res = server => res,
            res = driver => res,
        }
    })
    .await?
}

#[test]
fn hanging_startup_load_does_not_defeat_startup_timeout() -> Result<()> {
    let (release_tx, release_rx) = sync_channel(1);
    let (cancelled_tx, cancelled_rx) = sync_channel(1);
    let err = runtime::run(serve_with_stalled_loader(release_rx, cancelled_tx))
        .err()
        .context("hanging load unexpectedly succeeded")?;
    assert!(
        format!("{err:#}").contains("startup timed out"),
        "unexpected error: {err:#}"
    );
    // Keep the loader blocked until the runtime has returned the error.
    release_tx
        .send(())
        .context("runtime waited for the stalled loader")?;
    assert!(cancelled_rx.recv_timeout(GUARD)?);
    Ok(())
}

async fn serve_with_wedged_shutdown_worker(release: std::sync::mpsc::Receiver<()>) -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (entered_tx, entered_rx) = oneshot::channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let mut entered_tx = Some(entered_tx);
    let server = serve_with(
        listener,
        Timeouts::default(),
        move |_, _| {
            Ok((ready(), move |_job: Job| {
                if let Some(tx) = entered_tx.take() {
                    let _ = tx.send(());
                }
                // Ignore cancellation until released after serve_with returns.
                release.recv_timeout(GUARD)?;
                Ok(())
            }))
        },
        async { shutdown_rx.await.map_err(std::io::Error::other) },
    );
    let driver = async {
        let mut socket = available(address).await?;
        send(&mut socket, json!({"op":"open","id":ID})).await?;
        entered_rx.await.context("worker never entered job")?;
        drop(socket);
        let _ = shutdown_tx.send(());
        // Wait for HTTP shutdown to finish so serve_with is waiting on
        // SHUTDOWN_ABORT_GRACE (5 s), then step virtual time past the grace.
        while TcpStream::connect(address).await.is_ok() {
            tokio::task::yield_now().await;
        }
        for _ in 0..8 {
            advance(1).await;
        }
        std::future::pending::<Result<()>>().await
    };
    time::timeout(GUARD + Duration::from_secs(15), async {
        tokio::select! {
            res = server => res,
            res = driver => res,
        }
    })
    .await?
}

#[test]
fn wedged_worker_during_shutdown_does_not_hang_past_grace() -> Result<()> {
    let (release_tx, release_rx) = sync_channel(1);
    let err = runtime::run(serve_with_wedged_shutdown_worker(release_rx))
        .err()
        .context("wedged worker shutdown unexpectedly succeeded")?;
    assert!(
        format!("{err:#}").contains("shutdown grace"),
        "unexpected error: {err:#}"
    );
    // Keep the worker blocked until the runtime has returned the error.
    release_tx
        .send(())
        .context("runtime waited for the wedged worker")?;
    Ok(())
}

#[tokio::test]
async fn primary_shutdown_error_is_not_masked_by_owner_teardown_error() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = listener.local_addr()?;
    let (entered_tx, entered_rx) = oneshot::channel();
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<std::io::Error>();
    let owner_finished = Arc::new(AtomicBool::new(false));
    let owner_finished_worker = Arc::clone(&owner_finished);
    let mut entered_tx = Some(entered_tx);
    let server = serve_with(
        listener,
        Timeouts::default(),
        move |_, _| {
            Ok((ready(), move |job: Job| {
                let stop = Arc::clone(&job.stop);
                if let Some(tx) = entered_tx.take() {
                    let _ = tx.send(());
                }
                let guard = StdInstant::now() + GUARD;
                while !stop.is_cancelled() && StdInstant::now() < guard {
                    std::thread::yield_now();
                }
                owner_finished_worker.store(true, Ordering::Release);
                bail!("secondary teardown failure")
            }))
        },
        async {
            let err = shutdown_rx.await.unwrap_or_else(std::io::Error::other);
            Err(err)
        },
    );
    let client = async {
        let mut socket = available(address).await?;
        send(&mut socket, json!({"op":"open","id":ID})).await?;
        entered_rx.await.context("worker never entered job")?;
        let _ = shutdown_tx.send(std::io::Error::other("primary shutdown error"));
        Ok::<Socket, anyhow::Error>(socket)
    };
    let (served, requested) = time::timeout(GUARD, async { tokio::join!(server, client) }).await?;
    let _socket = requested?;
    assert!(
        owner_finished.load(Ordering::Acquire),
        "serve_with returned before awaiting owner teardown"
    );
    let err = served
        .err()
        .context("primary shutdown error unexpectedly succeeded")?;
    assert!(
        format!("{err:#}").contains("primary shutdown error"),
        "primary error was masked: {err:#}"
    );
    Ok(())
}

#[test]
fn stop_signal_never_keeps_or_drops_proofread_backend() -> Result<()> {
    struct DropTracker {
        dropped: Arc<AtomicBool>,
        drop_thread: Arc<std::sync::Mutex<Option<std::thread::ThreadId>>>,
    }

    impl Drop for DropTracker {
        fn drop(&mut self) {
            *self.drop_thread.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(std::thread::current().id());
            self.dropped.store(true, Ordering::Release);
        }
    }

    impl ProofreadBackend for DropTracker {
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

    let dropped = Arc::new(AtomicBool::new(false));
    let drop_thread = Arc::new(std::sync::Mutex::new(None));
    let stop = Arc::new(StopSignal::default());

    let backend = Arc::new(DropTracker {
        dropped: Arc::clone(&dropped),
        drop_thread: Arc::clone(&drop_thread),
    });
    let stop_worker = Arc::clone(&stop);
    let (ready_tx, ready_rx) = sync_channel(1);
    let (drop_tx, drop_rx) = sync_channel(1);

    let worker = std::thread::spawn(move || {
        let worker_id = std::thread::current().id();
        let window = Arc::new(CorrectionWindow::with_system_clock(backend));
        let gate = window.cancel_gate();
        stop_worker.attach(Some(Arc::clone(&gate)));
        let _ = ready_tx.send((worker_id, gate));
        // Wait until the caller holds an upgraded Arc<CancelGate>, then drop
        // the CorrectionWindow on this worker thread.
        let _ = drop_rx.recv();
        drop(window);
    });

    let (worker_id, held_gate) = ready_rx.recv_timeout(GUARD)?;
    assert!(!dropped.load(Ordering::Acquire));
    // Even while the non-worker thread holds `Arc<CancelGate>` (the exact
    // state during `StopSignal::cancel()`), dropping `CorrectionWindow` on the
    // worker thread MUST drop the backend immediately on the worker thread.
    let _ = drop_tx.send(());
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("worker panicked"))?;
    assert!(
        dropped.load(Ordering::Acquire),
        "CancelGate kept ProofreadBackend alive"
    );
    assert_eq!(
        *drop_thread.lock().unwrap_or_else(|e| e.into_inner()),
        Some(worker_id),
        "ProofreadBackend was not dropped on the worker thread"
    );
    // Cancelling after the window dropped is safe and only touches CancelGate.
    stop.cancel();
    assert!(held_gate.is_cancelled());
    Ok(())
}

#[test]
fn opened_reports_replacement_pairs_only_when_the_request_has_some() {
    let opened = |replacement_count| {
        super::event_wire(crate::progressive::SessionEvent::Opened {
            id: ID.to_owned(),
            dictionary_size: 0,
            profile_terms_added: 0,
            replacement_count,
            mode: crate::prompts::TranscriptionMode::Clean,
            correction: false,
            correction_ready: false,
        })
    };
    assert!(matches!(
        opened(0),
        Some(lexis_protocol::ServerEvent::Opened {
            replacement_count: None,
            ..
        })
    ));
    assert!(matches!(
        opened(2),
        Some(lexis_protocol::ServerEvent::Opened {
            replacement_count: Some(2),
            ..
        })
    ));
}
