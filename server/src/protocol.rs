//! HTTP routing, WebSocket input validation and event encoding.

use std::{
    borrow::Cow,
    fmt, io,
    sync::{Arc, OnceLock},
    time::Duration,
};

use axum::{
    Json, Router,
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
    serve::ListenerExt,
};
use lexis_protocol::{
    DICTATION_PATH, HEALTH_PATH, MAX_AUDIO_MESSAGE_BYTES, MAX_SERVER_EVENT_BYTES,
    MAX_TEXT_MESSAGE_BYTES, MIN_PREVIEW_MS, ServerEvent, is_valid_id,
};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::{
    net::TcpListener,
    sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch},
    time::timeout,
};

use crate::{
    config::Preview,
    input::object,
    progressive::SessionConfig,
    prompts::{TranscriptionMode, WritingProfile, is_valid_dictionary},
    replacements::{Replacement, Replacements},
};

/// Upper bound on concurrent upgraded connections waiting only to receive a
/// busy/loading/offline error frame.
const MAX_REJECT_TASKS: usize = 8;

pub(super) type Client = (WebSocket, OwnedSemaphorePermit);

fn write_line_lossy(writer: &mut impl io::Write, args: fmt::Arguments<'_>) {
    // Best-effort operational logging; never panic on a broken stderr pipe.
    let _ = writeln!(writer, "{args}");
}

pub(super) fn log_stderr(args: fmt::Arguments<'_>) {
    write_line_lossy(&mut io::stderr(), args);
}

/// Wait until the shared shutdown watch transitions to `true` or disconnects.
pub(super) async fn wait_shutdown(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow_and_update() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
}

#[derive(Clone)]
struct Service {
    ready: Arc<OnceLock<Value>>,
    slot: Arc<Semaphore>,
    reject_slots: Arc<Semaphore>,
    clients: mpsc::Sender<Client>,
    shutdown: watch::Receiver<bool>,
    write: Duration,
}

fn is_valid_port(port: &str) -> bool {
    !port.is_empty()
        && port.bytes().all(|b| b.is_ascii_digit())
        && port.parse::<u16>().is_ok_and(|p| p > 0)
}

fn is_loopback_host_header(headers: &HeaderMap) -> bool {
    let mut values = headers.get_all(header::HOST).iter();
    let (Some(raw), None) = (values.next(), values.next()) else {
        return false;
    };
    let Ok(value) = raw.to_str() else {
        return false;
    };
    let host = if let Some(rest) = value.strip_prefix('[') {
        let Some((addr, after)) = rest.split_once(']') else {
            return false;
        };
        if !after.is_empty() && !after.strip_prefix(':').is_some_and(is_valid_port) {
            return false;
        }
        return addr == "::1";
    } else if let Some((name, port)) = value.rsplit_once(':') {
        if !is_valid_port(port) {
            return false;
        }
        name
    } else {
        value
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1"
}

fn is_allowed_loopback_request(headers: &HeaderMap) -> bool {
    // Unauthenticated loopback endpoints never serve browser pages or non-loopback hosts.
    !headers.contains_key(header::ORIGIN) && is_loopback_host_header(headers)
}

async fn health(State(service): State<Service>, headers: HeaderMap) -> Response {
    if !is_allowed_loopback_request(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    let Some(mut status) = service.ready.get().cloned() else {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({"ready":false})),
        )
            .into_response();
    };
    status["ready"] = true.into();
    status["busy"] = (service.slot.available_permits() == 0).into();
    Json(status).into_response()
}

async fn dictation(
    State(service): State<Service>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if !is_allowed_loopback_request(&headers) {
        return StatusCode::FORBIDDEN.into_response();
    }
    if *service.shutdown.borrow() {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let mut reject_permit =
        if service.ready.get().is_none() || service.slot.available_permits() == 0 {
            let Ok(permit) = Arc::clone(&service.reject_slots).try_acquire_owned() else {
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            };
            Some(permit)
        } else {
            None
        };
    ws.max_message_size(MAX_TEXT_MESSAGE_BYTES)
        .max_frame_size(MAX_TEXT_MESSAGE_BYTES)
        .write_buffer_size(0)
        .on_upgrade(move |mut socket| async move {
            let mut shutdown = service.shutdown.clone();
            tokio::select! {
                biased;
                () = wait_shutdown(&mut shutdown) => {}
                () = async {
                    async fn reject_bounded(
                        socket: &mut WebSocket,
                        message: &str,
                        permit: &mut Option<OwnedSemaphorePermit>,
                        slots: &Arc<Semaphore>,
                        write: Duration,
                    ) {
                        if permit.is_none() {
                            *permit = Arc::clone(slots).try_acquire_owned().ok();
                            if permit.is_none() {
                                return;
                            }
                        }
                        reject(socket, None, message, write).await;
                    }
                    if service.ready.get().is_none() {
                        reject_bounded(
                            &mut socket,
                            "worker loading",
                            &mut reject_permit,
                            &service.reject_slots,
                            service.write,
                        )
                        .await;
                    } else if let Ok(permit) = service.slot.try_acquire_owned() {
                        // Do not occupy a rejection slot while waiting for the transport queue.
                        drop(reject_permit.take());
                        if let Err(mut err) = service.clients.send((socket, permit)).await {
                            reject_bounded(
                                &mut err.0.0,
                                "worker offline",
                                &mut reject_permit,
                                &service.reject_slots,
                                service.write,
                            )
                            .await;
                        }
                    } else {
                        reject_bounded(
                            &mut socket,
                            "worker busy",
                            &mut reject_permit,
                            &service.reject_slots,
                            service.write,
                        )
                        .await;
                    }
                } => {}
            }
        })
}

// Bound the complete JSON payload as it is written, including escaped strings.
struct EventBuffer(Vec<u8>);

impl io::Write for EventBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_SERVER_EVENT_BYTES - self.0.len() {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub(super) fn encode_event(event: &ServerEvent) -> Result<Message, &'static str> {
    const INVALID: &str = "could not serialize server event";
    let mut buffer = EventBuffer(Vec::new());
    serde_json::to_writer(&mut buffer, event).map_err(|error| {
        if error.io_error_kind() == Some(io::ErrorKind::FileTooLarge) {
            "server event too large"
        } else {
            INVALID
        }
    })?;
    let text = String::from_utf8(buffer.0).map_err(|_| INVALID)?;
    Ok(Message::Text(text.into()))
}

pub(super) async fn reject(
    socket: &mut WebSocket,
    id: Option<&str>,
    message: &str,
    limit: Duration,
) {
    let event = ServerEvent::error(id.map(str::to_owned), message);
    let Ok(reply) = encode_event(&event) else {
        log_stderr(format_args!("could not encode error event"));
        return;
    };
    let send = socket.send(reply);
    // A disconnected client has no further error channel.
    if timeout(limit, send).await.is_err() {
        log_stderr(format_args!("client write timed out"));
    }
}

pub(super) fn router(
    ready: Arc<OnceLock<Value>>,
    shutdown: watch::Receiver<bool>,
    write: Duration,
) -> (Router, mpsc::Receiver<Client>) {
    let (clients, incoming) = mpsc::channel(1);
    let service = Service {
        ready,
        slot: Arc::new(Semaphore::new(1)),
        reject_slots: Arc::new(Semaphore::new(MAX_REJECT_TASKS)),
        clients,
        shutdown,
        write,
    };
    let app = Router::new()
        .route(HEALTH_PATH, get(health))
        .route(DICTATION_PATH, get(dictation))
        .with_state(service);
    (app, incoming)
}

pub(super) fn configure(
    listener: TcpListener,
) -> io::Result<impl axum::serve::Listener<Addr = std::net::SocketAddr, Io = tokio::net::TcpStream>>
{
    log_stderr(format_args!(
        "Lexis listening on {}",
        listener.local_addr()?
    ));
    let listener = listener.tap_io(|tcp| {
        if let Err(error) = tcp.set_nodelay(true) {
            log_stderr(format_args!("could not disable Nagle's algorithm: {error}"));
        }
    });
    Ok(listener)
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Operation {
    Open,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Open {
    #[expect(dead_code, reason = "The tag is only checked while parsing")]
    op: Operation,
    pub(super) id: String,
    #[serde(default)]
    profile: WritingProfile,
    #[serde(default)]
    mode: TranscriptionMode,
    #[serde(default)]
    correction: bool,
    #[serde(default)]
    dictionary: Vec<String>,
    #[serde(default)]
    replacements: Vec<Pair>,
    first_preview_ms: Option<u16>,
    preview_ms: Option<u16>,
}

#[derive(Deserialize)]
#[serde(transparent)]
struct Pair(#[serde(deserialize_with = "object")] Replacement);

#[derive(Deserialize)]
struct OpenObject(#[serde(deserialize_with = "object")] Open);

impl Open {
    /// Use the server's preview cadence for any interval the client left out.
    pub(super) fn into_config(self, preview: &Preview) -> SessionConfig {
        SessionConfig {
            id: self.id,
            profile: self.profile,
            mode: self.mode,
            correction: self.correction,
            dictionary: self.dictionary,
            replacements: self
                .replacements
                .into_iter()
                .map(|Pair(pair)| pair)
                .collect(),
            preview_ms: self.preview_ms.map_or(preview.interval_ms, u32::from),
            first_preview_ms: Some(self.first_preview_ms.map_or(preview.first_ms, u32::from)),
        }
    }

    pub(super) fn parse(text: &str) -> Result<Self, Cow<'static, str>> {
        let OpenObject(request) =
            serde_json::from_str(text).map_err(|_| Cow::Borrowed("invalid open request"))?;
        if !is_valid_id(&request.id) {
            return Err(Cow::Borrowed("invalid session id"));
        }
        if !is_valid_dictionary(&request.dictionary) {
            return Err(Cow::Borrowed("invalid dictionary"));
        }
        if Replacements::new(request.replacements.iter().map(|Pair(pair)| pair)).is_err() {
            return Err(Cow::Borrowed("invalid replacements"));
        }
        if [request.first_preview_ms, request.preview_ms]
            .into_iter()
            .flatten()
            .any(|ms| u32::from(ms) < MIN_PREVIEW_MS)
        {
            return Err(Cow::Owned(format!(
                "preview intervals must be at least {MIN_PREVIEW_MS} ms"
            )));
        }
        Ok(request)
    }
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum Stop {
    Finish {},
    Cancel {},
}

pub(super) enum Input {
    Audio(axum::body::Bytes),
    Stop(Stop),
    Control,
}

impl Input {
    pub(super) fn parse(msg: Message) -> Result<Self, Cow<'static, str>> {
        match msg {
            Message::Text(json) => serde_json::from_str(&json)
                .map(Self::Stop)
                .map_err(|_| Cow::Borrowed("expected finish or cancel")),
            Message::Binary(bytes)
                if !bytes.is_empty()
                    && bytes.len() <= MAX_AUDIO_MESSAGE_BYTES
                    && bytes.len().is_multiple_of(2) =>
            {
                Ok(Self::Audio(bytes))
            }
            Message::Binary(_) => Err(Cow::Owned(format!(
                "expected 2 to {MAX_AUDIO_MESSAGE_BYTES} bytes of PCM16 in whole samples"
            ))),
            Message::Ping(_) | Message::Pong(_) => Ok(Self::Control),
            Message::Close(_) => Ok(Self::Stop(Stop::Cancel {})),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_limit_counts_utf8_escaping_and_the_envelope() -> anyhow::Result<()> {
        let raw = |text| ServerEvent::Raw {
            id: "s\"1".into(),
            text,
            needs_review: false,
        };
        let mut text = String::from("é\"\\\n");
        let base = serde_json::to_vec(&raw(text.clone()))?.len();
        text.push_str(&"x".repeat(MAX_SERVER_EVENT_BYTES - base));
        let event = raw(text.clone());
        let message = encode_event(&event).expect("exactly at the limit");
        assert_eq!(message.to_text()?.len(), MAX_SERVER_EVENT_BYTES);
        assert_eq!(message.to_text()?, serde_json::to_string(&event)?);

        text.push('x');
        assert!(text.len() < MAX_SERVER_EVENT_BYTES);
        let oversized = raw(text);
        assert_eq!(
            serde_json::to_vec(&oversized)?.len(),
            MAX_SERVER_EVENT_BYTES + 1
        );
        assert_eq!(
            encode_event(&oversized).unwrap_err(),
            "server event too large"
        );
        Ok(())
    }

    #[test]
    fn the_server_cadence_fills_intervals_the_client_leaves_out() -> Result<(), Cow<'static, str>> {
        let preview = Preview::default();
        let wire = Open::parse(r#"{"op":"open","id":"a"}"#)?.into_config(&preview);
        let direct = SessionConfig::new("a");
        assert_eq!(wire, direct);
        assert_eq!(wire.first_preview_ms, Some(preview.first_ms));
        assert_eq!(wire.preview_ms, preview.interval_ms);

        let custom = Preview {
            first_ms: 100,
            interval_ms: 200,
        };
        let partial = Open::parse(r#"{"op":"open","id":"a","preview_ms":60}"#)?;
        let partial = partial.into_config(&custom);
        assert_eq!(partial.first_preview_ms, Some(100));
        assert_eq!(partial.preview_ms, 60);
        Ok(())
    }

    #[test]
    fn only_a_valid_open_enters_the_worker() {
        for data in [
            json!({"op":"open","id":"a","dictionary":[""]}),
            json!({"op":"open","id":"a","dictionary":["a\nb"]}),
            json!({"op":"open","id":"a","dictionary":vec!["x"; 513]}),
            json!({"op":"open","id":"a","replacements":[{"heard":"...","written":"x"}]}),
            json!({"op":"open","id":"a","replacements":[{"heard":"x","written":""}]}),
            json!({"op":"open","id":"a","replacements":[{"heard":"x"}]}),
            json!({"op":"open","id":"a","replacements":[{"heard":"x","written":"y","note":1}]}),
            json!({"op":"open","id":"a","replacements":[["x", "y"]]}),
            json!({"op":"open","id":"a","replacements":[
                {"heard":"Zorka","written":"Zorca"},{"heard":"zorka","written":"Other"}]}),
            json!({"op":"open","id":"a","profile":"unknown"}),
            json!({"op":"open","id":"a","mode":"unknown"}),
            json!({"op":"open","id":"a","preview_ms":0}),
            json!({"op":"open","id":"a","extra":false}),
            json!({"op":"open","id":""}),
            json!({"op":"cancel","id":"a"}),
            json!({"id":"a"}),
            json!(["open", "a", "codex", "clean", false, [], 240, 480]),
            json!(["open", "a"]),
            json!("open"),
            json!(null),
        ] {
            assert!(Open::parse(&data.to_string()).is_err(), "{data}");
        }
        assert!(Open::parse(r#"{"op":"open","id":"a","id":"b"}"#).is_err());
        let pairs =
            json!({"op":"open","id":"a","replacements":[{"heard":"Zorka","written":"Zorca"}]});
        let config =
            Open::parse(&pairs.to_string()).map(|open| open.into_config(&Preview::default()));
        assert!(config.is_ok_and(|config| {
            config.replacements.len() == 1 && config.replacements[0].written == "Zorca"
        }));
        assert!(Open::parse(r#"{"op":"open","id":"a"} trailing"#).is_err());
    }

    #[test]
    fn write_line_lossy_never_panics_on_broken_pipe() {
        struct BrokenPipe;
        impl io::Write for BrokenPipe {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed pipe"))
            }

            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed pipe"))
            }
        }

        write_line_lossy(&mut BrokenPipe, format_args!("broken pipe must not panic"));
    }

    #[test]
    fn audio_must_contain_complete_bounded_samples() {
        for n in [0, 1, 3, 32_770] {
            assert!(Input::parse(Message::Binary(vec![0; n].into())).is_err());
        }
        for n in [2, 640, 32_768] {
            assert!(matches!(
                Input::parse(Message::Binary(vec![0; n].into())),
                Ok(Input::Audio(_))
            ));
        }
    }

    #[tokio::test]
    async fn shutdown_cancels_parked_on_upgrade_task() {
        use std::future::IntoFuture as _;
        use tokio_tungstenite::connect_async;

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let ready = Arc::new(OnceLock::new());
        let _ = ready.set(json!({"kind":"ready","protocol":1}));
        let (clients, incoming) = mpsc::channel(1);
        let slot = Arc::new(Semaphore::new(2));
        // Use 2 slot permits with a capacity-1 `clients` queue so the second
        // upgraded connection deterministically parks in `clients.send(...)`.
        let service = Service {
            ready,
            slot: Arc::clone(&slot),
            reject_slots: Arc::new(Semaphore::new(MAX_REJECT_TASKS)),
            clients,
            shutdown: shutdown_rx.clone(),
            write: Duration::from_secs(5),
        };
        let app = Router::new()
            .route(HEALTH_PATH, get(health))
            .route(DICTATION_PATH, get(dictation))
            .with_state(service);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let mut server_shutdown = shutdown_rx;
        let server = tokio::spawn(
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    wait_shutdown(&mut server_shutdown).await;
                })
                .into_future(),
        );
        let ws_url = format!("ws://{addr}/v1/dictation");

        let _first = connect_async(&ws_url).await.expect("first connect");
        timeout(Duration::from_secs(3), async {
            while incoming.is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("first client queued");

        let _second = connect_async(&ws_url).await.expect("second connect");
        timeout(Duration::from_secs(3), async {
            while slot.available_permits() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("second on_upgrade parked");

        // Shutdown cancels the parked on_upgrade task even while `incoming` is
        // never drained, releasing its slot permit and letting axum finish.
        let _ = shutdown_tx.send(true);
        timeout(Duration::from_secs(3), async {
            while slot.available_permits() != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("parked on_upgrade cancelled on shutdown");
        timeout(Duration::from_secs(3), server)
            .await
            .expect("server stopped")
            .expect("server task")
            .expect("axum serve ok");
        drop(incoming);
        assert_eq!(slot.available_permits(), 2);
    }

    #[test]
    fn host_header_validation_allows_only_loopback_literals() {
        let with_host = |value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(header::HOST, value.parse().expect("valid header value"));
            headers
        };
        for valid in [
            "localhost",
            "LOCALHOST",
            "localhost:8765",
            "LocalHost:80",
            "127.0.0.1",
            "127.0.0.1:8765",
            "[::1]",
            "[::1]:8765",
        ] {
            assert!(is_loopback_host_header(&with_host(valid)), "{valid}");
        }
        for invalid in [
            "",
            "evil.example",
            "evil.example:8765",
            "localhost.evil.example:8765",
            "127.0.0.1.evil.example:8765",
            "127.0.0.2:8765",
            "::1",
            "[::1",
            "[::1]extra",
            "[::1]:0",
            "[::1]:99999",
            "localhost:",
            "localhost:0",
            "localhost:abc",
            "localhost:99999",
            "127.0.0.1:80:90",
            "user@localhost",
        ] {
            assert!(!is_loopback_host_header(&with_host(invalid)), "{invalid}");
        }
        assert!(!is_loopback_host_header(&HeaderMap::new()));
        let mut dup = HeaderMap::new();
        dup.append(header::HOST, "127.0.0.1:8765".parse().expect("header"));
        dup.append(header::HOST, "127.0.0.1:8765".parse().expect("header"));
        assert!(!is_loopback_host_header(&dup));
    }

    async fn raw_http_status(addr: std::net::SocketAddr, request: &str) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.expect("connect");
        stream.write_all(request.as_bytes()).await.expect("write");
        let mut buf = [0_u8; 256];
        let n = stream.read(&mut buf).await.expect("read");
        let line = std::str::from_utf8(&buf[..n])
            .expect("utf8")
            .lines()
            .next()
            .expect("status line");
        line.split_whitespace()
            .nth(1)
            .expect("status code")
            .parse()
            .expect("u16 status")
    }

    #[tokio::test]
    async fn health_and_dictation_enforce_origin_host_and_reject_bound() {
        use std::future::IntoFuture as _;
        use tokio_tungstenite::{
            connect_async,
            tungstenite::{Error, client::IntoClientRequest},
        };

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let ready = Arc::new(OnceLock::new());
        let _ = ready.set(json!({"proofreader": false}));
        let reject_slots = Arc::new(Semaphore::new(MAX_REJECT_TASKS));
        let (clients, mut incoming) = mpsc::channel(1);
        let service = Service {
            ready: Arc::clone(&ready),
            slot: Arc::new(Semaphore::new(1)),
            reject_slots: Arc::clone(&reject_slots),
            clients,
            shutdown: shutdown_rx.clone(),
            write: Duration::from_secs(5),
        };
        let app = Router::new()
            .route(HEALTH_PATH, get(health))
            .route(DICTATION_PATH, get(dictation))
            .with_state(service);
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        let mut server_shutdown = shutdown_rx;
        let server = tokio::spawn(
            axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    wait_shutdown(&mut server_shutdown).await;
                })
                .into_future(),
        );

        // /health rejects Origin and non-loopback or missing Host.
        assert_eq!(
            raw_http_status(
                addr,
                "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8765\r\nOrigin: http://evil.example\r\nConnection: close\r\n\r\n",
            )
            .await,
            403
        );
        assert_eq!(
            raw_http_status(
                addr,
                "GET /health HTTP/1.1\r\nHost: evil.example:8765\r\nConnection: close\r\n\r\n",
            )
            .await,
            403
        );
        assert_eq!(
            raw_http_status(addr, "GET /health HTTP/1.1\r\nConnection: close\r\n\r\n").await,
            403
        );
        for host in ["127.0.0.1:8765", "localhost:8765", "[::1]:8765"] {
            let req = format!("GET /health HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
            assert_eq!(raw_http_status(addr, &req).await, 200, "{host}");
        }

        // /v1/dictation rejects non-loopback Host.
        let mut bad_ws = format!("ws://{addr}{DICTATION_PATH}")
            .into_client_request()
            .expect("ws req");
        bad_ws
            .headers_mut()
            .insert(header::HOST, "evil.example:8765".parse().expect("host"));
        assert!(matches!(
            connect_async(bad_ws).await,
            Err(Error::Http(r)) if r.status() == 403
        ));

        // Exhausting reject_slots while busy returns 503 immediately without upgrading.
        let _held_rejects = reject_slots
            .acquire_many(MAX_REJECT_TASKS as u32)
            .await
            .expect("acquire reject permits");
        let ws_url = format!("ws://{addr}{DICTATION_PATH}");
        let _first = connect_async(&ws_url).await.expect("first connect");
        let _active = timeout(Duration::from_secs(3), incoming.recv())
            .await
            .expect("first client queued")
            .expect("client item");
        assert!(matches!(
            connect_async(&ws_url).await,
            Err(Error::Http(r)) if r.status() == 503
        ));

        let _ = shutdown_tx.send(true);
        timeout(Duration::from_secs(3), server)
            .await
            .expect("server stopped")
            .expect("server task")
            .expect("axum serve ok");
    }
}
