//! HTTP routing and WebSocket input validation for the native service.

use std::{
    fmt, io,
    marker::PhantomData,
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
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{MapAccess, Visitor, value::MapAccessDeserializer},
};
use serde_json::{Value, json};
use tokio::{
    net::TcpListener,
    sync::{OwnedSemaphorePermit, Semaphore, mpsc, watch},
    time::timeout,
};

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
    clients: mpsc::Sender<Client>,
    shutdown: watch::Receiver<bool>,
}

async fn health(State(service): State<Service>) -> Response {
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
    // This unauthenticated loopback endpoint serves native clients only.
    if headers.contains_key(header::ORIGIN) {
        return StatusCode::FORBIDDEN.into_response();
    }
    if *service.shutdown.borrow() {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    ws.max_message_size(MAX_FRAME)
        .max_frame_size(MAX_FRAME)
        .write_buffer_size(0)
        .on_upgrade(move |mut socket| async move {
            let mut shutdown = service.shutdown.clone();
            tokio::select! {
                biased;
                () = wait_shutdown(&mut shutdown) => {}
                () = async {
                    if service.ready.get().is_none() {
                        reject(&mut socket, None, "worker loading").await;
                    } else if let Ok(permit) = service.slot.try_acquire_owned() {
                        if let Err(mut err) = service.clients.send((socket, permit)).await {
                            reject(&mut err.0.0, None, "worker offline").await;
                        }
                    } else {
                        reject(&mut socket, None, "worker busy").await;
                    }
                } => {}
            }
        })
}

pub(super) async fn reject(socket: &mut WebSocket, id: Option<&str>, message: &str) {
    let event = json!({"kind":"error", "id":id, "message":message});
    let send = socket.send(Message::Text(event.to_string().into()));
    // A disconnected client has no further error channel.
    if timeout(Duration::from_secs(5), send).await.is_err() {
        log_stderr(format_args!("client write timed out"));
    }
}

pub(super) fn router(
    ready: Arc<OnceLock<Value>>,
    shutdown: watch::Receiver<bool>,
) -> (Router, mpsc::Receiver<Client>) {
    let (clients, incoming) = mpsc::channel(1);
    let service = Service {
        ready,
        slot: Arc::new(Semaphore::new(1)),
        clients,
        shutdown,
    };
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/dictation", get(dictation))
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

const MAX_FRAME: usize = 64 * 1024;
const MAX_AUDIO: usize = 32 * 1024;

fn first_delay() -> u16 {
    crate::streaming::DEFAULT_FIRST_PREVIEW_MS as u16
}

fn interval() -> u16 {
    crate::streaming::DEFAULT_PREVIEW_MS as u16
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Operation {
    Open,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Open {
    op: Operation,
    pub(super) id: String,
    #[serde(default)]
    profile: crate::prompts::WritingProfile,
    #[serde(default)]
    mode: crate::prompts::TranscriptionMode,
    #[serde(default)]
    correction: bool,
    #[serde(default)]
    dictionary: Vec<String>,
    #[serde(default = "first_delay")]
    first_preview_ms: u16,
    #[serde(default = "interval")]
    preview_ms: u16,
}

fn valid_text(text: &str, max_bytes: usize) -> bool {
    !text.trim().is_empty() && text.len() <= max_bytes && !text.contains(char::is_control)
}

// Serde also accepts positional arrays for named structs. Require a JSON
// object while retaining derived unknown-field and duplicate-field checks.
fn object<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    struct Object<T>(PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for Object<T> {
        type Value = T;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a JSON object")
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }

    deserializer.deserialize_map(Object(PhantomData))
}

#[derive(Deserialize)]
struct OpenObject(#[serde(deserialize_with = "object")] Open);

impl Open {
    pub(super) fn into_config(self) -> crate::progressive::SessionConfig {
        crate::progressive::SessionConfig {
            id: self.id,
            profile: self.profile,
            mode: self.mode,
            correction: self.correction,
            dictionary: self.dictionary,
            preview_ms: u32::from(self.preview_ms),
            first_preview_ms: Some(u32::from(self.first_preview_ms)),
        }
    }

    pub(super) fn parse(text: &str) -> Result<Self, &'static str> {
        let OpenObject(request) = serde_json::from_str(text).map_err(|_| "invalid open request")?;
        if !valid_text(&request.id, 128) {
            return Err("invalid session id");
        }
        if request.dictionary.len() > 512 || request.dictionary.iter().any(|t| !valid_text(t, 256))
        {
            return Err("invalid dictionary");
        }
        if request.first_preview_ms < 20 || request.preview_ms < 20 {
            return Err("preview intervals must be at least 20 ms");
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
    pub(super) fn parse(msg: Message) -> Result<Self, &'static str> {
        match msg {
            Message::Text(json) => serde_json::from_str(&json)
                .map(Self::Stop)
                .map_err(|_| "expected finish or cancel"),
            Message::Binary(bytes)
                if !bytes.is_empty()
                    && bytes.len() <= MAX_AUDIO
                    && bytes.len().is_multiple_of(2) =>
            {
                Ok(Self::Audio(bytes))
            }
            Message::Binary(_) => Err("expected 2 to 32768 bytes of PCM16 in whole samples"),
            Message::Ping(_) | Message::Pong(_) => Ok(Self::Control),
            Message::Close(_) => Ok(Self::Stop(Stop::Cancel {})),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_and_direct_session_cadence_agree() -> Result<(), &'static str> {
        let wire = Open::parse(r#"{"op":"open","id":"a"}"#)?.into_config();
        let direct = crate::progressive::SessionConfig::new("a");
        assert_eq!(wire.first_preview_ms, Some(240));
        assert_eq!(wire.first_preview_ms, direct.first_preview_ms);
        assert_eq!(wire.preview_ms, 480);
        assert_eq!(wire.preview_ms, direct.preview_ms);
        Ok(())
    }

    #[test]
    fn only_a_valid_open_enters_the_worker() {
        for data in [
            json!({"op":"open","id":"a","dictionary":[""]}),
            json!({"op":"open","id":"a","dictionary":["a\nb"]}),
            json!({"op":"open","id":"a","dictionary":vec!["x"; 513]}),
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
            clients,
            shutdown: shutdown_rx.clone(),
        };
        let app = Router::new()
            .route("/health", get(health))
            .route("/v1/dictation", get(dictation))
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
}
