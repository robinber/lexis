use std::fmt;
use std::io::{self, IsTerminal};
use std::pin::{Pin, pin};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use futures_util::{SinkExt, StreamExt};
use lexis_protocol::{
    CorrectionStatus, FRAME_BYTES, MAX_AUDIO_MINUTES, MAX_SERVER_EVENT_BYTES, NS_PER_SAMPLE,
    OpenRequest, ServerEvent,
};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::{Instant, Sleep, sleep_until, timeout};
use tokio_tungstenite::tungstenite::{Message, protocol::WebSocketConfig};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async_with_config};

use crate::Args;
use crate::mic::{MicChild, finish_child};
use crate::preview::{PreviewDisplay, PreviewRenderer};
use crate::terminal::{TerminalWriter, contains_unsafe_terminal_char, terminal_columns};

const WAIT: Duration = Duration::from_secs(15);
/// Wait for the result after `finish`. It must cover the server's drain limit.
const FINISH_WAIT: Duration = Duration::from_secs(60);
const STOP_GRACE: Duration = Duration::from_millis(50);

#[derive(Debug)]
pub(crate) struct StdoutBrokenPipe;

impl fmt::Display for StdoutBrokenPipe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("broken pipe writing stdout")
    }
}

impl std::error::Error for StdoutBrokenPipe {}

type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct Session<'a> {
    socket: Socket,
    id: &'a Value,
    json: bool,
    captured: Option<&'a mut Vec<ServerEvent>>,
    stdout: tokio::io::Stdout,
    stderr: TerminalWriter<io::Stderr>,
    preview: PreviewRenderer,
    needs_review: bool,
    samples: u64,
    capture_start: Instant,
    first_send: Option<Instant>,
    last_send: Option<Instant>,
    first_preview: Option<Instant>,
}

fn ms(start: Instant, end: Instant) -> f64 {
    end.duration_since(start).as_secs_f64() * 1000.0
}

fn parse_final_status(raw: &str) -> Result<CorrectionStatus> {
    CorrectionStatus::parse_wire(raw)
        .with_context(|| format!("unsupported transcription status {raw:?}"))
}

fn warn_fallback(status: CorrectionStatus) -> bool {
    matches!(
        status,
        CorrectionStatus::Incomplete
            | CorrectionStatus::Unavailable
            | CorrectionStatus::ContextTooLong
            | CorrectionStatus::Invalid
            | CorrectionStatus::ProtectedValue
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopAction {
    /// SIGINT: flush buffered audio and finish the transcript, or abort if already finishing.
    Interrupt,
    /// SIGTERM/SIGHUP: abort immediately and clean up without waiting for the transcript.
    Terminate,
}

#[cfg(unix)]
struct StopSignals {
    interrupt: tokio::signal::unix::Signal,
    terminate: tokio::signal::unix::Signal,
    hangup: tokio::signal::unix::Signal,
}

#[cfg(unix)]
impl StopSignals {
    fn new() -> Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self {
            interrupt: signal(SignalKind::interrupt())
                .context("could not register SIGINT handler")?,
            terminate: signal(SignalKind::terminate())
                .context("could not register SIGTERM handler")?,
            hangup: signal(SignalKind::hangup()).context("could not register SIGHUP handler")?,
        })
    }

    async fn recv_for_capture(&mut self, replay: bool) -> io::Result<StopAction> {
        tokio::select! {
            res = self.interrupt.recv(), if !replay => {
                res.ok_or_else(|| io::Error::other("signal stream closed"))?;
                Ok(StopAction::Interrupt)
            }
            res = self.terminate.recv() => {
                res.ok_or_else(|| io::Error::other("signal stream closed"))?;
                Ok(StopAction::Terminate)
            }
            res = self.hangup.recv() => {
                res.ok_or_else(|| io::Error::other("signal stream closed"))?;
                Ok(StopAction::Terminate)
            }
        }
    }

    async fn recv(&mut self) -> io::Result<StopAction> {
        self.recv_for_capture(false).await
    }

    async fn recv_unit(&mut self) -> io::Result<()> {
        self.recv().await.map(|_| ())
    }
}

#[cfg(not(unix))]
struct StopSignals;

#[cfg(not(unix))]
impl StopSignals {
    fn new() -> Result<Self> {
        Ok(Self)
    }

    async fn recv_for_capture(&mut self, replay: bool) -> io::Result<StopAction> {
        if replay {
            std::future::pending().await
        } else {
            self.recv().await
        }
    }

    async fn recv(&mut self) -> io::Result<StopAction> {
        tokio::signal::ctrl_c()
            .await
            .map(|()| StopAction::Interrupt)
    }

    async fn recv_unit(&mut self) -> io::Result<()> {
        self.recv().await.map(|_| ())
    }
}

async fn open_session<'a>(
    url: &str,
    json: bool,
    preview_display: PreviewDisplay,
    request: &'a Value,
    captured: Option<&'a mut Vec<ServerEvent>>,
    mut mic: Option<&mut MicChild>,
) -> Result<Session<'a>> {
    if let Some(mic) = mic.as_deref_mut() {
        mic.ensure_running()?;
    }
    let config = WebSocketConfig::default()
        .max_message_size(Some(MAX_SERVER_EVENT_BYTES))
        .max_frame_size(Some(MAX_SERVER_EVENT_BYTES));
    let (socket, _) = timeout(WAIT, connect_async_with_config(url, Some(config), true))
        .await
        .context("connection timed out")?
        .context("could not connect to Lexis")?;
    let mut session = Session {
        socket,
        id: &request["id"],
        json,
        captured,
        stdout: tokio::io::stdout(),
        stderr: TerminalWriter::new(io::stderr(), io::stderr().is_terminal(), terminal_columns()),
        preview: PreviewRenderer::new(preview_display),
        needs_review: false,
        samples: 0,
        capture_start: Instant::now(),
        first_send: None,
        last_send: None,
        first_preview: None,
    };
    if let Some(mic) = mic {
        mic.ensure_running()?;
    }
    session.send(Message::text(request.to_string())).await?;
    let opened = timeout(WAIT, session.receive())
        .await
        .context("timed out opening the session")??;
    ensure!(
        opened["kind"] == "opened"
            && opened["mode"] == request["mode"]
            && opened["correction"] == request["correction"]
            && opened["dictionary_size"]
                == request["dictionary"]
                    .as_array()
                    .map(Vec::len)
                    .context("invalid dictionary")?
            && request
                .get("replacements")
                .and_then(Value::as_array)
                .is_none_or(|pairs| opened["replacement_count"] == pairs.len()),
        "session settings differ from the request"
    );
    timeout(WAIT, session.emit(&opened))
        .await
        .context("timed out writing output")??;
    Ok(session)
}

pub(super) async fn replay_events(
    url: &str,
    request: &OpenRequest,
    pcm: &[u8],
) -> Result<Vec<ServerEvent>> {
    let request_json = serde_json::to_value(request).context("could not encode open request")?;
    let mut signals = StopSignals::new()?;
    let mut events = Vec::new();
    let mut session = open_session(
        url,
        false,
        PreviewDisplay::Replace,
        &request_json,
        Some(&mut events),
        None,
    )
    .await?;
    session.capture(pcm, true, &mut signals).await?;
    session.send(Message::text(r#"{"op":"finish"}"#)).await?;
    timeout(FINISH_WAIT, session.finish(request.correction))
        .await
        .context("transcription timed out")??;
    Ok(events)
}

pub(super) async fn dictate(args: &Args, request: &Value, wav: Option<&[u8]>) -> Result<()> {
    let mut signals = StopSignals::new()?;
    // Start FFmpeg before opening the WebSocket so missing FFmpeg or an invalid
    // device fails without claiming the server's exclusive slot.
    let mut mic = if wav.is_none() {
        Some(MicChild::spawn(args.device)?)
    } else {
        None
    };

    let open_result = tokio::select! {
        biased;
        sig = signals.recv() => {
            sig?;
            Err(anyhow::anyhow!("dictation interrupted"))
        }
        res = open_session(
            &args.url,
            args.json,
            args.preview_display,
            request,
            None,
            mic.as_mut(),
        ) => res,
    };
    let mut session = match open_result {
        Ok(session) => session,
        Err(err) => {
            if let Some(mut mic) = mic.take() {
                drop(mic.audio);
                return finish_child(Err(err), &mut mic.child, WAIT, signals.recv_unit()).await;
            }
            return Err(err);
        }
    };

    match (wav, mic.take()) {
        (Some(pcm), _) => session.capture(pcm, true, &mut signals).await?,
        (None, Some(mut mic)) => {
            let result = match mic.audio.take() {
                Some(mut audio) => session.capture(&mut audio, false, &mut signals).await,
                None => Err(anyhow::anyhow!("FFmpeg output unavailable")),
            };
            // `audio` is already dropped here so FFmpeg's stdout pipe closes before cleanup.
            finish_child(result, &mut mic.child, WAIT, signals.recv_unit()).await?;
        }
        (None, None) => bail!("FFmpeg output unavailable"),
    }

    let finish = async {
        session.send(Message::text(r#"{"op":"finish"}"#)).await?;
        timeout(FINISH_WAIT, session.finish(args.correction))
            .await
            .context("transcription timed out")?
    };
    tokio::select! {
        biased;
        signal = signals.recv() => {
            signal?;
            bail!("dictation interrupted");
        }
        result = finish => result,
    }
}

impl Session<'_> {
    async fn send(&mut self, message: Message) -> Result<()> {
        timeout(WAIT, self.socket.send(message))
            .await
            .context("timed out sending a message")??;
        Ok(())
    }

    async fn recv_frame(&mut self) -> Result<Value> {
        loop {
            let frame = self.socket.next().await.context("session interrupted")??;
            let data = match frame {
                Message::Text(data) => data,
                Message::Ping(_) | Message::Pong(_) => continue,
                _ => bail!("stream interrupted before dictation finished"),
            };
            return serde_json::from_str(&data).context("invalid JSON event");
        }
    }

    async fn check_event(&mut self, event: Value) -> Result<Value> {
        if event["kind"] == "error" {
            self.emit(&event).await?;
            bail!("server error — {}", event["message"]);
        }
        ensure!(&event["id"] == self.id, "unexpected session ID");
        Ok(event)
    }

    async fn receive(&mut self) -> Result<Value> {
        let event = self.recv_frame().await?;
        self.check_event(event).await
    }

    async fn emit(&mut self, event: &Value) -> Result<()> {
        if let Some(captured) = self.captured.as_deref_mut() {
            let typed: ServerEvent =
                serde_json::from_value(event.clone()).context("invalid typed server event")?;
            captured.push(typed);
        }
        if self.json {
            write_output(&mut self.stdout, &event.to_string()).await?;
        }
        Ok(())
    }

    async fn partial(&mut self, event: &Value) -> Result<()> {
        let kind = event["kind"].as_str().context("missing event type")?;
        ensure!(
            matches!(kind, "preview" | "commit" | "review"),
            "unexpected event {kind:?}"
        );
        let text = event["text"].as_str().context("missing segment text")?;
        self.needs_review |= kind == "review";
        if kind == "preview" && !text.is_empty() {
            self.first_preview.get_or_insert_with(Instant::now);
        }
        self.emit(event).await?;
        if !self.json {
            let displayed = self.preview.update(kind, text);
            self.stderr.render_partial(kind, displayed);
        }
        Ok(())
    }

    async fn capture(
        &mut self,
        mut audio: impl AsyncRead + Unpin,
        replay: bool,
        signals: &mut StopSignals,
    ) -> Result<()> {
        if replay {
            self.capture_start = Instant::now();
        }
        let max_samples = u64::from(crate::MAX_SAMPLES);
        loop {
            let mut stop = pin!(signals.recv_for_capture(replay));
            let replay_clock = replay.then_some((self.capture_start, self.samples));
            let frame_limit = if replay {
                FRAME_BYTES
            } else {
                let remaining_samples = max_samples.saturating_sub(self.samples);
                let remaining_bytes =
                    usize::try_from(remaining_samples.saturating_mul(2)).unwrap_or(FRAME_BYTES);
                FRAME_BYTES.min(remaining_bytes)
            };
            let mut frame = [0; FRAME_BYTES];
            let (length, interrupted) = read_frame(
                &mut audio,
                &mut frame[..frame_limit],
                replay_clock,
                &mut stop,
                WAIT,
                self,
            )
            .await?;
            ensure!(length.is_multiple_of(2), "incomplete PCM16 sample");
            if length > 0 {
                if self.samples == 0 && !replay {
                    self.capture_start = Instant::now();
                    self.stderr
                        .write_line(format_args!("Microphone active. Press Ctrl+C to finish."));
                }
                self.first_send.get_or_insert_with(Instant::now);
                self.send(Message::binary(frame[..length].to_vec())).await?;
                self.last_send = Some(Instant::now());
                self.samples += length as u64 / 2;
            }
            if !replay && self.samples >= max_samples {
                self.stderr.write_line(format_args!(
                    "Recording stopped at the {MAX_AUDIO_MINUTES}-minute limit."
                ));
                return Ok(());
            }
            if interrupted || length < FRAME_BYTES {
                ensure!(self.samples > 0, "no audio samples received");
                return Ok(());
            }
        }
    }

    async fn finish(&mut self, correction_requested: bool) -> Result<()> {
        let first = self.first_send.context("missing audio")?;
        let last = self.last_send.context("missing audio")?;
        let mut raw = None;
        let mut transcript = None;
        loop {
            let mut event = self.receive().await?;
            let elapsed = ms(last, Instant::now());
            match event["kind"].as_str() {
                Some("raw") if raw.is_none() => {
                    let text = event["text"].as_str().context("missing raw transcript")?;
                    self.needs_review |= event["needs_review"]
                        .as_bool()
                        .context("missing review flag")?;
                    raw = Some((text.to_owned(), elapsed));
                }
                Some("final") if transcript.is_none() => {
                    let (original, _) = raw.as_ref().context("missing raw event")?;
                    let status = parse_final_status(
                        event["status"]
                            .as_str()
                            .context("missing transcription status")?,
                    )?;
                    let allow_change = correction_requested && status == CorrectionStatus::Ok;
                    self.needs_review |= status == CorrectionStatus::NeedsReview;
                    if !self.json && !self.needs_review && warn_fallback(status) {
                        self.stderr.write_line(format_args!(
                            "Check the transcript. The server reported {:?}.",
                            status.as_str()
                        ));
                    }
                    let text = event["text"].as_str().context("missing final transcript")?;
                    ensure!(
                        allow_change || original == text,
                        "unexpected transcript change"
                    );
                    transcript = Some((text.to_owned(), elapsed));
                }
                Some("end") => {
                    ensure!(event["status"] == "normal", "unexpected end status");
                    let (text, final_ms) = transcript.context("incomplete dictation")?;
                    ensure!(event["end"] == self.samples, "audio sample count mismatch");
                    if self.captured.is_some() {
                        self.emit(&event).await?;
                        ensure!(
                            !self.needs_review,
                            "a segment needs review before the transcript can be used"
                        );
                        return Ok(());
                    }
                    let preview = self.first_preview.map(|at| ms(first, at));
                    if !self.json {
                        ensure!(
                            !self.needs_review,
                            "a segment needs review before the transcript can be used"
                        );
                        if io::stdout().is_terminal() {
                            ensure!(
                                !contains_unsafe_terminal_char(&text),
                                "unexpected control character in the transcript"
                            );
                        }
                        self.stderr.clear_preview();
                        return write_output(&mut self.stdout, &text).await;
                    }
                    event["first_preview_ms"] = json!(preview);
                    event["preview_from_start_ms"] =
                        json!(self.first_preview.map(|at| ms(self.capture_start, at)));
                    event["raw_tail_ms"] = json!(raw.map(|(_, ms)| ms));
                    event["final_tail_ms"] = json!(final_ms);
                    self.emit(&event).await?;
                    ensure!(
                        !self.needs_review,
                        "a segment needs review before the transcript can be used"
                    );
                    return Ok(());
                }
                _ if raw.is_none() => {
                    self.partial(&event).await?;
                    continue;
                }
                _ => bail!("unexpected sequence of final events"),
            }
            self.emit(&event).await?;
        }
    }
}

trait CaptureEvents {
    async fn recv(&mut self) -> Result<Value>;
    async fn handle(&mut self, event: Value) -> Result<()>;
}

impl CaptureEvents for Session<'_> {
    async fn recv(&mut self) -> Result<Value> {
        self.recv_frame().await
    }

    async fn handle(&mut self, event: Value) -> Result<()> {
        let event = self.check_event(event).await?;
        self.partial(&event).await
    }
}

async fn read_audio_until_full(
    audio: &mut (impl AsyncRead + Unpin),
    frame: &mut [u8],
    filled: &mut usize,
    replay: bool,
) -> Result<()> {
    while *filled < frame.len() {
        let count = audio
            .read(&mut frame[*filled..])
            .await
            .context("could not read audio")?;
        if count == 0 {
            ensure!(replay, "FFmpeg stopped recording unexpectedly");
            break;
        }
        *filled += count;
    }
    Ok(())
}

async fn handle_event(
    events: &mut impl CaptureEvents,
    event: Value,
    mut deadline: Pin<&mut Sleep>,
    stop: &mut (impl Future<Output = io::Result<StopAction>> + Unpin),
) -> Result<bool> {
    let mut handle = pin!(events.handle(event));
    tokio::select! {
        biased;
        outcome = &mut handle => {
            outcome?;
            Ok(false)
        }
        () = &mut deadline => bail!("timed out writing output"),
        signal = stop => {
            if matches!(signal?, StopAction::Terminate) {
                bail!("dictation interrupted");
            }
            // Let a healthy in-flight JSON write finish cleanly on first Ctrl+C;
            // only abort if stdout stays genuinely backpressured past the grace window.
            let mut grace = pin!(sleep_until(Instant::now() + STOP_GRACE));
            tokio::select! {
                biased;
                outcome = &mut handle => {
                    outcome?;
                    Ok(true)
                }
                () = &mut deadline => bail!("timed out writing output"),
                () = &mut grace => bail!("dictation interrupted"),
            }
        }
    }
}

async fn read_frame(
    audio: &mut (impl AsyncRead + Unpin),
    frame: &mut [u8],
    replay: Option<(Instant, u64)>,
    mut stop: impl Future<Output = io::Result<StopAction>> + Unpin,
    wait: Duration,
    events: &mut impl CaptureEvents,
) -> Result<(usize, bool)> {
    let mut filled = 0;
    let mut interrupted = false;
    let mut deadline = pin!(sleep_until(Instant::now() + wait));
    enum FrameStep {
        Audio(Result<()>),
        Event(Result<Value>),
    }

    while filled < frame.len() {
        let step = tokio::select! {
            biased;
            signal = &mut stop => match signal? {
                StopAction::Interrupt => {
                    interrupted = true;
                    filled &= !1;
                    break;
                }
                StopAction::Terminate => bail!("dictation interrupted"),
            },
            () = &mut deadline => bail!("timed out waiting for audio"),
            step = async {
                tokio::select! {
                    outcome = read_audio_until_full(audio, frame, &mut filled, replay.is_some()) => {
                        FrameStep::Audio(outcome)
                    }
                    event = events.recv() => FrameStep::Event(event),
                }
            } => step,
        };
        match step {
            FrameStep::Audio(outcome) => {
                outcome?;
                break;
            }
            FrameStep::Event(event) => {
                if handle_event(events, event?, deadline.as_mut(), &mut stop).await? {
                    interrupted = true;
                    filled &= !1;
                    break;
                }
            }
        }
    }
    if let Some((start, offset)) = replay {
        // Absolute end of this packet at the protocol sample rate, including a partial final packet.
        let due = Duration::from_nanos((offset + filled as u64 / 2) * NS_PER_SAMPLE);
        let pacing_at = start + due;
        let mut pacing = pin!(sleep_until(pacing_at));
        enum PacingStep {
            Done,
            Timeout,
            Event(Result<Value>),
        }
        loop {
            let step = tokio::select! {
                biased;
                signal = &mut stop => {
                    let _ = signal?;
                    bail!("dictation interrupted");
                }
                step = async {
                    tokio::select! {
                        () = &mut pacing => PacingStep::Done,
                        () = &mut deadline, if Instant::now() < pacing_at => PacingStep::Timeout,
                        event = events.recv() => PacingStep::Event(event),
                    }
                } => step,
            };
            match step {
                PacingStep::Done => break,
                PacingStep::Timeout => bail!("timed out waiting for audio"),
                PacingStep::Event(event) => {
                    handle_event(events, event?, deadline.as_mut(), &mut stop).await?;
                }
            }
        }
    }
    Ok((filled, interrupted))
}

async fn write_output(stdout: &mut (impl AsyncWrite + Unpin), text: &str) -> Result<()> {
    let mut line = Vec::with_capacity(text.len().saturating_add(1));
    line.extend_from_slice(text.as_bytes());
    line.push(b'\n');
    let result = match stdout.write_all(&line).await {
        Ok(()) => stdout.flush().await,
        Err(error) => Err(error),
    };
    match result {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Err(StdoutBrokenPipe.into()),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn final_status_allows_only_documented_english_statuses() -> Result<()> {
        for raw in [
            "disabled",
            "ok",
            "silence",
            "needs_review",
            "incomplete",
            "unavailable",
            "context_too_long",
            "invalid",
            "protected_value",
        ] {
            let status = parse_final_status(raw)?;
            assert_eq!(status.as_str(), raw);
        }

        for unsupported in ["segment_à_revoir", "unknown_status", "", "OK"] {
            let error = parse_final_status(unsupported).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("unsupported transcription status"),
                "{error:#}"
            );
        }
        Ok(())
    }

    struct PendingEvents;

    impl CaptureEvents for PendingEvents {
        async fn recv(&mut self) -> Result<Value> {
            std::future::pending().await
        }

        async fn handle(&mut self, _event: Value) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn read_frame_truncates_odd_byte_only_when_interrupted() -> Result<()> {
        let (mut writer, mut reader) = tokio::io::duplex(64);
        writer.write_all(&[1, 2, 3, 4, 5]).await?;
        let stop = pin!(async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            Ok(StopAction::Interrupt)
        });
        let mut frame = [0; FRAME_BYTES];
        let mut events = PendingEvents;
        let (length, interrupted) =
            read_frame(&mut reader, &mut frame, None, stop, WAIT, &mut events).await?;
        assert!(interrupted);
        assert_eq!(length, 4);
        assert_eq!(&frame[..length], &[1, 2, 3, 4]);

        let mut replay_audio = &[1_u8, 2, 3][..];
        let never = pin!(std::future::pending::<io::Result<StopAction>>());
        let (length, interrupted) = read_frame(
            &mut replay_audio,
            &mut frame,
            Some((Instant::now(), 0)),
            never,
            WAIT,
            &mut events,
        )
        .await?;
        assert!(!interrupted);
        assert_eq!(length, 3);
        Ok(())
    }

    #[tokio::test]
    async fn backpressured_stdout_stays_non_blocking_and_interruptible() -> Result<()> {
        // 16-byte buffer guarantees a 64-byte write backpressures immediately on this
        // single-threaded current_thread runtime.
        let (mut reader, mut writer) = tokio::io::duplex(16);
        let payload = "x".repeat(64);

        // While write_output is pending on the full duplex, a sibling task must still run.
        let drainer_done = tokio::spawn(async move {
            let mut out = Vec::new();
            reader.read_to_end(&mut out).await.unwrap();
            out
        });
        write_output(&mut writer, &payload).await?;
        drop(writer);
        let received = drainer_done.await?;
        assert_eq!(received, format!("{payload}\n").into_bytes());

        // Broken pipe maps to StdoutBrokenPipe.
        let (broken_reader, mut broken_writer) = tokio::io::duplex(16);
        drop(broken_reader);
        let err = write_output(&mut broken_writer, "line").await.unwrap_err();
        assert!(err.downcast_ref::<StdoutBrokenPipe>().is_some(), "{err:#}");

        // During capture, a backpressured stdout write in handle() must remain interruptible.
        struct SlowStdoutEvents {
            sent: bool,
            stdout: tokio::io::DuplexStream,
            started: Option<tokio::io::DuplexStream>,
        }

        impl CaptureEvents for SlowStdoutEvents {
            async fn recv(&mut self) -> Result<Value> {
                if !self.sent {
                    self.sent = true;
                    return Ok(json!({"kind": "preview", "text": "x".repeat(128)}));
                }
                std::future::pending().await
            }

            async fn handle(&mut self, event: Value) -> Result<()> {
                let _ = self.started.take();
                write_output(&mut self.stdout, &event.to_string()).await
            }
        }

        let (_unread_reader, slow_writer) = tokio::io::duplex(16);
        let (_audio_writer, mut audio_reader) = tokio::io::duplex(64);
        let (started_tx, mut started_rx) = tokio::io::duplex(1);
        let mut events = SlowStdoutEvents {
            sent: false,
            stdout: slow_writer,
            started: Some(started_tx),
        };
        let stop = pin!(async {
            let _ = started_rx.read(&mut [0_u8; 1]).await;
            tokio::task::yield_now().await;
            Ok(StopAction::Interrupt)
        });
        let mut frame = [0; FRAME_BYTES];
        let err = timeout(
            Duration::from_secs(2),
            read_frame(&mut audio_reader, &mut frame, None, stop, WAIT, &mut events),
        )
        .await?
        .unwrap_err();
        assert!(err.to_string().contains("dictation interrupted"), "{err:#}");
        Ok(())
    }

    #[tokio::test]
    async fn read_frame_simultaneous_stop_and_event_finishes_cleanly() -> Result<()> {
        struct ReadyPreviewEvents;

        impl CaptureEvents for ReadyPreviewEvents {
            async fn recv(&mut self) -> Result<Value> {
                Ok(json!({"kind": "preview", "text": "hello"}))
            }

            async fn handle(&mut self, _event: Value) -> Result<()> {
                Ok(())
            }
        }

        let (_audio_writer, mut audio_reader) = tokio::io::duplex(64);
        let mut frame = [0; FRAME_BYTES];
        let mut events = ReadyPreviewEvents;
        for _ in 0..20 {
            let stop = pin!(std::future::ready(Ok(StopAction::Interrupt)));
            let outcome =
                read_frame(&mut audio_reader, &mut frame, None, stop, WAIT, &mut events).await?;
            assert_eq!(outcome, (0, true));
        }
        Ok(())
    }

    #[tokio::test]
    async fn read_frame_first_ctrl_c_during_healthy_stdout_write_finishes_cleanly() -> Result<()> {
        struct YieldingStdoutEvents {
            sent: bool,
            stdout: tokio::io::DuplexStream,
            started: Option<tokio::io::DuplexStream>,
        }

        impl CaptureEvents for YieldingStdoutEvents {
            async fn recv(&mut self) -> Result<Value> {
                if !self.sent {
                    self.sent = true;
                    return Ok(json!({"kind": "preview", "text": "x".repeat(64)}));
                }
                std::future::pending().await
            }

            async fn handle(&mut self, event: Value) -> Result<()> {
                let _ = self.started.take();
                write_output(&mut self.stdout, &event.to_string()).await
            }
        }

        let (mut drain_reader, slow_writer) = tokio::io::duplex(16);
        let (_audio_writer, mut audio_reader) = tokio::io::duplex(64);
        let (started_tx, mut started_rx) = tokio::io::duplex(1);
        let (allow_drain_tx, mut allow_drain_rx) = tokio::io::duplex(1);
        let drainer = tokio::spawn(async move {
            let _ = allow_drain_rx.read(&mut [0_u8; 1]).await;
            let mut out = Vec::new();
            drain_reader.read_to_end(&mut out).await.unwrap();
            out
        });

        let mut events = YieldingStdoutEvents {
            sent: false,
            stdout: slow_writer,
            started: Some(started_tx),
        };
        let stop = pin!(async {
            let _ = started_rx.read(&mut [0_u8; 1]).await;
            tokio::task::yield_now().await;
            // Release the healthy downstream drainer right as first Ctrl+C fires.
            drop(allow_drain_tx);
            Ok(StopAction::Interrupt)
        });
        let mut frame = [0; FRAME_BYTES];
        let outcome = timeout(
            Duration::from_secs(2),
            read_frame(&mut audio_reader, &mut frame, None, stop, WAIT, &mut events),
        )
        .await??;
        assert_eq!(outcome, (0, true));
        drop(events);
        let received = String::from_utf8(drainer.await?)?;
        let parsed: Value = serde_json::from_str(received.trim_end())?;
        assert_eq!(parsed["kind"], "preview");
        assert_eq!(parsed["text"], "x".repeat(64));
        Ok(())
    }

    #[tokio::test]
    async fn read_frame_replay_elapsed_pacing_drains_ready_events() -> Result<()> {
        struct ReadyUntilHandled {
            target: usize,
            handled: usize,
        }

        impl CaptureEvents for ReadyUntilHandled {
            async fn recv(&mut self) -> Result<Value> {
                if self.handled < self.target {
                    return Ok(json!({"kind": "preview", "text": "catchup"}));
                }
                std::future::pending().await
            }

            async fn handle(&mut self, _event: Value) -> Result<()> {
                self.handled += 1;
                Ok(())
            }
        }

        let elapsed_start = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);

        // Empty frame skips the audio loop and directly exercises the elapsed replay pacing loop.
        let mut pacing_events = ReadyUntilHandled {
            target: 1,
            handled: 0,
        };
        let mut empty_frame = [];
        for _ in 0..64 {
            let mut audio = &[][..];
            let never = pin!(std::future::pending::<io::Result<StopAction>>());
            let (len, interrupted) = read_frame(
                &mut audio,
                &mut empty_frame,
                Some((elapsed_start, 0)),
                never,
                WAIT,
                &mut pacing_events,
            )
            .await?;
            assert_eq!((len, interrupted), (0, false));
            if pacing_events.handled == 1 {
                break;
            }
        }
        assert_eq!(
            pacing_events.handled, 1,
            "ready replay event was starved in the elapsed pacing loop"
        );

        // Full replay frames with already-elapsed pacing also drain ready events promptly.
        let mut replay_events = ReadyUntilHandled {
            target: 1,
            handled: 0,
        };
        let mut frame = [0; FRAME_BYTES];
        for _ in 0..64 {
            let mut audio = &[0_u8; FRAME_BYTES][..];
            let never = pin!(std::future::pending::<io::Result<StopAction>>());
            let (len, interrupted) = read_frame(
                &mut audio,
                &mut frame,
                Some((elapsed_start, 0)),
                never,
                WAIT,
                &mut replay_events,
            )
            .await?;
            assert_eq!((len, interrupted), (FRAME_BYTES, false));
            if replay_events.handled == 1 {
                break;
            }
        }
        assert_eq!(
            replay_events.handled, 1,
            "ready replay event was starved when pacing had already elapsed"
        );
        Ok(())
    }

    #[tokio::test]
    async fn read_frame_mic_ready_audio_does_not_starve_ready_events() -> Result<()> {
        struct ReadyUntilHandled {
            target: usize,
            handled: usize,
        }

        impl CaptureEvents for ReadyUntilHandled {
            async fn recv(&mut self) -> Result<Value> {
                if self.handled < self.target {
                    return Ok(json!({"kind": "preview", "text": "live"}));
                }
                std::future::pending().await
            }

            async fn handle(&mut self, _event: Value) -> Result<()> {
                self.handled += 1;
                Ok(())
            }
        }

        let mut events = ReadyUntilHandled {
            target: 1,
            handled: 0,
        };
        let mut frame = [0; FRAME_BYTES];
        let mut completed_frames = 0_usize;
        for _ in 0..64 {
            let mut audio = &[0_u8; FRAME_BYTES][..];
            let never = pin!(std::future::pending::<io::Result<StopAction>>());
            let (len, interrupted) =
                read_frame(&mut audio, &mut frame, None, never, WAIT, &mut events).await?;
            assert_eq!((len, interrupted), (FRAME_BYTES, false));
            completed_frames += 1;
            if events.handled == 1 {
                break;
            }
        }
        assert!(completed_frames >= 1);
        assert_eq!(
            events.handled, 1,
            "ready event was starved while microphone audio stayed continuously ready"
        );
        Ok(())
    }
}
