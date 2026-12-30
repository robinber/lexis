use std::cell::Cell;
use std::fmt;
use std::io::{self, IsTerminal};
use std::pin::pin;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use futures_util::{SinkExt, StreamExt};
use lexis_protocol::{
    CorrectionStatus, FRAME_BYTES, MAX_AUDIO_MINUTES, MAX_SERVER_EVENT_BYTES, NS_PER_SAMPLE,
};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::{Instant, sleep_until, timeout};
use tokio_tungstenite::tungstenite::{Message, protocol::WebSocketConfig};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async_with_config};

use crate::mic::{MicChild, finish_child, stop_recording};
use crate::preview::{PreviewDisplay, PreviewRenderer};
use crate::terminal::{TerminalWriter, contains_unsafe_terminal_char, terminal_columns};
use crate::{Args, WavPcm};

const WAIT: Duration = Duration::from_secs(15);
/// Wait for the result after `finish`. It must cover the server's drain limit.
const FINISH_WAIT: Duration = Duration::from_secs(60);
/// A single budget for the pending write and all unread microphone bytes.
const DRAIN_WAIT: Duration = Duration::from_millis(500);
const MAX_DRAIN_BYTES: usize = 64 * 1024;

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

    async fn recv(&mut self) -> io::Result<StopAction> {
        tokio::select! {
            biased;
            res = self.terminate.recv() => {
                res.ok_or_else(|| io::Error::other("signal stream closed"))?;
                Ok(StopAction::Terminate)
            }
            res = self.hangup.recv() => {
                res.ok_or_else(|| io::Error::other("signal stream closed"))?;
                Ok(StopAction::Terminate)
            }
            res = self.interrupt.recv() => {
                res.ok_or_else(|| io::Error::other("signal stream closed"))?;
                Ok(StopAction::Interrupt)
            }
        }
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
) -> Result<Session<'a>> {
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

pub(super) async fn dictate(args: &Args, request: &Value, wav: Option<WavPcm>) -> Result<()> {
    let mut signals = StopSignals::new()?;
    if wav.is_none() {
        MicChild::probe(WAIT, signals.recv_unit()).await?;
    }

    let mut session = tokio::select! {
        biased;
        sig = signals.recv() => {
            sig?;
            bail!("dictation interrupted");
        }
        res = open_session(&args.url, args.json, args.preview_display, request) => res?,
    };

    if let Some(mut pcm) = wav {
        tokio::select! {
            biased;
            signal = signals.recv() => {
                signal?;
                bail!("dictation interrupted");
            }
            result = session.capture(&mut pcm, None) => result?,
        }
        ensure!(pcm.limit() == 0, "WAV file truncated during replay");
    } else {
        let MicChild { mut child, audio } = MicChild::spawn(args.device)?;
        let drain = MicDrain::default();
        let result = drain
            .run(
                session.capture(audio, Some(&drain)),
                async || signals.recv().await,
                || stop_recording(&mut child),
            )
            .await;
        finish_child(result, &mut child, WAIT, signals.recv_unit()).await?;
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
        mic: Option<&MicDrain>,
    ) -> Result<()> {
        if mic.is_none() {
            self.capture_start = Instant::now();
        }
        let max_samples = u64::from(crate::MAX_SAMPLES);
        loop {
            let source = match mic {
                Some(drain) => Audio::Microphone(drain),
                None => Audio::Replay(self.capture_start, self.samples),
            };
            let frame_limit = if mic.is_none() {
                FRAME_BYTES
            } else {
                let remaining_samples = max_samples.saturating_sub(self.samples);
                let remaining_bytes =
                    usize::try_from(remaining_samples.saturating_mul(2)).unwrap_or(FRAME_BYTES);
                FRAME_BYTES.min(remaining_bytes)
            };
            let mut frame = [0; FRAME_BYTES];
            let length = read_frame(&mut audio, &mut frame[..frame_limit], source, self).await?;
            ensure!(length.is_multiple_of(2), "incomplete PCM16 sample");
            if length > 0 {
                if self.samples == 0 && mic.is_some_and(|drain| !drain.active()) {
                    self.capture_start = Instant::now();
                    self.stderr
                        .write_line(format_args!("Microphone active. Press Ctrl+C to finish."));
                }
                self.first_send.get_or_insert_with(Instant::now);
                self.send(Message::binary(frame[..length].to_vec())).await?;
                self.last_send = Some(Instant::now());
                self.samples += length as u64 / 2;
            }
            if mic.is_some() && self.samples >= max_samples {
                self.stderr.write_line(format_args!(
                    "Recording stopped at the {MAX_AUDIO_MINUTES}-minute limit."
                ));
                return Ok(());
            }
            if length < FRAME_BYTES {
                ensure!(self.samples > 0, "no audio samples received");
                return Ok(());
            }
            tokio::task::consume_budget().await;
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

/// Shared by the supervisor and the audio reader on the same task. Keeping the
/// whole capture future alive preserves a partial sample or in-flight send.
#[derive(Default)]
struct MicDrain {
    remaining: Cell<Option<usize>>,
}

impl MicDrain {
    fn active(&self) -> bool {
        self.remaining.get().is_some()
    }

    async fn run<T>(
        &self,
        capture: impl Future<Output = Result<T>>,
        mut signal: impl AsyncFnMut() -> io::Result<StopAction>,
        stop_recorder: impl FnOnce() -> Result<()>,
    ) -> Result<T> {
        let mut capture = pin!(capture);
        tokio::select! {
            biased;
            action = signal() => {
                if action? == StopAction::Terminate {
                    bail!("dictation interrupted");
                }
            }
            result = &mut capture => return result,
        }

        // Stop the producer before reading its pipe to EOF. A second signal
        // or a timeout abandons the socket, including any unfinished write.
        let deadline = Instant::now() + DRAIN_WAIT;
        stop_recorder()?;
        self.remaining.set(Some(MAX_DRAIN_BYTES));
        tokio::select! {
            biased;
            action = signal() => {
                action?;
                bail!("dictation interrupted");
            }
            () = sleep_until(deadline) => bail!("dictation interrupted while draining microphone"),
            result = &mut capture => result,
        }
    }
}

#[derive(Clone, Copy)]
enum Audio<'a> {
    Microphone(&'a MicDrain),
    Replay(Instant, u64),
}

async fn read_audio_until_full(
    audio: &mut (impl AsyncRead + Unpin),
    frame: &mut [u8],
    filled: &mut usize,
    source: Audio<'_>,
) -> Result<()> {
    while *filled < frame.len() {
        let count = audio
            .read(&mut frame[*filled..])
            .await
            .context("could not read audio")?;
        if count == 0 {
            if let Audio::Microphone(drain) = source {
                ensure!(drain.active(), "FFmpeg stopped recording unexpectedly");
                // Only a trailing byte at deliberate EOF can be discarded.
                *filled &= !1;
            }
            break;
        }
        if let Audio::Microphone(drain) = source
            && let Some(left) = drain.remaining.get()
        {
            let remaining = left
                .checked_sub(count)
                .context("microphone drain exceeded byte limit")?;
            drain.remaining.set(Some(remaining));
        }
        *filled += count;
    }
    Ok(())
}

async fn read_frame(
    audio: &mut (impl AsyncRead + Unpin),
    frame: &mut [u8],
    source: Audio<'_>,
    events: &mut impl CaptureEvents,
) -> Result<usize> {
    let mut filled = 0;
    let mut deadline = pin!(sleep_until(Instant::now() + WAIT));
    while filled < frame.len() {
        let event = tokio::select! {
            outcome = read_audio_until_full(audio, frame, &mut filled, source) => {
                outcome?;
                break;
            }
            event = events.recv() => event?,
            () = &mut deadline => bail!("timed out waiting for audio"),
        };
        tokio::select! {
            result = events.handle(event) => result?,
            () = &mut deadline => bail!("timed out writing output"),
        }
        tokio::task::consume_budget().await;
    }
    if let Audio::Replay(start, offset) = source {
        // Absolute end of this packet at the protocol sample rate, including a partial final packet.
        let due = Duration::from_nanos((offset + filled as u64 / 2) * NS_PER_SAMPLE);
        let pacing_at = start + due;
        let mut pacing = pin!(sleep_until(pacing_at));
        loop {
            let event = tokio::select! {
                () = &mut pacing => break,
                () = &mut deadline, if Instant::now() < pacing_at => bail!("timed out waiting for audio"),
                event = events.recv() => event?,
            };
            tokio::select! {
                result = events.handle(event) => result?,
                () = &mut deadline => bail!("timed out writing output"),
            }
            tokio::task::consume_budget().await;
        }
    }
    Ok(filled)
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

    fn interrupt_after(
        trigger: impl Future<Output = io::Result<()>>,
    ) -> impl AsyncFnMut() -> io::Result<StopAction> {
        let mut once = Some(trigger);
        async move || {
            if let Some(trigger) = once.take() {
                trigger.await?;
                Ok(StopAction::Interrupt)
            } else {
                std::future::pending().await
            }
        }
    }

    #[tokio::test]
    async fn read_frame_truncates_odd_byte_only_at_deliberate_eof() -> Result<()> {
        let (mut writer, mut reader) = tokio::io::duplex(5);
        writer.write_all(&[1, 2, 3, 4, 5]).await?;
        // The second write blocks until the client has read an odd prefix.
        // Interrupt before it can read the two remaining bytes.
        let signal = interrupt_after(async move { writer.write_all(&[6, 7]).await });
        let mut frame = [0; FRAME_BYTES];
        let mut events = PendingEvents;
        let drain = MicDrain::default();
        let capture = read_frame(
            &mut reader,
            &mut frame,
            Audio::Microphone(&drain),
            &mut events,
        );
        let length = drain.run(capture, signal, || Ok(())).await?;
        assert_eq!(&frame[..length], &[1, 2, 3, 4, 5, 6]);

        let mut replay_audio = &[1_u8, 2, 3][..];
        let length = read_frame(
            &mut replay_audio,
            &mut frame,
            Audio::Replay(Instant::now(), 0),
            &mut events,
        )
        .await?;
        assert_eq!(length, 3);

        let error = read_frame(
            &mut &[1_u8, 2][..],
            &mut frame,
            Audio::Microphone(&MicDrain::default()),
            &mut events,
        )
        .await
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("FFmpeg stopped recording unexpectedly")
        );
        Ok(())
    }

    #[tokio::test]
    async fn drain_budget_spans_frames_and_requires_eof() -> Result<()> {
        for size in [MAX_DRAIN_BYTES, MAX_DRAIN_BYTES + 1] {
            let drain = MicDrain::default();
            let bytes = vec![1; size];
            let mut reader = bytes.as_slice();
            let capture = async {
                let mut frame = [0; FRAME_BYTES];
                let mut received = 0;
                loop {
                    let count = read_frame(
                        &mut reader,
                        &mut frame,
                        Audio::Microphone(&drain),
                        &mut PendingEvents,
                    )
                    .await?;
                    received += count;
                    if count < FRAME_BYTES {
                        return Ok(received);
                    }
                }
            };
            let outcome = drain
                .run(capture, interrupt_after(std::future::ready(Ok(()))), || {
                    Ok(())
                })
                .await;
            if size == MAX_DRAIN_BYTES {
                assert_eq!(outcome?, size);
            } else {
                assert!(outcome.unwrap_err().to_string().contains("byte limit"));
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn a_microphone_pipe_held_open_after_stop_cannot_stall_finish() -> Result<()> {
        let drain = MicDrain::default();
        let (mut writer, mut reader) = tokio::io::duplex(16);
        writer.write_all(&[1, 2]).await?;
        let mut frame = [0; FRAME_BYTES];
        let mut events = PendingEvents;
        let capture = read_frame(
            &mut reader,
            &mut frame,
            Audio::Microphone(&drain),
            &mut events,
        );
        let signal = interrupt_after(std::future::ready(Ok(())));
        let error = timeout(
            Duration::from_secs(2),
            drain.run(capture, signal, || Ok(())),
        )
        .await?
        .unwrap_err();
        assert!(error.to_string().contains("while draining"));
        drop(writer);
        Ok(())
    }

    #[tokio::test]
    async fn interrupted_websocket_write_completes_once_or_aborts() -> Result<()> {
        use StopAction::{Interrupt, Terminate};
        use futures_util::FutureExt;
        use tokio_tungstenite::tungstenite::protocol::Role;

        for (resume, actions) in [
            (true, &[Interrupt][..]),
            (false, &[Interrupt]),
            (false, &[Interrupt, Interrupt]),
            (false, &[Interrupt, Terminate]),
            (false, &[Terminate]),
        ] {
            let (client, server) = tokio::io::duplex(16);
            let mut socket = WebSocketStream::from_raw_socket(client, Role::Client, None).await;
            let mut peer = WebSocketStream::from_raw_socket(server, Role::Server, None).await;
            let frame = Message::binary(vec![42; FRAME_BYTES]);
            let packet = frame.clone();
            let mut send = Box::pin(async move {
                socket.send(packet).await?;
                Ok(socket)
            });
            // A partial frame is already in the transport before the signal.
            assert!((&mut send).now_or_never().is_none());
            let drain = MicDrain::default();
            let mut signals = actions.iter().copied();
            let signal = async || match signals.next() {
                Some(action) => Ok(action),
                None => std::future::pending().await,
            };
            let capture = drain.run(send, signal, || Ok(()));
            if resume {
                let finish = Message::text(r#"{"op":"finish"}"#);
                let sender = async {
                    let mut socket = capture.await?;
                    socket.send(finish.clone()).await?;
                    Ok::<_, anyhow::Error>(())
                };
                let receiver = async {
                    assert_eq!(peer.next().await.context("missing audio")??, frame);
                    assert_eq!(peer.next().await.context("missing finish")??, finish);
                    Ok::<_, anyhow::Error>(())
                };
                timeout(Duration::from_secs(2), async {
                    tokio::try_join!(sender, receiver)
                })
                .await??;
            } else {
                let error = timeout(Duration::from_secs(2), capture).await?.unwrap_err();
                if actions == [Interrupt] {
                    assert!(error.to_string().contains("while draining"));
                } else {
                    assert_eq!(error.to_string(), "dictation interrupted");
                }
            }
            assert_eq!(drain.active(), actions[0] == Interrupt);
        }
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
        let stop = interrupt_after(async {
            assert_eq!(started_rx.read(&mut [0_u8; 1]).await?, 0);
            Ok(())
        });
        let mut frame = [0; FRAME_BYTES];
        let drain = MicDrain::default();
        let capture = read_frame(
            &mut audio_reader,
            &mut frame,
            Audio::Microphone(&drain),
            &mut events,
        );
        let err = timeout(Duration::from_secs(2), drain.run(capture, stop, || Ok(())))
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

        let mut frame = [0; FRAME_BYTES];
        let mut events = ReadyPreviewEvents;
        for _ in 0..20 {
            let (writer, mut reader) = tokio::io::duplex(64);
            let stop = interrupt_after(std::future::ready(Ok(())));
            let drain = MicDrain::default();
            let capture = read_frame(
                &mut reader,
                &mut frame,
                Audio::Microphone(&drain),
                &mut events,
            );
            let outcome = drain
                .run(capture, stop, || {
                    drop(writer);
                    Ok(())
                })
                .await?;
            assert_eq!(outcome, 0);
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
        let (audio_writer, mut audio_reader) = tokio::io::duplex(64);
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
        let stop = interrupt_after(async {
            assert_eq!(started_rx.read(&mut [0_u8; 1]).await?, 0);
            Ok(())
        });
        let mut frame = [0; FRAME_BYTES];
        let drain = MicDrain::default();
        let capture = read_frame(
            &mut audio_reader,
            &mut frame,
            Audio::Microphone(&drain),
            &mut events,
        );
        let outcome = timeout(
            Duration::from_secs(2),
            drain.run(capture, stop, || {
                // Release the downstream drainer right as first Ctrl+C fires.
                drop(allow_drain_tx);
                drop(audio_writer);
                Ok(())
            }),
        )
        .await??;
        assert_eq!(outcome, 0);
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
            let len = read_frame(
                &mut audio,
                &mut empty_frame,
                Audio::Replay(elapsed_start, 0),
                &mut pacing_events,
            )
            .await?;
            assert_eq!(len, 0);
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
            let len = read_frame(
                &mut audio,
                &mut frame,
                Audio::Replay(elapsed_start, 0),
                &mut replay_events,
            )
            .await?;
            assert_eq!(len, FRAME_BYTES);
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
            let len = read_frame(
                &mut audio,
                &mut frame,
                Audio::Microphone(&MicDrain::default()),
                &mut events,
            )
            .await?;
            assert_eq!(len, FRAME_BYTES);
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
