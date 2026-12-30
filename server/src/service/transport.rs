//! One WebSocket owns the inference slot until the engine drops its event
//! sender. Audio and model events are bounded independently.

use std::{
    borrow::Cow,
    future::poll_fn,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Duration,
};

use axum::extract::ws::{Message, WebSocket};
use futures_util::{Sink, SinkExt, Stream, StreamExt};
use lexis_protocol::{MAX_AUDIO_MINUTES, MAX_AUDIO_SAMPLES, ServerEvent};
use tokio::{
    sync::mpsc::{self, error::TrySendError},
    time::{Instant, sleep_until, timeout, timeout_at},
};

use super::{Command, EVENT_CAPACITY, INPUT_CAPACITY, Job, StopSignal};
use crate::{
    config::Timeouts,
    progressive::PreparedSession,
    protocol::{Client, Input, Open, Stop, encode_event, reject},
};

/// Longest dictation, in bytes of PCM16.
const MAX_AUDIO_BYTES: usize = MAX_AUDIO_SAMPLES * size_of::<i16>();
const EVENT_OVERFLOW: &str = "worker event queue overflow";

pub(super) enum TransportExit {
    HttpStopped,
    WorkerStopped,
}

pub(super) async fn run(
    mut clients: mpsc::Receiver<Client>,
    jobs: mpsc::Sender<Job>,
    timeouts: Timeouts,
) -> TransportExit {
    loop {
        let (socket, _permit) = tokio::select! {
            client = clients.recv() => match client {
                Some(client) => client,
                None => return TransportExit::HttpStopped,
            },
            () = jobs.closed() => return TransportExit::WorkerStopped,
        };
        session(socket, &jobs, timeouts).await;
    }
}

async fn read_open(
    socket: &mut WebSocket,
    limit: Duration,
) -> Result<PreparedSession, Cow<'static, str>> {
    let deadline = Instant::now() + limit;
    loop {
        tokio::select! {
            biased;
            () = sleep_until(deadline) => return Err(Cow::Borrowed("expected open")),
            message = socket.recv() => match message {
                Some(Ok(Message::Text(text))) => return Open::parse(&text),
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => {
                    tokio::task::consume_budget().await;
                }
                _ => return Err(Cow::Borrowed("expected open")),
            },
        }
    }
}

async fn write(
    socket: &mut (impl Sink<Message> + Unpin),
    event: &ServerEvent,
    limit: Duration,
) -> bool {
    let Ok(message) = encode_event(event)
        .or_else(|reason| encode_event(&ServerEvent::error(event.id().map(str::to_owned), reason)))
    else {
        return false;
    };
    let send = socket.send(message);
    matches!(timeout(limit, send).await, Ok(Ok(())))
}

#[derive(Debug, PartialEq, Eq)]
enum Abort {
    Disconnect,
    Cancel,
    Reject(Cow<'static, str>),
}

impl Abort {
    const fn reject(message: &'static str) -> Self {
        Self::Reject(Cow::Borrowed(message))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Opening,
    Capture,
    Drain,
}

struct Capture {
    input: Option<mpsc::Sender<Command>>,
    stop: Arc<StopSignal>,
    timeouts: Timeouts,
    phase: Phase,
    deadline: Instant,
    remaining: usize,
    sink_dirty: bool,
    complete: bool,
}

impl Drop for Capture {
    fn drop(&mut self) {
        // Shutdown can drop the whole transport future at any await. The
        // supervisor joins the engine thread before releasing its models.
        if !self.complete {
            self.stop.cancel();
        }
    }
}

impl Capture {
    fn new(input: mpsc::Sender<Command>, stop: Arc<StopSignal>, timeouts: Timeouts) -> Self {
        Self {
            input: Some(input),
            stop,
            timeouts,
            phase: Phase::Opening,
            deadline: Instant::now() + timeouts.open(),
            remaining: MAX_AUDIO_BYTES,
            sink_dirty: false,
            complete: false,
        }
    }

    fn timeout_abort(&self) -> Abort {
        Abort::reject(match self.phase {
            Phase::Opening => "open timed out",
            Phase::Capture => "capture idle",
            Phase::Drain => "end timed out",
        })
    }

    fn drain(&mut self) {
        self.input.take();
        if self.phase != Phase::Drain {
            self.phase = Phase::Drain;
            self.deadline = Instant::now() + self.timeouts.drain();
        }
    }

    fn accept(&mut self, message: Message) -> Result<(), Abort> {
        if matches!(message, Message::Close(_)) {
            return Err(Abort::Disconnect);
        }
        // Audio may still be in flight after an engine error. Keep listening
        // for explicit cancellation without masking the original failure.
        let ended = self.input.as_ref().is_none_or(mpsc::Sender::is_closed);
        let command = match Input::parse(message) {
            Ok(Input::Stop(Stop::Cancel {})) => return Err(Abort::Cancel),
            _ if ended => return Ok(()),
            Err(message) => return Err(Abort::Reject(message)),
            Ok(Input::Control) => return Ok(()),
            _ if self.phase == Phase::Opening => return Err(Abort::reject("wait for opened")),
            Ok(Input::Stop(Stop::Finish {})) => Command::Finish,
            Ok(Input::Audio(bytes)) => {
                self.remaining = self.remaining.checked_sub(bytes.len()).ok_or_else(|| {
                    Abort::Reject(Cow::Owned(format!(
                        "audio exceeds {MAX_AUDIO_MINUTES} minutes"
                    )))
                })?;
                self.deadline = Instant::now() + self.timeouts.idle();
                Command::Audio(bytes)
            }
        };
        let tx = self.input.as_ref().ok_or(Abort::Disconnect)?;
        let finish = matches!(command, Command::Finish);
        // This is the only sender. Reserve one slot for Finish so it can
        // always follow a full audio queue. Cancellation bypasses both.
        if !finish && tx.capacity() <= 1 {
            return Err(Abort::reject("audio queue overflow"));
        }
        match tx.try_send(command) {
            Ok(()) if !finish => {}
            // A worker error may already be in the event queue.
            Ok(()) | Err(TrySendError::Closed(_)) => self.drain(),
            Err(TrySendError::Full(_)) => return Err(Abort::reject("audio queue overflow")),
        }
        Ok(())
    }

    // Poll at most one incoming frame before checking `events` so a stream of
    // ready frames (such as post-Finish audio or Pings) cannot exhaust coop
    // budget and starve worker event draining, while queued cancels still win
    // ahead of the next event.
    async fn next_event<S, E>(
        &mut self,
        socket: &mut S,
        events: &mut mpsc::Receiver<ServerEvent>,
    ) -> Result<Option<ServerEvent>, Abort>
    where
        S: Stream<Item = Result<Message, E>> + Unpin,
    {
        loop {
            if self.stop.is_cancelled() {
                return Err(Abort::reject(EVENT_OVERFLOW));
            }
            let got_frame = tokio::select! {
                biased;
                () = sleep_until(self.deadline) => return Err(self.timeout_abort()),
                message = socket.next() => {
                    let Some(Ok(message)) = message else {
                        return Err(Abort::Disconnect);
                    };
                    self.accept(message)?;
                    true
                }
                event = events.recv() => return Ok(event),
            };
            if got_frame {
                if self.stop.is_cancelled() {
                    return Err(Abort::reject(EVENT_OVERFLOW));
                }
                match events.try_recv() {
                    Ok(event) => return Ok(Some(event)),
                    Err(mpsc::error::TryRecvError::Disconnected) => return Ok(None),
                    Err(mpsc::error::TryRecvError::Empty) => {}
                }
                tokio::task::consume_budget().await;
            }
        }
    }

    // Drive a single sink step (`poll_ready` or `poll_flush`) while keeping
    // incoming control frames moving. The first iteration checks the socket
    // ahead of the sink so a queued cancel takes precedence; after one
    // non-aborting frame, the sink gets priority so incoming floods cannot
    // starve outbound writes.
    async fn drive_sink_op<S, E, F>(
        &mut self,
        socket: &mut S,
        write_deadline: Instant,
        mut op: F,
    ) -> Result<(), Abort>
    where
        S: Stream<Item = Result<Message, E>> + Unpin,
        F: FnMut(&mut Context<'_>) -> Poll<Result<(), ()>>,
    {
        enum SinkStep<M> {
            Socket(Option<M>),
            Sink(Result<(), ()>),
        }

        let mut prefer_sink = false;
        loop {
            if self.stop.is_cancelled() {
                return Err(Abort::reject(EVENT_OVERFLOW));
            }
            let step = tokio::select! {
                biased;
                () = sleep_until(self.deadline) => return Err(self.timeout_abort()),
                () = sleep_until(write_deadline) => return Err(Abort::Disconnect),
                step = poll_fn(|cx| {
                    if prefer_sink {
                        if let Poll::Ready(res) = op(cx) {
                            return Poll::Ready(SinkStep::Sink(res));
                        }
                        if let Poll::Ready(message) = Pin::new(&mut *socket).poll_next(cx) {
                            return Poll::Ready(SinkStep::Socket(message));
                        }
                    } else {
                        if let Poll::Ready(message) = Pin::new(&mut *socket).poll_next(cx) {
                            return Poll::Ready(SinkStep::Socket(message));
                        }
                        if let Poll::Ready(res) = op(cx) {
                            return Poll::Ready(SinkStep::Sink(res));
                        }
                    }
                    Poll::Pending
                }) => step,
            };
            match step {
                SinkStep::Sink(res) => {
                    res.map_err(|()| Abort::Disconnect)?;
                    return Ok(());
                }
                SinkStep::Socket(message) => {
                    let Some(Ok(message)) = message else {
                        return Err(Abort::Disconnect);
                    };
                    self.accept(message)?;
                    if prefer_sink {
                        tokio::task::consume_budget().await;
                    } else {
                        prefer_sink = true;
                    }
                }
            }
        }
    }

    async fn write_event<S, W, E>(
        &mut self,
        socket: &mut S,
        writer: &mut W,
        event: &ServerEvent,
    ) -> Result<(), Abort>
    where
        S: Stream<Item = Result<Message, E>> + Unpin,
        W: Sink<Message> + Unpin,
    {
        let message = encode_event(event).map_err(Abort::reject)?;
        let write_deadline = Instant::now() + self.timeouts.write();
        self.drive_sink_op(socket, write_deadline, |cx| {
            Pin::new(&mut *writer)
                .poll_ready(cx)
                .map(|result| result.map_err(|_| ()))
        })
        .await?;
        // Once start_send accepts a frame, an interrupted flush leaves that
        // frame buffered in the sink. Keep the sink marked tainted until
        // poll_flush succeeds so follow-up frames never flush cancelled text.
        self.sink_dirty = true;
        if Pin::new(&mut *writer).start_send(message).is_err() {
            return Err(Abort::Disconnect);
        }
        self.drive_sink_op(socket, write_deadline, |cx| {
            Pin::new(&mut *writer)
                .poll_flush(cx)
                .map(|result| result.map_err(|_| ()))
        })
        .await?;
        self.sink_dirty = false;
        Ok(())
    }

    async fn relay<S, W, E>(
        &mut self,
        socket: &mut S,
        writer: &mut W,
        id: &str,
        events: &mut mpsc::Receiver<ServerEvent>,
    ) -> Result<ServerEvent, Abort>
    where
        S: Stream<Item = Result<Message, E>> + Unpin,
        W: Sink<Message> + Unpin,
    {
        let mut terminal = None;
        loop {
            // A queued cancel or disconnect takes precedence over queued
            // text, including while final ASR or proofreading is running.
            let event = self.next_event(socket, events).await?;
            if self.stop.is_cancelled() {
                return Err(Abort::reject(EVENT_OVERFLOW));
            }
            let Some(event) = event else {
                return terminal.ok_or_else(|| Abort::reject("missing worker event"));
            };
            if event.id() != Some(id) || terminal.is_some() {
                return Err(Abort::reject("unexpected worker event"));
            }
            match (self.phase, &event) {
                (_, ServerEvent::Error { .. }) | (Phase::Drain, ServerEvent::End { .. }) => {
                    self.drain();
                    terminal = Some(event);
                    continue;
                }
                (Phase::Opening, ServerEvent::Opened { .. })
                | (
                    Phase::Capture | Phase::Drain,
                    ServerEvent::Preview { .. }
                    | ServerEvent::Commit { .. }
                    | ServerEvent::Review { .. },
                )
                | (Phase::Drain, ServerEvent::Raw { .. } | ServerEvent::Final { .. }) => {}
                _ => return Err(Abort::reject("unexpected worker event")),
            }
            // Keep reading control frames even when the peer is slow to read.
            self.write_event(socket, writer, &event).await?;
            if self.phase == Phase::Opening {
                self.phase = Phase::Capture;
                self.deadline = Instant::now() + self.timeouts.idle();
            }
        }
    }
}

async fn drive_session<S, W, E>(
    mut reader: S,
    mut writer: W,
    id: String,
    tx: mpsc::Sender<Command>,
    stop: Arc<StopSignal>,
    mut rx: mpsc::Receiver<ServerEvent>,
    timeouts: Timeouts,
) where
    S: Stream<Item = Result<Message, E>> + Unpin,
    W: Sink<Message> + Unpin,
{
    let limit = timeouts.write();
    let mut capture = Capture::new(tx, stop, timeouts);
    match capture.relay(&mut reader, &mut writer, &id, &mut rx).await {
        Ok(terminal) => {
            capture.complete = true;
            write(&mut writer, &terminal, limit).await;
        }
        Err(reason) => {
            capture.stop.cancel();
            capture.drain();
            // Never drop or close this receiver to simulate cleanup. Only
            // the owner dropping its last sender proves the session ended.
            let mut cleanup = std::pin::pin!(async { while rx.recv().await.is_some() {} });
            let message = match reason {
                Abort::Cancel => {
                    if timeout_at(capture.deadline, &mut cleanup).await.is_ok() {
                        capture.complete = true;
                        if !capture.sink_dirty {
                            write(&mut writer, &ServerEvent::cancelled_end(id), limit).await;
                        }
                        return;
                    }
                    Some(Cow::Borrowed("end timed out"))
                }
                Abort::Reject(message) => Some(message),
                Abort::Disconnect => None,
            };
            if let Some(message) = message
                && !capture.sink_dirty
            {
                write(&mut writer, &ServerEvent::error(Some(id), message), limit).await;
            }
            cleanup.await;
            capture.complete = true;
        }
    }
}

async fn session(mut socket: WebSocket, jobs: &mpsc::Sender<Job>, timeouts: Timeouts) {
    let open = match read_open(&mut socket, timeouts.first_message()).await {
        Ok(open) => open,
        Err(message) => {
            reject(&mut socket, None, &message, timeouts.write()).await;
            return;
        }
    };
    let id = open.id.clone();
    let stop = Arc::new(StopSignal::default());
    let (tx, input) = mpsc::channel(INPUT_CAPACITY + 1);
    let (events, rx) = mpsc::channel(EVENT_CAPACITY);
    let job = Job {
        open,
        input,
        events,
        stop: Arc::clone(&stop),
    };
    if let Err(error) = jobs.try_send(job) {
        let message = match error {
            TrySendError::Closed(_) => "worker offline",
            TrySendError::Full(_) => "worker busy",
        };
        reject(&mut socket, Some(&id), message, timeouts.write()).await;
        return;
    }
    let (writer, reader) = socket.split();
    drive_session(reader, writer, id, tx, stop, rx, timeouts).await;
}

#[cfg(test)]
mod tests {
    use super::*;
    use lexis_protocol::{CorrectionStatus, MAX_SERVER_EVENT_BYTES, TranscriptionMode};
    use serde_json::Value;

    fn opened_event(id: &str) -> ServerEvent {
        ServerEvent::Opened {
            id: id.to_owned(),
            dictionary_size: 0,
            profile_terms_added: 0,
            replacement_count: None,
            mode: TranscriptionMode::Clean,
            correction: false,
            correction_ready: false,
        }
    }

    fn preview_event(id: &str, text: &str) -> ServerEvent {
        ServerEvent::Preview {
            id: id.to_owned(),
            start: 0,
            end: 0,
            text: text.to_owned(),
            reason: String::new(),
            status: "normal".to_owned(),
        }
    }

    fn recording() -> (Capture, mpsc::Receiver<Command>) {
        let (tx, rx) = mpsc::channel(INPUT_CAPACITY + 1);
        let mut capture = Capture::new(tx, Arc::default(), Timeouts::default());
        capture.phase = Phase::Capture;
        (capture, rx)
    }

    #[tokio::test(start_paused = true)]
    async fn a_stalled_client_cannot_hold_an_outbound_write_forever() {
        let mut stalled = futures_util::sink::unfold((), |(), _: Message| {
            std::future::pending::<Result<(), ()>>()
        });
        let started = Instant::now();
        let limit = Timeouts::default().write();
        assert!(!write(&mut stalled, &preview_event("s1", ""), limit).await);
        assert_eq!(started.elapsed(), limit);
    }

    #[tokio::test]
    async fn oversized_terminal_event_sends_only_a_redacted_error() -> anyhow::Result<()> {
        let mut replies = Vec::new();
        let event = ServerEvent::error(Some("s1".into()), "x".repeat(MAX_SERVER_EVENT_BYTES));
        let mut sink = futures_util::sink::unfold(&mut replies, |replies, message: Message| {
            replies.push(message);
            std::future::ready(Ok::<_, ()>(replies))
        });
        assert!(write(&mut sink, &event, Timeouts::default().write()).await);
        assert_eq!(replies.len(), 1);
        let reply = replies[0].to_text()?;
        assert!(reply.len() <= MAX_SERVER_EVENT_BYTES);
        assert_eq!(
            serde_json::from_str::<ServerEvent>(reply)?,
            ServerEvent::error(Some("s1".into()), "server event too large")
        );
        Ok(())
    }

    #[test]
    fn audio_budget_counts_bytes_and_accepts_exactly_thirty_minutes() {
        let (mut capture, mut rx) = recording();
        let second = Message::Binary(vec![0; 32_000].into());
        for _ in 0..1800 {
            assert_eq!(capture.accept(second.clone()), Ok(()));
            assert!(matches!(rx.try_recv(), Ok(Command::Audio(_))));
        }
        assert_eq!(
            capture.accept(Message::Binary(vec![0; 2].into())),
            Err(Abort::Reject(Cow::Owned(format!(
                "audio exceeds {MAX_AUDIO_MINUTES} minutes"
            ))))
        );
    }

    #[test]
    fn finish_has_reserved_capacity_and_late_audio_cannot_mask_an_engine_error() {
        let audio = Message::Binary(vec![0; 2].into());
        let finish = Message::Text(r#"{"op":"finish"}"#.into());
        let cancel = Message::Text(r#"{"op":"cancel"}"#.into());
        let (mut capture, mut rx) = recording();
        for _ in 0..INPUT_CAPACITY {
            assert_eq!(capture.accept(audio.clone()), Ok(()));
        }
        assert_eq!(capture.accept(finish), Ok(()));
        for _ in 0..INPUT_CAPACITY {
            assert!(matches!(rx.try_recv(), Ok(Command::Audio(_))));
        }
        assert!(matches!(rx.try_recv(), Ok(Command::Finish)));
        assert!(rx.is_closed());
        assert_eq!(capture.accept(cancel.clone()), Err(Abort::Cancel));

        let (mut failed, rx) = recording();
        drop(rx);
        assert_eq!(failed.accept(audio), Ok(()));
        assert_eq!(failed.accept(cancel), Err(Abort::Cancel));
    }

    // Mimics tokio-tungstenite's out_buffer: start_send buffers a frame, and
    // any subsequent poll_ready/poll_flush flushes the buffered frame first.
    struct BackpressuredSink {
        block_on_send_index: usize,
        block_in_ready: bool,
        sends_seen: usize,
        pending: Option<Message>,
        flushed: Arc<std::sync::Mutex<Vec<Value>>>,
        blocked: Option<tokio::sync::oneshot::Sender<()>>,
        release_once: bool,
    }

    impl BackpressuredSink {
        fn flush_pending(&mut self) {
            if let Some(Message::Text(text)) = self.pending.take() {
                let parsed: Value = serde_json::from_str(&text).expect("valid event json");
                self.flushed.lock().expect("flushed lock").push(parsed);
            }
        }
    }

    impl Sink<Message> for BackpressuredSink {
        type Error = ();

        fn poll_ready(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            if self.block_in_ready
                && self.sends_seen == self.block_on_send_index
                && !self.release_once
            {
                self.release_once = true;
                if let Some(tx) = self.blocked.take() {
                    let _ = tx.send(());
                }
                return Poll::Pending;
            }
            // Mirrors tungstenite: a follow-up send flushes any buffered frame first.
            self.flush_pending();
            Poll::Ready(Ok(()))
        }

        fn start_send(mut self: Pin<&mut Self>, item: Message) -> Result<(), Self::Error> {
            self.sends_seen += 1;
            self.pending = Some(item);
            Ok(())
        }

        fn poll_flush(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            if !self.block_in_ready
                && self.sends_seen == self.block_on_send_index
                && !self.release_once
            {
                self.release_once = true;
                if let Some(tx) = self.blocked.take() {
                    let _ = tx.send(());
                }
                return Poll::Pending;
            }
            self.flush_pending();
            Poll::Ready(Ok(()))
        }

        fn poll_close(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            self.poll_flush(cx)
        }
    }

    struct ChannelStream(mpsc::Receiver<Result<Message, ()>>);

    impl Stream for ChannelStream {
        type Item = Result<Message, ()>;

        fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.0.poll_recv(cx)
        }
    }

    #[tokio::test]
    async fn cancelling_mid_flush_never_leaks_buffered_text_ahead_of_end() {
        for (block_on_send_index, trigger_msg, expected_kinds) in [
            // Mid-flush cancel while `preview` (2nd send) is buffered in the sink:
            // sink is tainted, so neither `preview` nor a follow-up `end` is flushed.
            (
                2,
                Message::Text(r#"{"op":"cancel"}"#.into()),
                vec!["opened"],
            ),
            // Mid-flush rejection while `opened` (1st send) is buffered in the sink:
            // sink is tainted, so `opened` is never leaked ahead of an error.
            (1, Message::Binary(vec![1; 4].into()), vec![]),
        ] {
            let (in_tx, in_rx) = mpsc::channel(4);
            let (cmd_tx, _cmd_rx) = mpsc::channel(INPUT_CAPACITY + 1);
            let (ev_tx, ev_rx) = mpsc::channel(EVENT_CAPACITY);
            let stop = Arc::new(StopSignal::default());
            let (blocked_tx, blocked_rx) = tokio::sync::oneshot::channel();
            let flushed = Arc::new(std::sync::Mutex::new(Vec::new()));
            let sink = BackpressuredSink {
                block_on_send_index,
                block_in_ready: false,
                sends_seen: 0,
                pending: None,
                flushed: Arc::clone(&flushed),
                blocked: Some(blocked_tx),
                release_once: false,
            };
            ev_tx.send(opened_event("s1")).await.expect("send opened");
            if block_on_send_index == 2 {
                ev_tx
                    .send(preview_event("s1", "secret draft"))
                    .await
                    .expect("send preview");
            }
            let stop_worker = Arc::clone(&stop);
            let worker = tokio::spawn(async move {
                // Keep ev_tx alive until cancellation is signalled, then drop it
                // to prove cleanup completes.
                while !stop_worker.is_cancelled() {
                    tokio::task::yield_now().await;
                }
                drop(ev_tx);
            });
            let client = tokio::spawn(async move {
                blocked_rx.await.expect("sink entered mid-flush pending");
                in_tx.send(Ok(trigger_msg)).await.expect("send trigger");
            });
            drive_session(
                ChannelStream(in_rx),
                sink,
                "s1".into(),
                cmd_tx,
                Arc::clone(&stop),
                ev_rx,
                Timeouts::default(),
            )
            .await;
            client.await.expect("client task");
            worker.await.expect("worker task");
            assert!(stop.is_cancelled());
            let recorded = flushed.lock().expect("flushed lock");
            let kinds: Vec<_> = recorded.iter().filter_map(|v| v["kind"].as_str()).collect();
            assert_eq!(kinds, expected_kinds, "flushed frames: {recorded:?}");
        }
    }

    #[tokio::test]
    async fn cancelling_before_start_send_still_delivers_cancelled_end() {
        let (in_tx, in_rx) = mpsc::channel(4);
        let (cmd_tx, _cmd_rx) = mpsc::channel(INPUT_CAPACITY + 1);
        let (ev_tx, ev_rx) = mpsc::channel(EVENT_CAPACITY);
        let stop = Arc::new(StopSignal::default());
        let (blocked_tx, blocked_rx) = tokio::sync::oneshot::channel();
        let flushed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = BackpressuredSink {
            // Block poll_ready right after `opened` completes (before `preview` start_send).
            block_on_send_index: 1,
            block_in_ready: true,
            sends_seen: 0,
            pending: None,
            flushed: Arc::clone(&flushed),
            blocked: Some(blocked_tx),
            release_once: false,
        };
        ev_tx.send(opened_event("s1")).await.expect("send opened");
        ev_tx
            .send(preview_event("s1", "never sent"))
            .await
            .expect("send preview");
        let stop_worker = Arc::clone(&stop);
        let worker = tokio::spawn(async move {
            while !stop_worker.is_cancelled() {
                tokio::task::yield_now().await;
            }
            drop(ev_tx);
        });
        let client = tokio::spawn(async move {
            blocked_rx.await.expect("sink entered poll_ready pending");
            in_tx
                .send(Ok(Message::Text(r#"{"op":"cancel"}"#.into())))
                .await
                .expect("send cancel");
        });
        drive_session(
            ChannelStream(in_rx),
            sink,
            "s1".into(),
            cmd_tx,
            Arc::clone(&stop),
            ev_rx,
            Timeouts::default(),
        )
        .await;
        client.await.expect("client task");
        worker.await.expect("worker task");
        assert!(stop.is_cancelled());
        let recorded = flushed.lock().expect("flushed lock");
        let kinds: Vec<_> = recorded.iter().filter_map(|v| v["kind"].as_str()).collect();
        assert_eq!(kinds, ["opened", "end"], "flushed frames: {recorded:?}");
        assert_eq!(recorded[1]["status"], "cancelled");
    }

    #[tokio::test]
    async fn always_ready_incoming_frame_flood_never_starves_outbound_events() {
        // An infinite stream that yields `Finish` once and then continuously
        // returns ready post-Finish audio frames without ever yielding Pending.
        // With the old looping `until_abort` + `consume_budget()`, this would
        // exhaust all 128 budget units every poll and livelock outbound events.
        struct FloodStream {
            sent_finish: bool,
            frames_read: usize,
        }

        impl Stream for FloodStream {
            type Item = Result<Message, ()>;

            fn poll_next(
                mut self: Pin<&mut Self>,
                _cx: &mut Context<'_>,
            ) -> Poll<Option<Self::Item>> {
                self.frames_read += 1;
                if !self.sent_finish {
                    self.sent_finish = true;
                    Poll::Ready(Some(Ok(Message::Text(r#"{"op":"finish"}"#.into()))))
                } else {
                    Poll::Ready(Some(Ok(Message::Binary(vec![1; 64].into()))))
                }
            }
        }

        let (cmd_tx, mut cmd_rx) = mpsc::channel(INPUT_CAPACITY + 1);
        let (ev_tx, ev_rx) = mpsc::channel(EVENT_CAPACITY);
        let stop = Arc::new(StopSignal::default());
        let flushed = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = BackpressuredSink {
            block_on_send_index: usize::MAX,
            block_in_ready: false,
            sends_seen: 0,
            pending: None,
            flushed: Arc::clone(&flushed),
            blocked: None,
            release_once: false,
        };
        let worker = tokio::spawn(async move {
            ev_tx.send(opened_event("s1")).await.expect("send opened");
            assert!(matches!(cmd_rx.recv().await, Some(Command::Finish)));
            for ev in [
                ServerEvent::Commit {
                    id: "s1".into(),
                    start: 0,
                    end: 0,
                    text: "hi".into(),
                    reason: String::new(),
                    status: "normal".into(),
                },
                ServerEvent::Raw {
                    id: "s1".into(),
                    text: "hi".into(),
                    needs_review: false,
                },
                ServerEvent::Final {
                    id: "s1".into(),
                    text: "Hi.".into(),
                    status: CorrectionStatus::Ok,
                    correction_ms: 0.0,
                    early_jobs: 0,
                    prefix_attempts: None,
                    prefix_reused: None,
                    prefix_rejected: None,
                    protected_fallback_blocks: None,
                },
                ServerEvent::End {
                    id: "s1".into(),
                    start: Some(0),
                    end: Some(0),
                    text: Some(String::new()),
                    reason: Some(String::new()),
                    status: "normal".into(),
                },
            ] {
                ev_tx.send(ev).await.expect("send event");
            }
        });
        // Start with Ping-only flood until `opened` completes, then switch to
        // Finish + infinite post-Finish binary flood.
        struct OpenedThenFlood {
            opened_seen: Arc<std::sync::Mutex<Vec<Value>>>,
            inner: FloodStream,
        }
        impl Stream for OpenedThenFlood {
            type Item = Result<Message, ()>;

            fn poll_next(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
            ) -> Poll<Option<Self::Item>> {
                let opened = !self.opened_seen.lock().expect("lock").is_empty();
                if !opened {
                    Poll::Ready(Some(Ok(Message::Ping(Default::default()))))
                } else {
                    Pin::new(&mut self.inner).poll_next(cx)
                }
            }
        }

        let stream = OpenedThenFlood {
            opened_seen: Arc::clone(&flushed),
            inner: FloodStream {
                sent_finish: false,
                frames_read: 0,
            },
        };
        timeout(
            Duration::from_secs(3),
            drive_session(
                stream,
                sink,
                "s1".into(),
                cmd_tx,
                Arc::clone(&stop),
                ev_rx,
                Timeouts::default(),
            ),
        )
        .await
        .expect("always-ready incoming frames starved outbound events");
        worker.await.expect("worker task");
        assert!(!stop.is_cancelled());
        let recorded = flushed.lock().expect("flushed lock");
        let kinds: Vec<_> = recorded.iter().filter_map(|v| v["kind"].as_str()).collect();
        assert_eq!(kinds, ["opened", "commit", "raw", "final", "end"]);
    }
}
