//! Exercise the real CLI against a loopback WebSocket, without a GPU or a microphone.
#![cfg(test)]

use std::fs;
use std::path::Path;
use std::process::{Output, Stdio};
use std::time::Duration;

use anyhow::{Context, Result};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::process::Command;
use tokio::time::timeout;
use tokio_tungstenite::{accept_async, tungstenite::Message};

mod support;

const CLI: &str = env!("CARGO_BIN_EXE_lexis-cli");

struct TempDirGuard(std::path::PathBuf);

impl TempDirGuard {
    fn create(label: &str) -> Result<Self> {
        let path = std::env::temp_dir().join(format!("lexis-cli-{}-{label}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Case {
    Replay,
    BrokenStdout,
    ResetAfterUpgrade,
    PreviewInterval(u16),
    PreviewDisplayReplace,
    PreviewDisplayDeferOne,
    PreviewDisplayDeferOneJson,
    ChangedDisabled,
    UnexpectedCorrection,
    Corrected,
    ChangedFallback,
    NeedsReview,
    FinalNeedsReview,
    MissingStatus,
    NonStringStatus,
    UnsupportedLegacyStatus,
    UnsupportedLegacyStatusJson,
    UnsupportedUnknownStatus,
    UnsupportedUnknownStatusJson,
    MissingEndStatus,
    CancelledEnd,
    CancelledEndWithCount,
    CancelledEndWithCountJson,
    UnknownEndStatus,
    NullEndStatus,
    WrongEnd,
    WrongSession,
    Busy,
    #[cfg(unix)]
    Microphone,
    #[cfg(unix)]
    MicOddByteCtrlC,
    #[cfg(unix)]
    MicEof,
    #[cfg(unix)]
    MicDisconnect,
    #[cfg(unix)]
    SecondCtrlCFinish,
}

fn wav(path: &Path, rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for _ in 0..321 {
        writer.write_sample(0x1234_i16)?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(unix)]
fn install_ffmpeg(dir: &Path, capture: &str) -> Result<()> {
    // The executable probe must succeed without touching the capture device.
    support::write_executable(
        &dir.join("ffmpeg"),
        &format!(
            "#!/bin/sh\nif [ \"$1\" = -version ]; then : > \"$0.probed\"; exit 0; fi\necho $$ > \"$0.pid\"\n{capture}\n"
        ),
    )?;
    Ok(())
}

#[cfg(unix)]
fn fake_mic(dir: &Path, command: &mut Command, bytes: usize) -> Result<()> {
    // Captured bytes followed by a blocked capture. No real device is opened.
    install_ffmpeg(
        dir,
        &format!("/bin/dd if=/dev/zero bs={bytes} count=1 2>/dev/null\nexec /bin/sleep 15"),
    )?;
    command.env("PATH", dir).args(["--mic", "--device", "2"]);
    Ok(())
}

async fn exchange(case: Case, dir: &Path) -> Result<Output> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let mut command = Command::new(CLI);
    command
        .arg("--url")
        .arg(format!("ws://{}/v1/dictation", listener.local_addr()?))
        .arg("--dictionary")
        .arg(dir.join("terms"))
        .args(["--term", "/doc", "--term", "Tokyo"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    fs::write(dir.join("terms"), "\u{feff} Tokio \r\n\nAPI REST\n")?;
    match case {
        #[cfg(unix)]
        Case::Microphone | Case::MicDisconnect | Case::SecondCtrlCFinish => {
            fake_mic(dir, &mut command, 640)?;
        }
        #[cfg(unix)]
        Case::MicOddByteCtrlC => fake_mic(dir, &mut command, 645)?,
        #[cfg(unix)]
        Case::MicEof => {
            install_ffmpeg(dir, "exec /bin/dd if=/dev/zero bs=640 count=1 2>/dev/null")?;
            command.env("PATH", dir).arg("--mic");
        }
        _ => {
            wav(&dir.join("speech"), 16_000)?;
            command.arg("--wav").arg(dir.join("speech"));
        }
    }
    if matches!(
        case,
        Case::Replay
            | Case::PreviewDisplayDeferOneJson
            | Case::UnsupportedLegacyStatusJson
            | Case::UnsupportedUnknownStatusJson
            | Case::CancelledEndWithCountJson
    ) {
        command.arg("--json");
    }
    if let Case::PreviewInterval(ms) = case {
        command.arg("--preview-ms").arg(ms.to_string());
    }
    match case {
        Case::PreviewDisplayReplace => {
            command.args(["--preview-display", "replace"]);
        }
        Case::PreviewDisplayDeferOne | Case::PreviewDisplayDeferOneJson => {
            command.args(["--preview-display", "defer-one"]);
        }
        _ => {}
    }
    let correct = matches!(case, Case::Corrected | Case::ChangedFallback);
    if correct {
        command.arg("--correction");
    }
    let mut child = support::spawn(&mut command)?;
    if case == Case::BrokenStdout {
        drop(child.stdout.take());
    }
    #[cfg(unix)]
    let pid = child.id().context("no pid")?;
    let server = async {
        let tcp = listener.accept().await?.0;
        let ws = accept_async(tcp).await?;
        if case == Case::ResetAfterUpgrade {
            drop(ws);
            return Ok(());
        }
        let mut ws = ws;
        let open: Value = serde_json::from_str(ws.next().await.context("open")??.to_text()?)?;
        let id = &open["id"];
        let keys = if matches!(case, Case::PreviewInterval(_)) {
            7
        } else {
            6
        };
        assert_eq!(open.as_object().map(serde_json::Map::len), Some(keys));
        assert!(open.get("preview_display").is_none());
        assert_eq!(open["op"], "open");
        assert_eq!(
            open["dictionary"],
            json!(["Tokio", "API REST", "/doc", "Tokyo"])
        );
        assert_eq!(open["profile"], "codex");
        // The server's cadence applies to anything the client leaves out.
        assert!(open.get("first_preview_ms").is_none());
        match case {
            Case::PreviewInterval(ms) => assert_eq!(open["preview_ms"], ms),
            _ => assert!(open.get("preview_ms").is_none()),
        }
        if case == Case::Busy {
            ws.send(Message::text(r#"{"kind":"error","message":"worker busy"}"#))
                .await?;
            return Ok::<(), anyhow::Error>(());
        }
        assert_eq!(open["mode"], "clean");
        assert_eq!(open["correction"], correct);
        let opened_id = if case == Case::WrongSession {
            json!("other")
        } else {
            id.clone()
        };
        ws.send(Message::text(
            json!({
                "kind":"opened","id":opened_id,"mode":"clean","correction":correct,"dictionary_size":4
            })
            .to_string(),
        ))
        .await?;
        if case == Case::WrongSession {
            return Ok(());
        }
        let first = ws.next().await.context("audio")??;
        #[cfg(unix)]
        if case == Case::MicEof {
            assert_eq!(first, Message::binary(vec![0; 640]));
            assert!(!matches!(ws.next().await, Some(Ok(Message::Text(_)))));
            return Ok(());
        }
        #[cfg(unix)]
        if case == Case::MicDisconnect {
            ws.close(None).await?;
            return Ok(());
        }
        let preview_text = if matches!(
            case,
            Case::PreviewDisplayDeferOne | Case::PreviewDisplayDeferOneJson
        ) {
            "API REST"
        } else {
            "API"
        };
        ws.send(Message::text(
            json!({"kind":"preview","id":id,"text":preview_text}).to_string(),
        ))
        .await?;
        let samples = match case {
            #[cfg(unix)]
            Case::Microphone | Case::MicOddByteCtrlC | Case::SecondCtrlCFinish => {
                assert_eq!(first, Message::binary(vec![0; 640]));
                let status =
                    support::status(Command::new("/bin/kill").arg("-INT").arg(pid.to_string()))
                        .await?;
                assert!(status.success());
                if case == Case::MicOddByteCtrlC {
                    assert_eq!(
                        ws.next().await.context("tail")??,
                        Message::binary(vec![0; 4])
                    );
                    322
                } else {
                    320
                }
            }
            _ => {
                assert_eq!(first, Message::binary([0x34, 0x12].repeat(320)));
                assert_eq!(
                    ws.next().await.context("partial")??,
                    Message::binary(vec![0x34, 0x12])
                );
                if case == Case::WrongEnd { 320 } else { 321 }
            }
        };
        let finish: Value = serde_json::from_str(ws.next().await.context("finish")??.to_text()?)?;
        assert_eq!(finish, json!({"op":"finish"}));
        if case == Case::CancelledEnd {
            ws.send(Message::text(
                json!({"kind":"end","id":id,"status":"cancelled"}).to_string(),
            ))
            .await?;
            return Ok(());
        }
        #[cfg(unix)]
        if case == Case::SecondCtrlCFinish {
            let status =
                support::status(Command::new("/bin/kill").arg("-INT").arg(pid.to_string())).await?;
            assert!(status.success());
            let _ = ws.next().await;
            return Ok(());
        }
        let text = match case {
            Case::ChangedDisabled
            | Case::UnexpectedCorrection
            | Case::Corrected
            | Case::ChangedFallback => "API REST.",
            _ => "API REST",
        };
        let mut final_event = json!({"kind":"final","id":id,"text":text});
        match case {
            Case::UnexpectedCorrection | Case::Corrected => {
                final_event["status"] = json!("ok");
            }
            Case::ChangedFallback => {
                final_event["status"] = json!("unavailable");
            }
            Case::NeedsReview | Case::FinalNeedsReview => {
                final_event["status"] = json!("needs_review");
            }
            Case::MissingStatus => {}
            Case::NonStringStatus => {
                final_event["status"] = json!(42);
            }
            Case::UnsupportedLegacyStatus | Case::UnsupportedLegacyStatusJson => {
                final_event["status"] = json!("segment_à_revoir");
            }
            Case::UnsupportedUnknownStatus | Case::UnsupportedUnknownStatusJson => {
                final_event["status"] = json!("unknown_status");
            }
            _ => {
                final_event["status"] = json!("disabled");
            }
        }
        let mut end = json!({"kind":"end","id":id,"end":samples});
        match case {
            Case::MissingEndStatus => {}
            Case::CancelledEndWithCount | Case::CancelledEndWithCountJson => {
                end["status"] = json!("cancelled");
            }
            Case::UnknownEndStatus => end["status"] = json!("unknown"),
            Case::NullEndStatus => end["status"] = Value::Null,
            _ => end["status"] = json!("normal"),
        }
        for event in [
            json!({"kind":"raw","id":id,"text":"API REST","needs_review":case == Case::NeedsReview}),
            final_event,
            end,
        ] {
            ws.send(Message::text(event.to_string())).await?;
        }
        Ok(())
    };
    let (result, output) = tokio::join!(server, child.wait_with_output());
    result?;
    Ok(output?)
}

async fn exercise(case: Case) -> Result<Output> {
    let dir = TempDirGuard::create(&format!("{case:?}"))?;
    timeout(Duration::from_secs(8), exchange(case, dir.path())).await?
}

#[tokio::test]
async fn only_requested_successful_correction_can_change_raw_text() -> Result<()> {
    for case in [
        Case::ChangedDisabled,
        Case::UnexpectedCorrection,
        Case::ChangedFallback,
    ] {
        let output = exercise(case).await?;
        assert_eq!(output.status.code(), Some(1), "{case:?}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)?.contains("unexpected transcript change"));
    }
    let output = exercise(Case::Corrected).await?;
    assert!(output.status.success());
    assert_eq!(output.stdout, b"API REST.\n");
    Ok(())
}

#[tokio::test]
async fn preview_interval_changes_only_the_recurring_interval() -> Result<()> {
    for ms in [20, 960, u16::MAX] {
        let output = exercise(Case::PreviewInterval(ms)).await?;
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, b"API REST\n");
    }
    Ok(())
}

#[tokio::test]
async fn invalid_preview_intervals_fail_before_opening_audio() -> Result<()> {
    for ms in ["0", "19", "65536", "bad"] {
        let output =
            support::output(Command::new(CLI).args(["--wav", "missing.wav", "--preview-ms", ms]))
                .await?;
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)?.contains("--preview-ms"));
    }
    Ok(())
}

#[tokio::test]
async fn preview_display_keeps_open_payload_json_events_and_stdout_unchanged() -> Result<()> {
    for case in [Case::PreviewDisplayReplace, Case::PreviewDisplayDeferOne] {
        let output = exercise(case).await?;
        assert!(output.status.success(), "{case:?}: {output:?}");
        assert_eq!(output.stdout, b"API REST\n");
    }
    let output = exercise(Case::PreviewDisplayDeferOneJson).await?;
    assert!(output.status.success(), "{output:?}");
    let events: Vec<Value> = std::str::from_utf8(&output.stdout)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    assert_eq!(events[1]["kind"], "preview");
    assert_eq!(events[1]["text"], "API REST");
    assert_eq!(events[3]["kind"], "final");
    assert_eq!(events[3]["text"], "API REST");
    let end = events.last().context("missing end")?;
    assert!(end["first_preview_ms"].is_number(), "{end}");
    Ok(())
}

#[tokio::test]
async fn invalid_preview_display_fails_before_opening_audio() -> Result<()> {
    for value in ["bad", "defer_one", "hold", ""] {
        let output = support::output(Command::new(CLI).args([
            "--wav",
            "missing.wav",
            "--preview-display",
            value,
        ]))
        .await?;
        assert_eq!(output.status.code(), Some(2), "{output:?}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)?.contains("--preview-display"));
    }
    Ok(())
}

#[tokio::test]
async fn truncated_wav_is_rejected_before_connection_or_aborts_active_replay() -> Result<()> {
    let dir = TempDirGuard::create("truncated-replay")?;
    let path = dir.path().join("speech.wav");
    for before_open in [true, false] {
        wav(&path, 16_000)?;
        let truncate = || -> std::io::Result<()> {
            let file = fs::OpenOptions::new().write(true).open(&path)?;
            file.set_len(file.metadata()?.len() - 2)
        };
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        if before_open {
            truncate()?;
        }
        let mut command = Command::new(CLI);
        command
            .arg("--url")
            .arg(format!("ws://{}/v1/dictation", listener.local_addr()?))
            .arg("--wav")
            .arg(&path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let child = support::spawn(&mut command)?;
        let output = timeout(Duration::from_secs(8), async {
            if before_open {
                return tokio::select! {
                    biased;
                    _ = listener.accept() => anyhow::bail!("connected with a truncated file"),
                    output = child.wait_with_output() => Ok(output?),
                };
            }
            let mut ws = accept_async(listener.accept().await?.0).await?;
            let open: Value = serde_json::from_str(ws.next().await.context("open")??.to_text()?)?;
            truncate()?;
            ws.send(Message::text(json!({
                "kind":"opened","id":open["id"],"mode":"clean","correction":false,"dictionary_size":0
            }).to_string())).await?;
            assert_eq!(ws.next().await.context("audio")??, Message::binary([0x34, 0x12].repeat(320)));
            assert!(!matches!(ws.next().await, Some(Ok(Message::Binary(_) | Message::Text(_)))));
            Ok::<_, anyhow::Error>(child.wait_with_output().await?)
        }).await??;
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)?.contains("WAV"));
    }
    Ok(())
}

#[tokio::test]
async fn streamed_wav_preserves_tail_and_reports_local_timings() -> Result<()> {
    let output = exercise(Case::Replay).await?;
    assert!(output.status.success(), "{output:?}");
    let events: Vec<Value> = std::str::from_utf8(&output.stdout)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let kinds: Vec<_> = events.iter().map(|event| &event["kind"]).collect();
    assert_eq!(kinds, ["opened", "preview", "raw", "final", "end"]);
    assert_eq!(events[3]["status"], "disabled");
    let end = events.last().context("missing end")?;
    for field in [
        "first_preview_ms",
        "preview_from_start_ms",
        "raw_tail_ms",
        "final_tail_ms",
    ] {
        assert!(end[field].is_number(), "{end}");
    }
    assert_eq!(end["end"], 321);
    assert_eq!(end["status"], "normal");
    Ok(())
}

#[tokio::test]
async fn end_status_must_be_normal() -> Result<()> {
    for case in [
        Case::MissingEndStatus,
        Case::CancelledEndWithCount,
        Case::CancelledEnd,
        Case::UnknownEndStatus,
        Case::NullEndStatus,
    ] {
        let output = exercise(case).await?;
        assert_eq!(output.status.code(), Some(1), "{case:?}");
        assert!(output.stdout.is_empty(), "{case:?}");
        assert!(String::from_utf8(output.stderr)?.contains("unexpected end status"));
    }

    let output = exercise(Case::CancelledEndWithCountJson).await?;
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8(output.stderr)?.contains("unexpected end status"));
    for line in std::str::from_utf8(&output.stdout)?.lines() {
        assert_ne!(serde_json::from_str::<Value>(line)?["kind"], "end");
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_on_microphone_flushes_and_prints_only_final() -> Result<()> {
    let output = exercise(Case::Microphone).await?;
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"API REST\n");
    assert!(String::from_utf8(output.stderr)?.contains("Microphone active."));
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn ctrl_c_on_odd_byte_pipe_read_flushes_complete_samples() -> Result<()> {
    let output = exercise(Case::MicOddByteCtrlC).await?;
    assert!(output.status.success(), "{output:?}");
    assert_eq!(output.stdout, b"API REST\n");
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("Microphone active."));
    assert!(!stderr.contains("incomplete PCM16 sample"));
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn unexpected_eof_after_a_microphone_frame_never_finishes() -> Result<()> {
    let output = exercise(Case::MicEof).await?;
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8(output.stderr)?.contains("FFmpeg stopped recording unexpectedly"));
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn second_ctrl_c_aborts_stalled_finish_immediately() -> Result<()> {
    let started = std::time::Instant::now();
    let output = exercise(Case::SecondCtrlCFinish).await?;
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "CLI took {:?} after second Ctrl+C",
        started.elapsed()
    );
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8(output.stderr)?.contains("interrupted"));
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn lost_socket_stops_the_microphone_during_capture() -> Result<()> {
    // The injected recorder holds stderr open for 15 s. Finishing before the
    // 8 s harness timeout requires reaping it even on the failed WS read.
    let output = exercise(Case::MicDisconnect).await?;
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8(output.stderr)?.contains("interrupted"));
    Ok(())
}

#[tokio::test]
async fn server_errors_or_inconsistent_sample_counts_fail_closed() -> Result<()> {
    for case in [
        Case::Busy,
        Case::WrongSession,
        Case::WrongEnd,
        Case::ResetAfterUpgrade,
    ] {
        let output = exercise(case).await?;
        assert_eq!(output.status.code(), Some(1), "{case:?}");
        assert!(!output.stderr.is_empty(), "{case:?}");
        assert!(output.stdout.is_empty(), "{case:?}");
    }
    Ok(())
}

#[tokio::test]
async fn broken_stdout_pipe_exits_with_success() -> Result<()> {
    let output = exercise(Case::BrokenStdout).await?;
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stdout.is_empty());
    assert!(output.stderr.is_empty(), "{output:?}");
    Ok(())
}

#[tokio::test]
async fn incomplete_dictation_is_never_printed_as_a_success() -> Result<()> {
    for case in [Case::NeedsReview, Case::FinalNeedsReview] {
        let output = exercise(case).await?;
        assert_eq!(output.status.code(), Some(1), "{case:?}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)?.contains("needs review"));
    }
    Ok(())
}

#[tokio::test]
async fn missing_or_non_string_status_fails_closed() -> Result<()> {
    for case in [Case::MissingStatus, Case::NonStringStatus] {
        let output = exercise(case).await?;
        assert_eq!(output.status.code(), Some(1), "{case:?}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)?.contains("missing transcription status"));
    }
    Ok(())
}

#[tokio::test]
async fn unsupported_status_fails_closed_in_text_and_json_modes() -> Result<()> {
    for case in [
        Case::UnsupportedLegacyStatus,
        Case::UnsupportedUnknownStatus,
    ] {
        let output = exercise(case).await?;
        assert_eq!(output.status.code(), Some(1), "{case:?}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)?.contains("unsupported transcription status"));
    }
    for case in [
        Case::UnsupportedLegacyStatusJson,
        Case::UnsupportedUnknownStatusJson,
    ] {
        let output = exercise(case).await?;
        assert_eq!(output.status.code(), Some(1), "{case:?}");
        assert!(String::from_utf8(output.stderr)?.contains("unsupported transcription status"));
        let events: Vec<Value> = std::str::from_utf8(&output.stdout)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<_, _>>()?;
        assert!(
            events
                .iter()
                .all(|event| !matches!(event["kind"].as_str(), Some("final" | "end"))),
            "{events:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn help_describes_dictation_and_replay_in_english() -> Result<()> {
    let output = support::output(Command::new(CLI).arg("--help")).await?;
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let help = String::from_utf8(output.stdout)?;
    assert!(help.contains("Dictate on macOS or replay a WAV file in real time"));
    assert!(help.contains("Press Ctrl+C to finish"));
    assert!(help.contains("Lexis server URL"));
    assert!(help.contains("one term per line"));
    Ok(())
}

#[tokio::test]
async fn invalid_input_fails_before_network_or_capture() -> Result<()> {
    let path = TempDirGuard::create("bad-wav")?;
    let input = path.path().join("speech");
    wav(&input, 44_100)?;
    let invalid = support::output(Command::new(CLI).arg("--wav").arg(&input)).await?;
    assert_eq!(invalid.status.code(), Some(1));
    let stderr = String::from_utf8(invalid.stderr)?;
    assert!(stderr.contains("Lexis —"));
    assert!(stderr.contains("PCM16"));
    let conflict = support::output(Command::new(CLI).args(["--wav", "x", "--mic"])).await?;
    assert_eq!(conflict.status.code(), Some(2));
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn backpressured_json_stdout_pipe_stays_interruptible() -> Result<()> {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};

    let dir = TempDirGuard::create("slow-stdout")?;

    let outcome = timeout(Duration::from_secs(8), async {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let mut command = Command::new(CLI);
        command
            .arg("--url")
            .arg(format!("ws://{}/v1/dictation", listener.local_addr()?))
            .arg("--json")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        fake_mic(dir.path(), &mut command, 640)?;
        let mut child = support::spawn(&mut command)?;
        let pid = child.id().context("no pid")?;
        let stdout = child.stdout.take().context("missing stdout")?;
        let mut stderr_pipe = child.stderr.take().context("missing stderr")?;

        let server = async {
            let tcp = listener.accept().await?.0;
            let mut ws = accept_async(tcp).await?;
            let open: Value = serde_json::from_str(ws.next().await.context("open")??.to_text()?)?;
            let id = &open["id"];
            ws.send(Message::text(
                json!({
                    "kind": "opened",
                    "id": id,
                    "mode": "clean",
                    "correction": false,
                    "dictionary_size": 0,
                })
                .to_string(),
            ))
            .await?;
            let first = ws.next().await.context("audio")??;
            assert_eq!(first, Message::binary(vec![0; 640]));
            // 512 KiB exceeds the OS pipe buffer, stalling stdout until read.
            ws.send(Message::text(
                json!({
                    "kind": "preview",
                    "id": id,
                    "text": "a".repeat(512 * 1024),
                })
                .to_string(),
            ))
            .await?;
            // Keep the socket open until the client drops after SIGINT.
            let _ = ws.next().await;
            Ok::<(), anyhow::Error>(())
        };

        let client = async {
            let mut reader = BufReader::new(stdout);
            let mut opened = String::new();
            reader.read_line(&mut opened).await?;
            assert!(opened.contains(r#""kind":"opened""#), "{opened}");
            // Reading a single byte proves the client started writing the 512 KiB preview
            // and is now backpressured on the full OS pipe buffer.
            let mut first_byte = [0_u8; 1];
            reader.read_exact(&mut first_byte).await?;
            assert_eq!(first_byte, [b'{']);

            let started = std::time::Instant::now();
            let signal =
                support::status(Command::new("/bin/kill").arg("-INT").arg(pid.to_string())).await?;
            assert!(signal.success());

            let status = child.wait().await?;
            let elapsed = started.elapsed();
            let mut stderr = String::new();
            stderr_pipe.read_to_string(&mut stderr).await?;
            // Keep reader alive until the child exits so stdout stays backpressured, not EPIPE.
            drop(reader);
            Ok::<_, anyhow::Error>((status, elapsed, stderr))
        };

        let (server_res, client_res) = tokio::join!(server, client);
        server_res?;
        client_res
    })
    .await;

    let (status, elapsed, stderr) = outcome??;
    assert!(
        elapsed < Duration::from_secs(2),
        "CLI took {elapsed:?} to interrupt while stdout was backpressured"
    );
    assert_eq!(status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("interrupted"), "{stderr}");
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn mic_json_broken_stdout_pipe_during_capture_exits_with_success() -> Result<()> {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};

    let dir = TempDirGuard::create("mic-epipe")?;

    let outcome = timeout(Duration::from_secs(8), async {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let mut command = Command::new(CLI);
        command
            .arg("--url")
            .arg(format!("ws://{}/v1/dictation", listener.local_addr()?))
            .arg("--json")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        fake_mic(dir.path(), &mut command, 640)?;
        let mut child = support::spawn(&mut command)?;
        let stdout = child.stdout.take().context("missing stdout")?;
        let mut stderr_pipe = child.stderr.take().context("missing stderr")?;
        let (closed_tx, mut closed_rx) = tokio::io::duplex(1);

        let server = async {
            let tcp = listener.accept().await?.0;
            let mut ws = accept_async(tcp).await?;
            let open: Value = serde_json::from_str(ws.next().await.context("open")??.to_text()?)?;
            let id = &open["id"];
            ws.send(Message::text(
                json!({
                    "kind": "opened",
                    "id": id,
                    "mode": "clean",
                    "correction": false,
                    "dictionary_size": 0,
                })
                .to_string(),
            ))
            .await?;
            let first = ws.next().await.context("audio")??;
            assert_eq!(first, Message::binary(vec![0; 640]));
            // Wait until the client side has closed stdout so the preview write deterministically hits EPIPE.
            let _ = closed_rx.read(&mut [0_u8; 1]).await;
            let _ = ws
                .send(Message::text(
                    json!({"kind": "preview", "id": id, "text": "hello"}).to_string(),
                ))
                .await;
            let _ = ws.next().await;
            Ok::<(), anyhow::Error>(())
        };

        let client = async {
            let mut reader = BufReader::new(stdout);
            let mut opened = String::new();
            reader.read_line(&mut opened).await?;
            assert!(opened.contains(r#""kind":"opened""#), "{opened}");
            // Close stdout while fake ffmpeg is still running, then signal the server.
            drop(reader);
            drop(closed_tx);
            let status = child.wait().await?;
            let mut stderr = String::new();
            stderr_pipe.read_to_string(&mut stderr).await?;
            Ok::<_, anyhow::Error>((status, stderr))
        };

        let (server_res, client_res) = tokio::join!(server, client);
        server_res?;
        client_res
    })
    .await;

    let (status, stderr) = outcome??;
    assert_eq!(status.code(), Some(0), "{stderr}");
    assert!(!stderr.contains("Lexis —"), "{stderr}");
    Ok(())
}

#[tokio::test]
async fn oversized_utf8_split_dictionary_reports_size_limit() -> Result<()> {
    let dir = TempDirGuard::create("dict-utf8")?;
    let dict = dir.path().join("terms.txt");
    let mut content = vec![b'\n'; lexis_protocol::MAX_TEXT_MESSAGE_BYTES];
    content.extend_from_slice("é".as_bytes());
    fs::write(&dict, &content)?;
    let output =
        support::output(Command::new(CLI).args(["--mic", "--dictionary"]).arg(&dict)).await?;
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("dictionary exceeds 64 KiB"), "{stderr}");
    assert!(!stderr.contains("UTF-8"), "{stderr}");
    Ok(())
}

#[tokio::test]
async fn replacement_pairs_reach_the_server_and_must_be_acknowledged() -> Result<()> {
    let dir = TempDirGuard::create("pairs")?;
    wav(&dir.path().join("speech"), 16_000)?;
    fs::write(
        dir.path().join("pairs"),
        "\u{feff} Zorka = Zorca \r\n\ntango delta=TangoDelta\n",
    )?;

    // Port 9 keeps a malformed request away from any local worker.
    let malformed = support::output(
        Command::new(CLI)
            .args(["--url", "ws://127.0.0.1:9/v1/dictation", "--wav"])
            .arg(dir.path().join("speech"))
            .args(["--replacement", "Zorka"]),
    )
    .await?;
    assert_eq!(malformed.status.code(), Some(1));
    let stderr = String::from_utf8(malformed.stderr)?;
    assert!(stderr.contains("HEARD=WRITTEN"), "{stderr}");

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let mut command = Command::new(CLI);
    command
        .arg("--url")
        .arg(format!("ws://{}/v1/dictation", listener.local_addr()?))
        .arg("--wav")
        .arg(dir.path().join("speech"))
        .arg("--replacements")
        .arg(dir.path().join("pairs"))
        .args(["--replacement", "a=b=c"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let child = support::spawn(&mut command)?;
    let server = async {
        let mut ws = accept_async(listener.accept().await?.0).await?;
        let open: Value = serde_json::from_str(ws.next().await.context("open")??.to_text()?)?;
        assert_eq!(open.as_object().map(serde_json::Map::len), Some(7));
        assert_eq!(
            open["replacements"],
            json!([
                {"heard": "Zorka", "written": "Zorca"},
                {"heard": "tango delta", "written": "TangoDelta"},
                {"heard": "a", "written": "b=c"},
            ])
        );
        ws.send(Message::text(
            json!({
                "kind": "opened", "id": open["id"], "mode": "clean", "correction": false,
                "dictionary_size": 0, "replacement_count": 2
            })
            .to_string(),
        ))
        .await?;
        Ok::<(), anyhow::Error>(())
    };
    let (served, output) = timeout(Duration::from_secs(20), async {
        tokio::join!(server, child.wait_with_output())
    })
    .await?;
    served?;
    let output = output?;
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8(output.stderr)?;
    assert!(
        stderr.contains("session settings differ from the request"),
        "{stderr}"
    );
    Ok(())
}

#[tokio::test]
async fn mic_with_missing_ffmpeg_fails_before_opening_websocket() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let mut command = Command::new(CLI);
    command
        .env("PATH", "")
        .args(["--mic", "--json", "--url"])
        .arg(format!("ws://{addr}/v1/dictation"))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let accept_task = tokio::spawn(async move { listener.accept().await });
    let output = timeout(Duration::from_secs(5), support::output(&mut command)).await??;
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        output.stdout.is_empty(),
        "expected empty stdout, got {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("FFmpeg"), "{stderr}");
    assert!(
        !accept_task.is_finished(),
        "server should never receive a WebSocket connection when FFmpeg is missing"
    );
    accept_task.abort();
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn capture_requires_a_valid_opened_event() -> Result<()> {
    for reason in ["worker busy", "session settings differ", "interrupted"] {
        let dir = TempDirGuard::create(&format!("mic-admission-{reason}"))?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let mut command = Command::new(CLI);
        command
            .arg("--url")
            .arg(format!("ws://{}/v1/dictation", listener.local_addr()?))
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        fake_mic(dir.path(), &mut command, 640)?;
        let child = support::spawn(&mut command)?;
        let pid = child.id().context("missing pid")?;
        let output = timeout(Duration::from_secs(8), async {
            let mut ws = accept_async(listener.accept().await?.0).await?;
            let open: Value = serde_json::from_str(ws.next().await.context("open")??.to_text()?)?;
            assert!(dir.path().join("ffmpeg.probed").try_exists()?);
            if reason == "interrupted" {
                let status =
                    support::status(Command::new("/bin/kill").arg("-INT").arg(pid.to_string()))
                        .await?;
                assert!(status.success());
            } else {
                let response = if reason == "worker busy" {
                    json!({"kind":"error", "message":"worker busy"})
                } else {
                    json!({"kind":"opened","id":open["id"],"mode":"clean","correction":true,"dictionary_size":0})
                };
                ws.send(Message::text(response.to_string())).await?;
            }
            Ok::<_, anyhow::Error>(child.wait_with_output().await?)
        })
        .await.context(reason)??;
        assert_eq!(output.status.code(), Some(1), "{reason}: {output:?}");
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8(output.stderr)?.contains(reason));
        assert!(!dir.path().join("ffmpeg.pid").try_exists()?, "{reason}");
    }
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn sigterm_on_microphone_terminates_ffmpeg_child() -> Result<()> {
    terminate_microphone("-TERM").await
}

#[cfg(unix)]
#[tokio::test]
async fn sighup_on_microphone_terminates_ffmpeg_child() -> Result<()> {
    terminate_microphone("-HUP").await
}

#[cfg(unix)]
async fn terminate_microphone(signal: &str) -> Result<()> {
    let dir = TempDirGuard::create(signal)?;
    let pid_file = dir.path().join("ffmpeg.pid");

    let outcome = timeout(Duration::from_secs(8), async {
        install_ffmpeg(
            dir.path(),
            "/bin/dd if=/dev/zero bs=640 count=1 2>/dev/null\nexec /bin/sleep 30",
        )?;
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let mut command = Command::new(CLI);
        command
            .arg("--url")
            .arg(format!("ws://{}/v1/dictation", listener.local_addr()?))
            .env("PATH", dir.path())
            .args(["--mic", "--device", "2"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let child = support::spawn(&mut command)?;
        let cli_pid = child.id().context("no cli pid")?;

        let server = async {
            let mut ws = accept_async(listener.accept().await?.0).await?;
            let open: Value = serde_json::from_str(ws.next().await.context("open")??.to_text()?)?;
            ws.send(Message::text(
                json!({
                    "kind": "opened",
                    "id": open["id"],
                    "mode": "clean",
                    "correction": false,
                    "dictionary_size": 0,
                })
                .to_string(),
            ))
            .await?;
            // Wait for the first audio frame so fake ffmpeg is definitely running.
            let first = ws.next().await.context("audio")??;
            assert_eq!(first, Message::binary(vec![0; 640]));
            let status = support::status(
                Command::new("/bin/kill")
                    .arg(signal)
                    .arg(cli_pid.to_string()),
            )
            .await?;
            assert!(status.success());
            let _ = ws.next().await;
            Ok::<(), anyhow::Error>(())
        };

        let started = std::time::Instant::now();
        let (server_res, output) = tokio::join!(server, child.wait_with_output());
        let elapsed = started.elapsed();
        server_res?;
        Ok::<_, anyhow::Error>((elapsed, output?))
    })
    .await;

    let ffmpeg_pid = fs::read_to_string(&pid_file)
        .ok()
        .map(|s| s.trim().to_owned());
    let (elapsed, output) = outcome??;
    assert!(
        elapsed < Duration::from_secs(3),
        "CLI took {elapsed:?} to exit on {signal}"
    );
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("interrupted"), "{stderr}");

    let ffmpeg_pid = ffmpeg_pid.context("fake ffmpeg never wrote its pid")?;
    let alive = support::status(Command::new("/bin/kill").arg("-0").arg(&ffmpeg_pid)).await?;
    assert!(
        !alive.success(),
        "fake ffmpeg pid {ffmpeg_pid} is still alive after {signal}"
    );
    Ok(())
}

#[cfg(unix)]
#[tokio::test]
async fn sigint_during_wav_replay_exits_promptly() -> Result<()> {
    let dir = TempDirGuard::create("sigint-wav")?;
    let wav_path = dir.path().join("long.wav");
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&wav_path, spec)?;
    for _ in 0..(16_000 * 5) {
        writer.write_sample(0x0123_i16)?;
    }
    writer.finalize()?;

    let outcome = timeout(Duration::from_secs(8), async {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let mut command = Command::new(CLI);
        command
            .arg("--url")
            .arg(format!("ws://{}/v1/dictation", listener.local_addr()?))
            .arg("--wav")
            .arg(&wav_path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let child = support::spawn(&mut command)?;
        let cli_pid = child.id().context("no cli pid")?;

        let server = async {
            let mut ws = accept_async(listener.accept().await?.0).await?;
            let open: Value = serde_json::from_str(ws.next().await.context("open")??.to_text()?)?;
            ws.send(Message::text(
                json!({
                    "kind": "opened",
                    "id": open["id"],
                    "mode": "clean",
                    "correction": false,
                    "dictionary_size": 0,
                })
                .to_string(),
            ))
            .await?;
            let first = ws.next().await.context("audio")??;
            assert!(matches!(first, Message::Binary(_)));
            let status = support::status(
                Command::new("/bin/kill")
                    .arg("-INT")
                    .arg(cli_pid.to_string()),
            )
            .await?;
            assert!(status.success());
            let _ = ws.next().await;
            Ok::<(), anyhow::Error>(())
        };

        let started = std::time::Instant::now();
        let (server_res, output) = tokio::join!(server, child.wait_with_output());
        let elapsed = started.elapsed();
        server_res?;
        Ok::<_, anyhow::Error>((elapsed, output?))
    })
    .await;

    let (elapsed, output) = outcome??;
    assert!(
        elapsed < Duration::from_secs(2),
        "CLI took {elapsed:?} to exit on SIGINT during WAV replay"
    );
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty());
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("interrupted"), "{stderr}");
    Ok(())
}
