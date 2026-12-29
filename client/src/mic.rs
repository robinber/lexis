//! Microphone capture child process lifecycle for `lexis-cli`.

use std::io;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use lexis_protocol::SAMPLE_RATE;
use tokio::process::{Child, ChildStdout, Command};
use tokio::time::timeout;

pub(crate) struct MicChild {
    pub(crate) child: Child,
    pub(crate) audio: Option<ChildStdout>,
}

impl MicChild {
    pub(crate) fn spawn(device: Option<u16>) -> Result<Self> {
        let source = device.map_or_else(|| ":default".to_owned(), |d| format!(":{d}"));
        let sample_rate = SAMPLE_RATE.to_string();
        let mut command = Command::new("ffmpeg");
        // Ctrl+C belongs to the CLI. Keep ffmpeg alive until the last read completes.
        #[cfg(unix)]
        command.process_group(0);
        let mut child = command
            .args([
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "avfoundation",
                "-i",
                &source,
                "-vn",
                "-ac",
                "1",
                "-ar",
                &sample_rate,
                "-f",
                "s16le",
                "-flush_packets",
                "1",
                "pipe:1",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("could not start FFmpeg for microphone capture")?;
        let audio = child.stdout.take().context("FFmpeg output unavailable")?;
        Ok(Self {
            child,
            audio: Some(audio),
        })
    }

    pub(crate) fn ensure_running(&mut self) -> Result<()> {
        if let Some(status) = self
            .child
            .try_wait()
            .context("could not check FFmpeg status")?
        {
            bail!("FFmpeg exited before opening session ({status})");
        }
        Ok(())
    }
}

pub(crate) async fn stop_child(
    child: &mut Child,
    wait: Duration,
    ctrl_c: impl Future<Output = io::Result<()>>,
) -> Result<()> {
    if child
        .try_wait()
        .context("could not check FFmpeg status")?
        .is_some()
    {
        return Ok(());
    }
    child.start_kill().context("could not stop FFmpeg")?;
    tokio::select! {
        biased;
        signal = ctrl_c => {
            signal?;
            bail!("dictation interrupted");
        }
        waited = timeout(wait, child.wait()) => {
            waited
                .context("timed out stopping FFmpeg")?
                .context("could not wait for FFmpeg")?;
            Ok(())
        }
    }
}

pub(crate) async fn finish_child(
    result: Result<()>,
    child: &mut Child,
    wait: Duration,
    ctrl_c: impl Future<Output = io::Result<()>>,
) -> Result<()> {
    let cleanup = stop_child(child, wait, ctrl_c).await;
    result.and(cleanup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::StdoutBrokenPipe;

    const WAIT: Duration = Duration::from_secs(15);

    #[cfg(unix)]
    #[tokio::test]
    async fn finish_child_preserves_primary_error_and_interrupts_cleanup_on_second_ctrl_c()
    -> Result<()> {
        // Primary StdoutBrokenPipe must never be masked even if cleanup fails/interrupts.
        let mut child = Command::new("/bin/sleep")
            .arg("15")
            .kill_on_drop(true)
            .spawn()?;
        let err = finish_child(
            Err(StdoutBrokenPipe.into()),
            &mut child,
            WAIT,
            std::future::ready(Ok(())),
        )
        .await
        .unwrap_err();
        assert!(err.downcast_ref::<StdoutBrokenPipe>().is_some(), "{err:#}");
        let _ = child.wait().await;

        // Primary capture error is preserved when cleanup fails.
        let mut child = Command::new("/bin/sleep")
            .arg("15")
            .kill_on_drop(true)
            .spawn()?;
        let err = finish_child(
            Err(anyhow::anyhow!("session interrupted")),
            &mut child,
            WAIT,
            std::future::ready(Ok(())),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("session interrupted"), "{err:#}");
        let _ = child.wait().await;

        // When primary capture succeeded, a second Ctrl+C interrupts cleanup immediately.
        let mut child = Command::new("/bin/sleep")
            .arg("15")
            .kill_on_drop(true)
            .spawn()?;
        let err = finish_child(Ok(()), &mut child, WAIT, std::future::ready(Ok(())))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("dictation interrupted"), "{err:#}");
        let _ = child.wait().await;

        Ok(())
    }
}
