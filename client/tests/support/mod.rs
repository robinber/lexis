//! Process helpers shared by the client integration tests.
//!
//! Linux refuses to execute a file that any process holds open for writing.
//! A test that forks while another thread writes a script passes that
//! descriptor to its child until the child calls exec. Every executable
//! write and every spawn in a test binary therefore holds one lock, and a
//! spawn returns only once its child has replaced its image.
#![allow(
    dead_code,
    reason = "each test binary uses a different subset of these helpers"
)]

use std::io;
use std::path::Path;
use std::process::{ExitStatus, Output, Stdio};
use std::sync::{Mutex, MutexGuard, PoisonError};

use tokio::process::{Child, Command};

static EXECUTABLES: Mutex<()> = Mutex::new(());

fn executables() -> MutexGuard<'static, ()> {
    EXECUTABLES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Write an executable script that a later spawn may run.
#[cfg(unix)]
pub(crate) fn write_executable(path: &Path, contents: &str) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    let _guard = executables();
    std::fs::write(path, contents)?;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
}

/// Copy an executable that a later spawn may run.
pub(crate) fn copy_executable(source: &Path, target: &Path) -> io::Result<()> {
    let _guard = executables();
    std::fs::copy(source, target).map(drop)
}

/// Spawn without overlapping an executable write.
pub(crate) fn spawn(command: &mut Command) -> io::Result<Child> {
    let _guard = executables();
    command.spawn()
}

/// Capture the output of a command started through [`spawn`].
pub(crate) async fn output(command: &mut Command) -> io::Result<Output> {
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    spawn(command)?.wait_with_output().await
}

/// Wait for a command started through [`spawn`].
pub(crate) async fn status(command: &mut Command) -> io::Result<ExitStatus> {
    spawn(command)?.wait().await
}
