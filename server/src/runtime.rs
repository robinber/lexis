//! Tokio runtime owned by the server executable.

use anyhow::Result;

pub(crate) fn run(server: impl Future<Output = Result<()>>) -> Result<()> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let result = runtime.block_on(server);
    if result.is_err() {
        // The supervisor handles cancellation and joins. A native load may
        // outlive its startup grace period. Don't wait for it again on exit.
        runtime.shutdown_background();
    }
    result
}
