//! File and console logging.
//!
//! Everything at debug level goes to a daily rolling file so a problem that happened
//! during a recording can be investigated afterwards, which matters here more than usual:
//! the interesting failures are timing and device problems that only show up in a real
//! session and cannot be reproduced on demand. The console stays at info so it remains
//! readable while recording.

use std::path::Path;

use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;
use tracing_subscriber::{EnvFilter, Layer, fmt};

use crate::error::Result;

/// Default log directory, relative to the working directory.
pub const DEFAULT_LOG_DIR: &str = "logs";

/// Set up logging to `log_dir` and to the console.
///
/// The returned guard flushes buffered lines when it drops, so callers must keep it alive
/// for the life of the process. Dropping it early silently loses the tail of the log,
/// which is exactly the part worth having after a failure.
pub fn init(log_dir: &Path) -> Result<WorkerGuard> {
    std::fs::create_dir_all(log_dir)?;

    let file_appender = tracing_appender::rolling::daily(log_dir, "hacky-recorder.log");
    let (file_writer, guard) = tracing_appender::non_blocking(file_appender);

    // RUST_LOG overrides both layers when set.
    let console_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("hacky_core=info,hacky_cli=info,hacky_recorder=info"));
    let file_filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| {
        EnvFilter::new("hacky_core=debug,hacky_cli=debug,hacky_recorder=debug")
    });

    tracing_subscriber::registry()
        .with(
            fmt::layer()
                .with_writer(std::io::stderr)
                .with_filter(console_filter),
        )
        .with(
            fmt::layer()
                .with_writer(file_writer)
                .with_ansi(false)
                .with_thread_names(true)
                .with_target(true)
                .with_filter(file_filter),
        )
        .init();

    tracing::info!(directory = %log_dir.display(), "logging started");
    Ok(guard)
}
