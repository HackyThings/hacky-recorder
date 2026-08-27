//! Error type shared across the crate.

use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("audio device error: {0}")]
    Device(String),

    #[error("no audio endpoint matched {0:?}")]
    DeviceNotFound(String),

    #[error("audio capture failed: {0}")]
    Capture(String),

    #[error("unsupported stream format: {0}")]
    UnsupportedFormat(String),

    #[error("resampler error: {0}")]
    Resample(String),

    #[error("failed to write {path}: {source}")]
    Wav {
        path: PathBuf,
        #[source]
        source: hound::Error,
    },

    #[error("transcription failed: {0}")]
    Transcribe(String),

    /// A pass stopped because it was asked to, not because anything went wrong.
    #[error("cancelled")]
    Cancelled,

    #[error(transparent)]
    Io(#[from] std::io::Error),
}
