//! Core of hacky-recorder: capture several audio endpoints at once, keep them on a
//! single shared timeline, and turn each one into a named, transcribable track.
//!
//! The interesting problems live in [`timeline`]. Everything else is plumbing.
//!
//! Capture is Windows-only because it is built directly on WASAPI. The timeline
//! reconstruction and transcript merging are deliberately free of platform
//! dependencies so their tests run anywhere.

pub mod error;
pub mod live;
pub mod logging;
pub mod merge;
pub mod monitor;
pub mod resample;
pub mod stream;
pub mod timeline;
pub mod tone;
pub mod writer;

#[cfg(windows)]
pub mod capture;
#[cfg(windows)]
pub mod devices;
#[cfg(windows)]
pub mod session;

#[cfg(feature = "transcribe")]
pub mod transcribe;

pub use error::{Error, Result};

/// One track's audio, handed to a pass that runs once recording has stopped. Mono at
/// [`TARGET_SAMPLE_RATE`].
///
/// Shared rather than owned by one pass: the speech pass and the tone pass both run over
/// exactly this, from the same buffers, so a front end prepares a track's audio once.
#[derive(Debug, Clone, Copy)]
pub struct TrackAudio<'a> {
    pub name: &'a str,
    pub samples: &'a [f32],
}

/// Sample rate every track is normalized to.
///
/// Whisper resamples anything else to 16 kHz internally, so producing it up front
/// keeps the written files small and skips a conversion later.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;
