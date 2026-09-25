//! Running several capture tracks as one recording.
//!
//! A session's whole job is to give every track the same clock origin, then convert and
//! write them out together when it stops. Tracks are independent everywhere else, which
//! is what lets one endpoint stall or go silent without disturbing the others.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use serde::Serialize;

use crate::capture::{self, CaptureConfig, CaptureHandle};
use crate::error::{Error, Result};
use crate::live::LiveSource;
use crate::monitor::{WaveformPoint, WaveformReader};
use crate::timeline::TimelineStats;
use crate::{TARGET_SAMPLE_RATE, stream};

#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub tracks: Vec<CaptureConfig>,
    pub output_dir: PathBuf,
    /// File name prefix. The session timestamp and track name are appended.
    pub prefix: String,
    /// Feed every track to a live transcription tap as well as to disk.
    pub live_transcription: bool,
}

#[derive(Debug)]
pub struct FinishedTrack {
    pub name: String,
    pub device_name: String,
    pub wav_path: PathBuf,
    /// Mono samples at [`TARGET_SAMPLE_RATE`], kept in memory for transcription.
    pub samples: Vec<f32>,
    pub duration_secs: f64,
    pub stats: TimelineStats,
}

#[derive(Debug)]
pub struct SessionSummary {
    pub stem: String,
    pub output_dir: PathBuf,
    pub tracks: Vec<FinishedTrack>,
}

/// Live waveform data for one track, keyed by the name the user gave it.
#[derive(Debug, Clone, Serialize)]
pub struct WaveformUpdate {
    pub name: String,
    pub points: Vec<WaveformPoint>,
}

pub struct Session {
    started: Instant,
    stem: String,
    output_dir: PathBuf,
    handles: Vec<CaptureHandle>,
    waveforms: Vec<(String, WaveformReader)>,
    live_sources: Vec<LiveSource>,
    /// Shared with every capture thread. See [`Session::set_paused`].
    paused: Arc<AtomicBool>,
}

impl Session {
    /// Open every endpoint and begin recording.
    ///
    /// All tracks share one origin taken before any of them starts, so their timelines
    /// are anchored to the same instant regardless of how long each endpoint took to
    /// open.
    pub fn start(config: SessionConfig) -> Result<Self> {
        if config.tracks.is_empty() {
            return Err(Error::Capture("a session needs at least one track".into()));
        }
        for (index, track) in config.tracks.iter().enumerate() {
            if track.name.trim().is_empty() {
                return Err(Error::Capture("track names cannot be empty".into()));
            }
            // Compare the names as they will appear on disk, not as they were typed. Two
            // different names can sanitize to the same file name — "Output (a)" and
            // "Output [a]" both become "Output--a" — and that would point two capture
            // threads at one path, where they interleave at independent write offsets and
            // destroy both tracks with nothing logged.
            let file_name = sanitize(&track.name);
            if let Some(other) = config.tracks[..index]
                .iter()
                .find(|other| sanitize(&other.name) == file_name)
            {
                return Err(Error::Capture(format!(
                    "track names {:?} and {:?} both become the file name {file_name:?}; \
                     names must stay distinct once reduced to a file name",
                    other.name, track.name
                )));
            }
        }

        let stem = format!(
            "{}_{}",
            sanitize(&config.prefix),
            chrono::Local::now().format("%Y-%m-%d_%H%M%S")
        );

        let origin = capture::now_100ns();
        let paused = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::with_capacity(config.tracks.len());
        let mut waveforms = Vec::with_capacity(config.tracks.len());
        let mut manifest_tracks = Vec::with_capacity(config.tracks.len());
        let mut live_sources = Vec::new();

        for mut track in config.tracks {
            let name = track.name.clone();
            let raw_file = format!("{}_{}.{}", stem, sanitize(&name), stream::RAW_EXTENSION);
            track.raw_path = config.output_dir.join(&raw_file);
            track.live = config.live_transcription;

            match capture::spawn(track, origin, Arc::clone(&paused)) {
                Ok((handle, ready)) => {
                    if let Some(source) = ready.live.clone() {
                        live_sources.push(source);
                    }
                    manifest_tracks.push(stream::TrackManifest {
                        name: name.clone(),
                        device_name: ready.device_name.clone(),
                        sample_rate: ready.sample_rate,
                        raw_file,
                        format: "f32le-mono".into(),
                    });
                    handles.push(handle);
                    waveforms.push((name, ready.waveform));
                }
                Err(error) => {
                    // Do not leave half a session running behind a failure. Signal them
                    // all before collecting any, so the ones at the back of the queue are
                    // not still recording while the ones at the front are joined.
                    for handle in &handles {
                        handle.signal_stop();
                    }
                    for handle in handles {
                        let _ = handle.finish();
                    }
                    return Err(error);
                }
            }
        }

        // Written before any meaningful audio exists, so a crash at any point after this
        // leaves enough on disk to rebuild the session. See stream::recover.
        let manifest = stream::SessionManifest {
            stem: stem.clone(),
            started_at: chrono::Local::now().to_rfc3339(),
            name: None,
            tracks: manifest_tracks,
        };
        manifest.write(&config.output_dir)?;

        tracing::info!(stem = %stem, tracks = handles.len(), "session started");

        Ok(Self {
            started: Instant::now(),
            stem,
            output_dir: config.output_dir,
            handles,
            waveforms,
            live_sources,
            paused,
        })
    }

    /// Pause or resume every track at once.
    ///
    /// A paused session keeps recording — silence. The endpoints stay open and keep
    /// being read, so nothing queues up in the driver and nothing drifts; what is read is
    /// replaced with zeros before it reaches the timeline. The file therefore stays on
    /// the wall clock, the tracks stay aligned by construction, and the elapsed time
    /// keeps counting because the recording does. Cutting the pause out instead would
    /// mean an offset threaded through every track's placement, and a file that no
    /// longer matches the clock it was recorded against.
    pub fn set_paused(&self, paused: bool) {
        if self.paused.swap(paused, Ordering::Relaxed) != paused {
            tracing::info!(
                stem = %self.stem,
                elapsed_secs = self.elapsed_secs(),
                "session {}",
                if paused { "paused" } else { "resumed" }
            );
        }
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    /// Live transcription taps, one per track, empty unless the session enabled them.
    pub fn live_sources(&self) -> &[LiveSource] {
        &self.live_sources
    }

    /// Take every waveform point produced since the last call, for every track.
    ///
    /// Intended to be polled by a UI on a redraw timer. Points already handed out are
    /// not repeated, so the caller owns the history it chooses to keep.
    pub fn drain_waveforms(&self) -> Vec<WaveformUpdate> {
        self.waveforms
            .iter()
            .map(|(name, reader)| WaveformUpdate {
                name: name.clone(),
                points: reader.drain(),
            })
            .collect()
    }

    /// Track names in the order they were configured.
    pub fn track_names(&self) -> Vec<&str> {
        self.waveforms
            .iter()
            .map(|(name, _)| name.as_str())
            .collect()
    }

    pub fn elapsed_secs(&self) -> f64 {
        self.started.elapsed().as_secs_f64()
    }

    pub fn stem(&self) -> &str {
        &self.stem
    }

    pub fn output_dir(&self) -> &Path {
        &self.output_dir
    }

    /// Stop every track and turn its raw stream into a finished WAV.
    ///
    /// `keep_raw` leaves the intermediate files in place. They are the crash-recovery
    /// artifact, so keeping them costs disk but loses nothing.
    pub fn stop(self, keep_raw: bool) -> Result<SessionSummary> {
        // Signal every track before collecting any of them. Converting a track is a full
        // read, resample and WAV write; doing that inside the collection loop would leave
        // the later tracks recording for as long as the earlier ones take to convert, so
        // their WAVs would run seconds longer and carry audio from after the user
        // pressed stop — audio that appears in the merged transcript with no counterpart
        // on any other track.
        for handle in &self.handles {
            handle.signal_stop();
        }

        let mut captured_tracks = Vec::with_capacity(self.handles.len());
        let mut failure: Option<Error> = None;
        for mut handle in self.handles {
            match handle.join() {
                Ok(captured) => captured_tracks.push(captured),
                Err(error) => {
                    tracing::error!(%error, "capture track did not finish cleanly");
                    if failure.is_none() {
                        failure = Some(error);
                    }
                }
            }
        }

        if let Some(error) = failure {
            // Every thread has been signalled and joined by the time we get here, so
            // nothing is still writing. The raw files stay where they are whatever
            // `keep_raw` says: for a session that did not finish they are the only copy,
            // and `stream::recover` can still turn them into WAVs.
            return Err(error);
        }

        let mut tracks = Vec::with_capacity(captured_tracks.len());

        for captured in captured_tracks {
            let wav_path = captured.raw_path.with_extension("wav");

            let samples =
                stream::finalize_track(&captured.raw_path, captured.sample_rate, &wav_path)?;

            if !keep_raw && let Err(error) = std::fs::remove_file(&captured.raw_path) {
                // Not fatal. The finished WAV already exists.
                tracing::warn!(
                    path = %captured.raw_path.display(),
                    %error,
                    "could not remove intermediate raw file"
                );
            }

            tracks.push(FinishedTrack {
                name: captured.name,
                device_name: captured.device_name,
                wav_path,
                duration_secs: samples.len() as f64 / TARGET_SAMPLE_RATE as f64,
                samples,
                stats: captured.stats,
            });
        }

        tracing::info!(stem = %self.stem, tracks = tracks.len(), "session stopped");
        Ok(SessionSummary {
            stem: self.stem,
            output_dir: self.output_dir,
            tracks,
        })
    }
}

/// Reduce a user-supplied name to something safe to put in a file name.
fn sanitize(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = cleaned.trim_matches('-');
    if trimmed.is_empty() {
        "track".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Where recordings land when the caller does not say.
pub fn default_output_dir() -> PathBuf {
    Path::new("recordings").to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_strips_path_characters() {
        assert_eq!(sanitize("Track A"), "Track-A");
        assert_eq!(sanitize("trackb/../etc"), "trackb----etc");
        assert_eq!(sanitize("a b"), "a-b");
    }

    #[test]
    fn sanitize_never_returns_an_empty_name() {
        assert_eq!(sanitize(""), "track");
        assert_eq!(sanitize("///"), "track");
    }
}
