//! Transcription wiring for the command line.
//!
//! Everything here is compiled only when the `transcribe` feature is on, because it pulls
//! in whisper.cpp. The stubs at the bottom keep the rest of the binary buildable without
//! it, and turn a request for transcription into a clear message rather than a missing
//! flag.

use std::path::{Path, PathBuf};

use anyhow::Result;

/// Which models to use for each pass.
// Without the transcribe feature nothing reads these, but the flags still parse so the
// error message can explain what is missing instead of the option not existing at all.
#[cfg_attr(not(feature = "transcribe"), allow(dead_code))]
#[derive(Debug, Clone)]
pub struct Models {
    /// Small and fast. Runs over short windows during recording.
    pub live: PathBuf,
    /// Large and accurate. Runs once per track after recording stops.
    pub batch: PathBuf,
    pub language: Option<String>,
}

impl Default for Models {
    fn default() -> Self {
        Self {
            live: PathBuf::from("models/ggml-base.en.bin"),
            batch: PathBuf::from("models/ggml-large-v3.bin"),
            language: Some("en".to_string()),
        }
    }
}

#[cfg(feature = "transcribe")]
mod enabled {
    use super::*;

    use std::sync::mpsc;
    use std::thread::JoinHandle;

    use anyhow::{Context, bail};
    use hacky_core::live::{LiveSegment, LiveSource};
    use hacky_core::merge::{self, TranscriptLog};
    use hacky_core::session::SessionSummary;
    use hacky_core::transcribe::{LiveTranscriber, TranscribeOptions, Transcriber};

    /// A live pass running alongside a recording.
    pub struct LivePass {
        transcriber: LiveTranscriber,
        printer: Option<JoinHandle<()>>,
        log_path: PathBuf,
    }

    impl LivePass {
        /// Start transcribing every track as it records, printing lines and appending them
        /// to a transcript file as they arrive.
        pub fn start(
            sources: Vec<LiveSource>,
            models: &Models,
            log_path: PathBuf,
            title: &str,
        ) -> Result<Self> {
            if sources.is_empty() {
                bail!("live transcription was requested but no tracks are tapped");
            }

            let options = TranscribeOptions {
                model_path: models.live.clone(),
                language: models.language.clone(),
                ..TranscribeOptions::default()
            };

            let (tx, rx) = mpsc::channel::<LiveSegment>();
            let transcriber = LiveTranscriber::spawn(sources, options, tx)
                .context("failed to start live transcription")?;

            // Written as it arrives, so an interrupted session still leaves a transcript.
            let mut log = TranscriptLog::create(&log_path, title)
                .with_context(|| format!("failed to open {}", log_path.display()))?;

            let printer = std::thread::spawn(move || {
                while let Ok(segment) = rx.recv() {
                    println!("  [{}] {}", segment.track, segment.text);
                    if let Err(error) =
                        log.append(&segment.track, segment.start_secs, &segment.text)
                    {
                        tracing::warn!(%error, "failed to append to the live transcript");
                    }
                }
            });

            Ok(Self {
                transcriber,
                printer: Some(printer),
                log_path,
            })
        }

        pub fn log_path(&self) -> &Path {
            &self.log_path
        }

        /// Let the worker drain whatever audio is left, then stop.
        pub fn finish(mut self) {
            self.transcriber.finish();
            if let Some(printer) = self.printer.take() {
                let _ = printer.join();
            }
        }
    }

    /// Transcribe every finished track in full and write the merged transcript.
    ///
    /// This is the authoritative pass. Whisper conditions on the text it has already
    /// produced, so handing it a whole track beats the windowed live pass, and its output
    /// replaces rather than extends what the live pass wrote.
    pub fn batch_pass(
        summary: &SessionSummary,
        models: &Models,
        formats: &[String],
    ) -> Result<Vec<PathBuf>> {
        let options = TranscribeOptions {
            model_path: models.batch.clone(),
            language: models.language.clone(),
            ..TranscribeOptions::default()
        };

        println!(
            "\nTranscribing {} track(s) with {}...",
            summary.tracks.len(),
            models.batch.display()
        );
        let mut transcriber =
            Transcriber::load(options).context("failed to load the batch model")?;

        let mut transcripts = Vec::with_capacity(summary.tracks.len());
        for track in &summary.tracks {
            println!("  {}...", track.name);
            transcripts.push(
                transcriber
                    .transcribe_track(&track.name, &track.samples)
                    .with_context(|| format!("failed to transcribe {}", track.name))?,
            );
        }

        let merged = merge::merge(&transcripts);
        let joined = merge::coalesce(&merged, merge::pause_break_gap());

        let mut written = Vec::new();
        let stem_path = summary.output_dir.join(&summary.stem);

        for format in formats {
            let (path, body) = match format.as_str() {
                "markdown" | "md" => (
                    stem_path.with_extension("md"),
                    merge::to_markdown(&joined, &summary.stem),
                ),
                "srt" => (stem_path.with_extension("srt"), merge::to_srt(&joined)),
                "json" => (
                    stem_path.with_extension("json"),
                    merge::to_json(&joined).context("failed to encode the transcript as JSON")?,
                ),
                other => bail!("unknown transcript format {other:?}; use markdown, srt, or json"),
            };
            std::fs::write(&path, body)
                .with_context(|| format!("failed to write {}", path.display()))?;
            written.push(path);
        }

        Ok(written)
    }

    /// One track of audio to transcribe from disk.
    pub struct FileTrack {
        pub name: String,
        pub samples: Vec<f32>,
    }

    /// Transcribe WAV files that are already on disk, one track per file.
    ///
    /// Each file is decoded on its own, exactly as a live session's tracks are, which is
    /// what keeps simultaneous audio on separate tracks from interfering with each other.
    pub fn transcribe_files(
        tracks: Vec<FileTrack>,
        models: &Models,
        output_stem: &Path,
        formats: &[String],
    ) -> Result<Vec<PathBuf>> {
        let options = TranscribeOptions {
            model_path: models.batch.clone(),
            language: models.language.clone(),
            ..TranscribeOptions::default()
        };
        let mut transcriber =
            Transcriber::load(options).context("failed to load the transcription model")?;

        let mut transcripts = Vec::with_capacity(tracks.len());
        for track in &tracks {
            println!("  {}...", track.name);
            transcripts.push(
                transcriber
                    .transcribe_track(&track.name, &track.samples)
                    .with_context(|| format!("failed to transcribe {}", track.name))?,
            );
        }

        let merged = merge::merge(&transcripts);
        let joined = merge::coalesce(&merged, merge::pause_break_gap());
        let title = output_stem
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| "transcript".to_string());

        let mut written = Vec::new();
        for format in formats {
            let (path, body) = match format.as_str() {
                "markdown" | "md" => (
                    output_stem.with_extension("md"),
                    merge::to_markdown(&joined, &title),
                ),
                "srt" => (output_stem.with_extension("srt"), merge::to_srt(&joined)),
                "json" => (
                    output_stem.with_extension("json"),
                    merge::to_json(&joined).context("failed to encode the transcript as JSON")?,
                ),
                other => bail!("unknown transcript format {other:?}; use markdown, srt, or json"),
            };
            std::fs::write(&path, body)
                .with_context(|| format!("failed to write {}", path.display()))?;
            written.push(path);
        }

        Ok(written)
    }
}

#[cfg(not(feature = "transcribe"))]
mod disabled {
    use super::*;

    use anyhow::bail;

    const MESSAGE: &str = "this build has no transcription support. \
Rebuild with transcription enabled:\n    .\\scripts\\build-transcribe.ps1";

    pub struct LivePass;

    impl LivePass {
        pub fn start<S>(
            _sources: Vec<S>,
            _models: &Models,
            _log: PathBuf,
            _title: &str,
        ) -> Result<Self> {
            bail!(MESSAGE)
        }

        pub fn log_path(&self) -> &Path {
            Path::new("")
        }

        pub fn finish(self) {}
    }

    pub fn batch_pass<S>(
        _summary: &S,
        _models: &Models,
        _formats: &[String],
    ) -> Result<Vec<PathBuf>> {
        bail!(MESSAGE)
    }

    // Constructed by the caller and then rejected below, so nothing reads the fields.
    #[allow(dead_code)]
    pub struct FileTrack {
        pub name: String,
        pub samples: Vec<f32>,
    }

    pub fn transcribe_files(
        _tracks: Vec<FileTrack>,
        _models: &Models,
        _output_stem: &Path,
        _formats: &[String],
    ) -> Result<Vec<PathBuf>> {
        bail!(MESSAGE)
    }
}

#[cfg(feature = "transcribe")]
pub use enabled::{FileTrack, LivePass, batch_pass, transcribe_files};

#[cfg(not(feature = "transcribe"))]
pub use disabled::{FileTrack, LivePass, batch_pass, transcribe_files};
