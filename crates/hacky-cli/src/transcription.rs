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
    /// Tracks the batch pass decodes at once. `None` takes the core's default.
    pub parallel_tracks: Option<usize>,
}

impl Default for Models {
    fn default() -> Self {
        Self {
            live: PathBuf::from("models/ggml-base.en.bin"),
            batch: PathBuf::from("models/ggml-large-v3.bin"),
            language: Some("en".to_string()),
            parallel_tracks: None,
        }
    }
}

#[cfg(feature = "transcribe")]
mod enabled {
    use super::*;

    use std::io::Write;
    use std::sync::mpsc;
    use std::thread::JoinHandle;

    use anyhow::{Context, bail};
    use hacky_core::live::{LiveSegment, LiveSource};
    use hacky_core::merge::{self, TranscriptLog};
    use hacky_core::session::SessionSummary;
    use hacky_core::transcribe::{
        BatchProgress, LiveTranscriber, TrackAudio, TranscribeOptions, Transcriber,
    };

    /// Redraw the batch pass's progress in place on one console line.
    fn print_progress(progress: BatchProgress) {
        print!(
            "\r  {:>3.0}%  {} of {} track(s) done   ",
            progress.fraction() * 100.0,
            progress.tracks_done,
            progress.track_count
        );
        let _ = std::io::stdout().flush();
    }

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
        let defaults = TranscribeOptions::default();
        let options = TranscribeOptions {
            model_path: models.batch.clone(),
            language: models.language.clone(),
            parallel_tracks: models.parallel_tracks.unwrap_or(defaults.parallel_tracks),
            ..defaults
        };

        println!(
            "\nTranscribing {} track(s) with {}...",
            summary.tracks.len(),
            models.batch.display()
        );
        let transcriber = Transcriber::load(options).context("failed to load the batch model")?;

        let audio: Vec<TrackAudio<'_>> = summary
            .tracks
            .iter()
            .map(|track| TrackAudio {
                name: &track.name,
                samples: &track.samples,
            })
            .collect();
        let transcripts = transcriber
            .transcribe_tracks(&audio, &print_progress, None)
            .context("failed to transcribe")?;
        println!();

        let events = tone_pass(&audio);
        let merged = merge::merge(&transcripts);
        let joined = merge::coalesce(&merged, merge::pause_break_gap());
        let stem_path = summary.output_dir.join(&summary.stem);
        write_formats(&stem_path, &summary.stem, &joined, events, formats)
    }

    /// Listen for laughter on every track, if this build can.
    ///
    /// Returns nothing at all rather than failing: the words are the point, and a
    /// transcript missing its laughter is a far smaller loss than no transcript. The
    /// reason is printed and logged so a missing model does not look like a silent room.
    #[cfg_attr(not(feature = "tone"), allow(unused_variables))]
    fn tone_pass(audio: &[TrackAudio<'_>]) -> Option<Vec<merge::LaughEvent>> {
        #[cfg(not(feature = "tone"))]
        {
            None
        }
        #[cfg(feature = "tone")]
        {
            use hacky_core::tone::{ToneOptions, tag_tracks};
            println!("Listening for laughter...");
            match tag_tracks(audio, ToneOptions::default(), None) {
                Ok(events) => {
                    println!("  {} laugh event(s)", events.len());
                    Some(events)
                }
                Err(error) => {
                    eprintln!("  no laughter detection this run: {error}");
                    tracing::warn!(%error, "tone pass skipped");
                    None
                }
            }
        }
    }

    /// Write the transcript in each requested format beside `stem_path`, returning the
    /// files written.
    ///
    /// `events` is `None` when no tone pass ran, and that is the difference between a
    /// transcript that says nothing about laughter and one that claims there was none:
    /// the legend is only written when there was actually something listening.
    fn write_formats(
        stem_path: &Path,
        title: &str,
        joined: &[merge::LabeledSegment],
        events: Option<Vec<merge::LaughEvent>>,
        formats: &[String],
    ) -> Result<Vec<PathBuf>> {
        let with_events = events.map(|events| {
            let entries = merge::with_events(
                joined.to_vec(),
                events,
                hacky_core::tone::DEFAULT_REACTION_LOOKBACK_SECS,
            );
            let legend = merge::Legend::for_threshold(hacky_core::tone::DEFAULT_THRESHOLD);
            (entries, legend)
        });

        let mut written = Vec::new();
        for name in formats {
            let Some(format) = merge::TranscriptFormat::parse(name) else {
                bail!("unknown transcript format {name:?}; use markdown, srt, or json");
            };
            let path = stem_path.with_extension(format.extension());
            let body = match &with_events {
                Some((entries, legend)) => format.render_entries(entries, title, legend),
                None => format.render(joined, title),
            }
            .context("failed to encode the transcript as JSON")?;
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
        let defaults = TranscribeOptions::default();
        let options = TranscribeOptions {
            model_path: models.batch.clone(),
            language: models.language.clone(),
            parallel_tracks: models.parallel_tracks.unwrap_or(defaults.parallel_tracks),
            ..defaults
        };
        let transcriber =
            Transcriber::load(options).context("failed to load the transcription model")?;

        let audio: Vec<TrackAudio<'_>> = tracks
            .iter()
            .map(|track| TrackAudio {
                name: &track.name,
                samples: &track.samples,
            })
            .collect();
        let transcripts = transcriber
            .transcribe_tracks(&audio, &print_progress, None)
            .context("failed to transcribe")?;
        println!();

        let events = tone_pass(&audio);
        let merged = merge::merge(&transcripts);
        let joined = merge::coalesce(&merged, merge::pause_break_gap());
        let title = output_stem
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_else(|| "transcript".to_string());
        write_formats(output_stem, &title, &joined, events, formats)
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
