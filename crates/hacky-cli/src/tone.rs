//! Laughter tagging for the command line.
//!
//! This exists to be diffed. Every threshold the recorder ships with was measured by the
//! Python in `research/tone/`, and those numbers only transfer if this code agrees with
//! that code window for window. Printing a score per window keeps checking that cheap,
//! for as long as the feature lives.
//!
//! The columns are not identical to `tag.py`'s: that script also writes a column per
//! laugh class, which nothing here needs. Both carry `track,start,end,speech` and the
//! score, so a comparison joins on the start time and compares that.
//!
//! Compiled only with the `tone` feature, since it pulls in a second inference stack.
//! The stub at the bottom keeps the binary buildable without it.

use std::path::PathBuf;

use anyhow::Result;

/// What to tag and how hard to look.
// Without the tone feature nothing reads these, but the flags still parse so the error
// message can explain what is missing rather than the option not existing at all.
#[cfg_attr(not(feature = "tone"), allow(dead_code))]
#[derive(Debug, Clone)]
pub struct Request {
    /// One WAV per track. Read at its own rate: the tagger resamples internally, and
    /// feeding it untouched audio is what makes this a check on the tagger rather than
    /// on a resampler.
    pub files: Vec<PathBuf>,
    /// Track names, in the same order. Defaults to each file's stem.
    pub names: Vec<String>,
    pub model_dir: PathBuf,
    pub threshold: f32,
    /// Print merged episodes instead of the per-window scores.
    pub episodes: bool,
}

#[cfg(feature = "tone")]
mod enabled {
    use super::*;

    use anyhow::Context;
    use hacky_core::tone::{ToneOptions, ToneTagger, episodes};
    use hacky_core::writer;

    pub fn run(request: Request) -> Result<()> {
        let options = ToneOptions {
            model_dir: request.model_dir.clone(),
            threshold: request.threshold,
            ..ToneOptions::default()
        };
        let mut tagger = ToneTagger::load(options).context("failed to load the tone model")?;

        if request.episodes {
            println!("track,start,end,peak,peak_at,class,speech");
        } else {
            println!("track,start,end,speech,laugh_max,class");
        }

        for (index, file) in request.files.iter().enumerate() {
            let name = request.names.get(index).cloned().unwrap_or_else(|| {
                file.file_stem()
                    .map(|stem| stem.to_string_lossy().to_string())
                    .unwrap_or_else(|| format!("Track {}", index + 1))
            });

            let (samples, rate) = writer::read_wav_mono(file)
                .with_context(|| format!("failed to read {}", file.display()))?;
            eprintln!(
                "{name}: {:.0}s at {rate} Hz",
                samples.len() as f64 / f64::from(rate)
            );

            let scores = tagger
                .tag_track(&samples, rate)
                .with_context(|| format!("failed to tag {}", file.display()))?;

            if request.episodes {
                for episode in episodes(&scores, request.threshold) {
                    println!(
                        "{name},{:.2},{:.2},{:.4},{:.2},{},{:.4}",
                        episode.start_secs,
                        episode.end_secs,
                        episode.peak,
                        episode.peak_at_secs,
                        episode.class.column(),
                        episode.speech
                    );
                }
            } else {
                for score in &scores {
                    println!(
                        "{name},{:.2},{:.2},{:.4},{:.4},{}",
                        score.start_secs,
                        score.end_secs,
                        score.speech,
                        score.laugh,
                        score.class.column()
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(not(feature = "tone"))]
mod disabled {
    use super::*;

    pub fn run(_request: Request) -> Result<()> {
        anyhow::bail!(
            "this build has no tone support. Rebuild with --features tone to detect laughter."
        )
    }
}

#[cfg(feature = "tone")]
pub use enabled::run;

#[cfg(not(feature = "tone"))]
pub use disabled::run;
