//! Laughter detection per track, from an AudioSet audio tagger.
//!
//! Whisper's decoder emits words and nothing else — it deletes most laughter outright
//! rather than transcribing it — so hearing a laugh needs a second model. This one is a
//! 22M parameter tagger that scores a window of audio against AudioSet's class list, of
//! which five are kinds of laughing.
//!
//! The pass runs after recording stops, over each finished track, for the same reason
//! the batch speech pass does: nothing should be waiting in memory for the stop button.
//! Because each track is captured from its own endpoint, a laugh found on a track is
//! attributed by where it was captured rather than by how it sounds.
//!
//! # Two halves
//!
//! Everything that talks to the tagger is behind the `tone` feature, mirroring how
//! [`crate::transcribe`] gates whisper. Everything that turns scores into episodes is
//! plain arithmetic outside the gate, so its tests run on any host with no model, no
//! sound card and no GPU.
//!
//! # What the numbers mean
//!
//! Measured against a public annotated corpus (`research/tone/README.md`): at the
//! default threshold precision is about 0.99 and recall about 0.39 overall, rising to
//! about 0.86 for laughs of three seconds or longer. Quiet breath-laughs are missed
//! entirely. A detection is therefore strong evidence that laughing happened; silence
//! is weak evidence that it did not. Nothing here infers *why* anyone laughed.

use serde::{Deserialize, Serialize};

/// Seconds of audio scored at once.
///
/// Measured: a one second laugh inside a five second window is diluted below any usable
/// threshold, and the strongest candidate in a real recording fell from 0.55 to 0.13
/// when the window grew. Two seconds is where the research settled; do not widen it
/// without repeating that measurement.
pub const WINDOW_SECS: f64 = 2.0;

/// Seconds between window starts. Half the window, so every instant is covered twice
/// and a laugh cannot fall through a boundary.
pub const HOP_SECS: f64 = 1.0;

/// Laugh score at or above which a window counts as laughing.
///
/// Measured at about 0.99 precision, roughly 0.2 false positives per hour of track.
/// Lowering it buys recall on quiet laughs at a precision cost that grows quickly.
pub const DEFAULT_THRESHOLD: f32 = 0.15;

/// How long after a line ends a laugh on another track is still attached to it.
pub const DEFAULT_REACTION_LOOKBACK_SECS: f64 = 3.0;

/// The kinds of laughing the tagger can name.
///
/// AudioSet has more laughter classes than these; the two infant ones are deliberately
/// excluded, because they fire on sounds no speech track is expected to carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LaughClass {
    /// Also the value a window with no laughter at all reports, which is why it is the
    /// default: a class is only meaningful once a score clears the threshold.
    #[default]
    Laughter,
    Giggle,
    Snicker,
    BellyLaugh,
    Chuckle,
}

impl LaughClass {
    /// Every class, in the order the research scripts list them.
    pub const ALL: [Self; 5] = [
        Self::Laughter,
        Self::Giggle,
        Self::Snicker,
        Self::BellyLaugh,
        Self::Chuckle,
    ];

    /// The label as it appears in the model's `class_labels_indices.csv`.
    pub fn audioset_name(self) -> &'static str {
        match self {
            Self::Laughter => "Laughter",
            Self::Giggle => "Giggle",
            Self::Snicker => "Snicker",
            Self::BellyLaugh => "Belly laugh",
            Self::Chuckle => "Chuckle, chortle",
        }
    }

    /// The name used in the transcript JSON and in the research CSV columns.
    pub fn column(self) -> &'static str {
        match self {
            Self::Laughter => "laughter",
            Self::Giggle => "giggle",
            Self::Snicker => "snicker",
            Self::BellyLaugh => "belly_laugh",
            Self::Chuckle => "chuckle",
        }
    }
}

/// The label the tagger's own class list uses for speech, carried alongside the laugh
/// classes so the CSV the command line prints can be diffed against the research one.
pub const SPEECH_CLASS: &str = "Speech";

/// One window's scores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowScore {
    pub start_secs: f64,
    pub end_secs: f64,
    /// Probability of the "Speech" class. Not used for detection; kept because a window
    /// full of speech and a window full of silence are worth telling apart when reading
    /// a score dump.
    pub speech: f32,
    /// The largest probability across the five laugh classes.
    pub laugh: f32,
    /// Which class produced [`Self::laugh`].
    pub class: LaughClass,
}

/// A run of consecutive windows that all scored at or above the threshold.
///
/// Windows overlap, so a two second laugh usually lights up two or three of them; the
/// episode is the thing worth reporting, not its windows.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaughEpisode {
    pub start_secs: f64,
    pub end_secs: f64,
    /// Highest window score in the run.
    pub peak: f32,
    /// Start of the window that scored [`Self::peak`].
    pub peak_at_secs: f64,
    /// Class of the window that scored [`Self::peak`].
    pub class: LaughClass,
    /// Highest speech probability in the run. A laugh over speech scores high here; a
    /// laugh on its own does not.
    pub speech: f32,
}

/// Merge windows into episodes at a threshold.
///
/// A direct port of `episodes()` in `research/tone/report.py`, which produced every
/// measured number in `research/tone/README.md`. The merge rule is the reason it is a
/// port and not a rewrite: a window below the threshold ends the run even if the next
/// one is above it, and consecutive windows extend the run only while they still
/// overlap. Changing either rule changes what the measured precision refers to.
pub fn episodes(scores: &[WindowScore], threshold: f32) -> Vec<LaughEpisode> {
    let mut out = Vec::new();
    let mut current: Option<LaughEpisode> = None;

    for window in scores {
        if window.laugh >= threshold {
            match current.as_mut() {
                // Still overlapping the run in progress: extend it.
                Some(episode) if window.start_secs <= episode.end_secs => {
                    episode.end_secs = window.end_secs;
                    if window.laugh > episode.peak {
                        episode.peak = window.laugh;
                        episode.class = window.class;
                        episode.peak_at_secs = window.start_secs;
                    }
                    episode.speech = episode.speech.max(window.speech);
                }
                // Above the threshold but disjoint, or nothing in progress: start a run.
                _ => {
                    out.extend(current.take());
                    current = Some(LaughEpisode {
                        start_secs: window.start_secs,
                        end_secs: window.end_secs,
                        peak: window.laugh,
                        peak_at_secs: window.start_secs,
                        class: window.class,
                        speech: window.speech,
                    });
                }
            }
        } else {
            out.extend(current.take());
        }
    }
    out.extend(current);
    out
}

/// Where each window of a track starts, in samples.
///
/// The trailing rule is the part worth stating: a window is produced while at least one
/// hop of audio remains, so the last one is usually short and gets zero padded to full
/// length. The research scripts do exactly this, and every measured threshold is a
/// statement about audio windowed this way — which is why this is a shared function with
/// a test rather than a loop written twice.
pub fn window_starts(
    sample_count: usize,
    rate: u32,
    window_secs: f64,
    hop_secs: f64,
) -> Vec<usize> {
    let window = (window_secs * f64::from(rate)) as usize;
    let hop = (hop_secs * f64::from(rate)) as usize;
    if window == 0 || hop == 0 {
        return Vec::new();
    }
    let mut starts = Vec::new();
    let mut position = 0usize;
    while position + hop <= sample_count {
        starts.push(position);
        position += hop;
    }
    starts
}

/// Where the model lives and how hard to look.
#[derive(Debug, Clone)]
pub struct ToneOptions {
    /// Directory holding `model.int8.onnx` and `class_labels_indices.csv`.
    pub model_dir: std::path::PathBuf,
    pub threshold: f32,
    pub window_secs: f64,
    pub hop_secs: f64,
    /// Threads the tagger may use. `None` lets it choose.
    pub threads: Option<i32>,
}

/// The directory name the model ships under, and the one `scripts/models.ps1` creates.
pub const MODEL_DIR_NAME: &str = "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15";

impl Default for ToneOptions {
    fn default() -> Self {
        Self {
            model_dir: std::path::PathBuf::from("models").join(MODEL_DIR_NAME),
            threshold: DEFAULT_THRESHOLD,
            window_secs: WINDOW_SECS,
            hop_secs: HOP_SECS,
            threads: Some(4),
        }
    }
}

impl ToneOptions {
    /// The two files the tagger needs, in the order it wants them.
    pub fn model_files(&self) -> (std::path::PathBuf, std::path::PathBuf) {
        (
            self.model_dir.join("model.int8.onnx"),
            self.model_dir.join("class_labels_indices.csv"),
        )
    }
}

#[cfg(feature = "tone")]
mod tagger {
    use std::ffi::{CStr, CString};

    use super::{LaughClass, SPEECH_CLASS, ToneOptions, WindowScore};
    use crate::error::{Error, Result};

    /// Classes asked for per window. The tagger sorts its output by probability, and the
    /// five laugh classes are usually nowhere near the top, so there is no shortcut:
    /// take the whole list and pick out the ones that matter.
    const TOP_K: i32 = 527;

    /// Check the label file before handing it to sherpa-onnx.
    ///
    /// This is not belt and braces. sherpa-onnx parses `class_labels_indices.csv` itself
    /// and, on a line it cannot read or a class count that disagrees with the model, calls
    /// `exit()` rather than returning an error — which would take the whole process down
    /// while the batch pass is holding a transcript that has not been written yet. Every
    /// caller here runs the tone pass after transcription and before the files are saved,
    /// so that would cost minutes of decoding and produce nothing.
    ///
    /// A half-extracted archive leaves exactly this: a file of non-zero length whose last
    /// row is cut in half. Checking it here turns that into an ordinary error, and the
    /// transcript still gets written.
    fn check_labels(path: &std::path::Path) -> Result<()> {
        let text = std::fs::read_to_string(path)
            .map_err(|error| Error::Tone(format!("could not read {}: {error}", path.display())))?;
        let complain = |what: String| {
            Err(Error::Tone(format!(
                "{} is not the expected label file ({what}). Download it again with \
                 scripts\\tone-model.ps1",
                path.display()
            )))
        };

        let mut lines = text.lines();
        match lines.next() {
            Some(header) if header.starts_with("index,mid,") => {}
            Some(other) => return complain(format!("unexpected header {other:?}")),
            None => return complain("the file is empty".into()),
        }

        let mut count = 0usize;
        for (row, line) in lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            // Every row is `index,mid,"display name"`, and the index counts from zero.
            let Some((index, rest)) = line.split_once(',') else {
                return complain(format!("row {row} has no comma"));
            };
            if index.trim().parse::<usize>() != Ok(row) {
                return complain(format!("row {row} starts with {index:?}"));
            }
            if !rest.contains('"') {
                return complain(format!("row {row} has no quoted name: {line:?}"));
            }
            count += 1;
        }

        if count != TOP_K as usize {
            return complain(format!("{count} classes, expected {TOP_K}"));
        }
        // The thresholds this crate ships were measured against these exact classes. A
        // label file listing different ones is a different model wearing the same name.
        for class in LaughClass::ALL {
            if !text.contains(class.audioset_name()) {
                return complain(format!("no {:?} class", class.audioset_name()));
            }
        }
        Ok(())
    }

    fn c_path(path: &std::path::Path) -> Result<CString> {
        CString::new(path.to_string_lossy().as_bytes()).map_err(|_| {
            Error::Tone(format!(
                "path is not usable as a C string: {}",
                path.display()
            ))
        })
    }

    /// A loaded tagger. Loading costs about as much as scoring a minute of audio, so
    /// hold one and reuse it across every track in a run.
    ///
    /// The handle is a raw pointer into the sherpa-onnx C API, which is why this type is
    /// neither `Send` nor `Sync`: it stays on the thread that made it.
    pub struct ToneTagger {
        handle: *const sherpa_rs_sys::SherpaOnnxAudioTagging,
        options: ToneOptions,
    }

    impl ToneTagger {
        pub fn load(options: ToneOptions) -> Result<Self> {
            let (model, labels) = options.model_files();
            for path in [&model, &labels] {
                if !path.exists() {
                    return Err(Error::Tone(format!(
                        "tone model file not found: {}",
                        path.display()
                    )));
                }
            }

            check_labels(&labels)?;

            // Every CString must outlive the call below, which copies nothing.
            let model = c_path(&model)?;
            let labels = c_path(&labels)?;
            let provider = CString::new("cpu").expect("literal has no interior nul");
            let empty = CString::new("").expect("literal has no interior nul");

            let config = sherpa_rs_sys::SherpaOnnxAudioTaggingConfig {
                model: sherpa_rs_sys::SherpaOnnxAudioTaggingModelConfig {
                    zipformer: sherpa_rs_sys::SherpaOnnxOfflineZipformerAudioTaggingModelConfig {
                        model: model.as_ptr(),
                    },
                    // The CED model is the other option the API accepts. Measured worse
                    // than zipformer at matched precision, so it is never loaded.
                    ced: empty.as_ptr(),
                    num_threads: options.threads.unwrap_or(4),
                    debug: 0,
                    provider: provider.as_ptr(),
                },
                labels: labels.as_ptr(),
                top_k: TOP_K,
            };

            // SAFETY: config points at live CStrings for the duration of the call, and
            // the C side copies what it needs out of them.
            let handle = unsafe { sherpa_rs_sys::SherpaOnnxCreateAudioTagging(&config) };
            if handle.is_null() {
                return Err(Error::Tone(
                    "sherpa-onnx refused to create the tagger; check the model files".into(),
                ));
            }
            Ok(Self { handle, options })
        }

        pub fn options(&self) -> &ToneOptions {
            &self.options
        }

        /// Score one track, window by window.
        ///
        /// Windowing matches the research script exactly, including the trailing
        /// condition: a window is scored while at least one hop of audio remains, and
        /// the last one is zero padded to full length. The measured thresholds only
        /// mean anything against this windowing.
        ///
        /// Audio at any other rate is converted to [`crate::TARGET_SAMPLE_RATE`] first,
        /// and that is not a convenience. Handing the tagger 48 kHz audio and letting it
        /// resample internally scores the same content measurably higher — enough, on a
        /// track measured during this work, to invent an episode at the shipping
        /// threshold. Every number in `research/tone/README.md` was measured at 16 kHz,
        /// so 16 kHz is what the tagger gets.
        pub fn tag_track(&mut self, samples: &[f32], rate: u32) -> Result<Vec<WindowScore>> {
            if rate == 0 {
                return Err(Error::Tone("sample rate of zero".into()));
            }

            let converted;
            let (samples, rate) = if rate == crate::TARGET_SAMPLE_RATE {
                (samples, rate)
            } else {
                converted =
                    crate::resample::resample_mono(samples, rate, crate::TARGET_SAMPLE_RATE)
                        .map_err(|error| {
                            Error::Tone(format!("could not convert to 16 kHz: {error}"))
                        })?;
                (converted.as_slice(), crate::TARGET_SAMPLE_RATE)
            };

            let window = (self.options.window_secs * f64::from(rate)) as usize;
            if window == 0 {
                return Err(Error::Tone("window rounds down to no samples".into()));
            }
            let starts = super::window_starts(
                samples.len(),
                rate,
                self.options.window_secs,
                self.options.hop_secs,
            );

            let mut scores = Vec::with_capacity(starts.len());
            let mut chunk = vec![0.0f32; window];
            for position in starts {
                let end = (position + window).min(samples.len());
                let taken = end - position;
                chunk[..taken].copy_from_slice(&samples[position..end]);
                chunk[taken..].fill(0.0);

                let (speech, laugh, class) = self.score_window(&chunk, rate)?;
                scores.push(WindowScore {
                    start_secs: position as f64 / f64::from(rate),
                    end_secs: (position + window) as f64 / f64::from(rate),
                    speech,
                    laugh,
                    class,
                });
            }
            Ok(scores)
        }

        /// One window through the tagger.
        ///
        /// The stream is per window by design: it carries the accepted waveform, and
        /// reusing one would mean scoring the whole track as a single sound.
        fn score_window(&self, chunk: &[f32], rate: u32) -> Result<(f32, f32, LaughClass)> {
            // SAFETY: handle is non-null for the life of self. The stream and the result
            // array are both freed on every path out of this function, including the
            // early return, which is why the reads happen before any `?`.
            unsafe {
                let stream = sherpa_rs_sys::SherpaOnnxAudioTaggingCreateOfflineStream(self.handle);
                if stream.is_null() {
                    return Err(Error::Tone("sherpa-onnx returned no stream".into()));
                }
                sherpa_rs_sys::SherpaOnnxAcceptWaveformOffline(
                    stream,
                    rate as i32,
                    chunk.as_ptr(),
                    chunk.len() as i32,
                );
                let results =
                    sherpa_rs_sys::SherpaOnnxAudioTaggingCompute(self.handle, stream, TOP_K);
                if results.is_null() {
                    sherpa_rs_sys::SherpaOnnxDestroyOfflineStream(stream);
                    return Err(Error::Tone("sherpa-onnx returned no results".into()));
                }

                let mut speech = 0.0f32;
                let mut laugh = 0.0f32;
                let mut class = LaughClass::default();
                for index in 0..TOP_K as usize {
                    let event = *results.add(index);
                    // Stop at a null rather than stepping over it. If the C side ever
                    // returns fewer entries than asked for and terminates the array,
                    // carrying on would read past the end of the allocation.
                    if event.is_null() {
                        break;
                    }
                    let name = CStr::from_ptr((*event).name).to_string_lossy();
                    let probability = (*event).prob;
                    if name == SPEECH_CLASS {
                        speech = probability;
                        continue;
                    }
                    if probability > laugh
                        && let Some(found) = LaughClass::ALL
                            .into_iter()
                            .find(|candidate| candidate.audioset_name() == name)
                    {
                        laugh = probability;
                        class = found;
                    }
                }

                sherpa_rs_sys::SherpaOnnxAudioTaggingFreeResults(results);
                sherpa_rs_sys::SherpaOnnxDestroyOfflineStream(stream);
                Ok((speech, laugh, class))
            }
        }
    }

    impl Drop for ToneTagger {
        fn drop(&mut self) {
            // SAFETY: handle came from SherpaOnnxCreateAudioTagging and is destroyed once.
            unsafe { sherpa_rs_sys::SherpaOnnxDestroyAudioTagging(self.handle) };
        }
    }
}

#[cfg(feature = "tone")]
pub use tagger::ToneTagger;

/// Run the tone pass over every finished track and return what it heard.
///
/// One tagger for the whole run, one stream per window. Tracks are scored in order and
/// the events come back on one list, already sorted by time, ready for
/// [`crate::merge::with_events`].
///
/// Failing here is not fatal to a recording. The caller is expected to log the error and
/// write the transcript without events rather than lose the words as well — a transcript
/// with no laughter in it is a smaller loss than no transcript.
/// `cancel` is polled between tracks. Setting it makes this return
/// [`crate::Error::Cancelled`], the same way the speech pass reports being stopped.
#[cfg(feature = "tone")]
pub fn tag_tracks(
    tracks: &[crate::TrackAudio<'_>],
    options: ToneOptions,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> crate::error::Result<Vec<crate::merge::LaughEvent>> {
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));

    let threshold = options.threshold;
    let started = Instant::now();
    if cancelled() {
        return Err(crate::error::Error::Cancelled);
    }
    let mut tagger = ToneTagger::load(options)?;
    let mut events = Vec::new();

    for track in tracks {
        // Between tracks rather than between windows: a window is a few milliseconds, and
        // a track is where the minutes are.
        if cancelled() {
            return Err(crate::error::Error::Cancelled);
        }
        let track_started = Instant::now();
        let scores = tagger.tag_track(track.samples, crate::TARGET_SAMPLE_RATE)?;
        let found = episodes(&scores, threshold);

        tracing::debug!(
            track = track.name,
            seconds = track.samples.len() as f64 / f64::from(crate::TARGET_SAMPLE_RATE),
            windows = scores.len(),
            episodes = found.len(),
            elapsed_secs = track_started.elapsed().as_secs_f64(),
            "tone pass finished a track"
        );

        events.extend(found.into_iter().map(|episode| crate::merge::LaughEvent {
            speaker: track.name.to_string(),
            event: crate::merge::EventKind::Laughter,
            start_secs: episode.start_secs,
            end_secs: episode.end_secs,
            peak: episode.peak,
            class: episode.class,
        }));
    }

    events.sort_by(|a, b| a.start_secs.total_cmp(&b.start_secs));
    tracing::info!(
        tracks = tracks.len(),
        events = events.len(),
        threshold,
        elapsed_secs = started.elapsed().as_secs_f64(),
        "tone pass complete"
    );
    Ok(events)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Windows as the tagger emits them: two seconds long, one second apart.
    fn windows(laughs: &[f32]) -> Vec<WindowScore> {
        laughs
            .iter()
            .enumerate()
            .map(|(index, &laugh)| WindowScore {
                start_secs: index as f64,
                end_secs: index as f64 + WINDOW_SECS,
                speech: 0.0,
                laugh,
                class: LaughClass::Laughter,
            })
            .collect()
    }

    #[test]
    fn silence_produces_no_episodes() {
        assert!(episodes(&windows(&[0.0, 0.01, 0.02, 0.0]), DEFAULT_THRESHOLD).is_empty());
    }

    #[test]
    fn one_window_over_the_threshold_is_one_episode() {
        let found = episodes(&windows(&[0.0, 0.4, 0.0]), DEFAULT_THRESHOLD);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].start_secs, 1.0);
        assert_eq!(found[0].end_secs, 3.0);
        assert_eq!(found[0].peak, 0.4);
    }

    #[test]
    fn overlapping_windows_merge_into_one_episode() {
        let found = episodes(&windows(&[0.2, 0.5, 0.3]), DEFAULT_THRESHOLD);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].start_secs, 0.0);
        assert_eq!(found[0].end_secs, 4.0);
    }

    #[test]
    fn peak_and_class_come_from_the_loudest_window() {
        let mut scores = windows(&[0.2, 0.8, 0.3]);
        scores[1].class = LaughClass::BellyLaugh;
        let found = episodes(&scores, DEFAULT_THRESHOLD);
        assert_eq!(found[0].peak, 0.8);
        assert_eq!(found[0].peak_at_secs, 1.0);
        assert_eq!(found[0].class, LaughClass::BellyLaugh);
    }

    #[test]
    fn a_quiet_window_splits_a_run_in_two() {
        let found = episodes(&windows(&[0.4, 0.0, 0.4]), DEFAULT_THRESHOLD);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].start_secs, 0.0);
        assert_eq!(found[1].start_secs, 2.0);
    }

    #[test]
    fn a_run_still_open_at_the_end_is_kept() {
        let found = episodes(&windows(&[0.0, 0.3, 0.3]), DEFAULT_THRESHOLD);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].end_secs, 4.0);
    }

    #[test]
    fn the_threshold_is_inclusive() {
        assert_eq!(
            episodes(&windows(&[DEFAULT_THRESHOLD]), DEFAULT_THRESHOLD).len(),
            1
        );
    }

    #[test]
    fn raising_the_threshold_can_only_lose_detected_time() {
        // The count of episodes is NOT monotonic — see the test below — but the seconds
        // they cover is: a window that fails a higher threshold failed a lower one too.
        let scores = windows(&[0.05, 0.2, 0.0, 0.6, 0.1, 0.0, 0.3]);
        let covered = |threshold| {
            episodes(&scores, threshold)
                .iter()
                .map(|e| e.end_secs - e.start_secs)
                .sum::<f64>()
        };
        let (low, high) = (covered(0.05), covered(0.5));
        assert!(low >= high, "{low}s covered at 0.05, {high}s at 0.5");
    }

    #[test]
    fn raising_the_threshold_can_split_one_episode_into_two() {
        // Worth pinning because it is counter-intuitive: a dip between two louder windows
        // is above a low threshold, joining them into one run, and below a high one,
        // which cuts the run in half. So a stricter threshold can report MORE episodes.
        let scores = windows(&[0.6, 0.1, 0.6]);
        assert_eq!(episodes(&scores, 0.05).len(), 1, "the dip joins them");
        assert_eq!(episodes(&scores, 0.5).len(), 2, "the dip splits them");
    }

    #[test]
    fn disjoint_windows_do_not_merge() {
        // Not how the tagger windows audio, but the merge rule has to hold anyway.
        let scores = vec![
            WindowScore {
                start_secs: 0.0,
                end_secs: 2.0,
                speech: 0.0,
                laugh: 0.5,
                class: LaughClass::Laughter,
            },
            WindowScore {
                start_secs: 9.0,
                end_secs: 11.0,
                speech: 0.0,
                laugh: 0.5,
                class: LaughClass::Laughter,
            },
        ];
        assert_eq!(episodes(&scores, DEFAULT_THRESHOLD).len(), 2);
    }

    #[test]
    fn speech_is_the_loudest_in_the_run() {
        let mut scores = windows(&[0.3, 0.3]);
        scores[0].speech = 0.1;
        scores[1].speech = 0.9;
        assert_eq!(episodes(&scores, DEFAULT_THRESHOLD)[0].speech, 0.9);
    }

    #[test]
    fn windows_are_produced_while_a_hop_of_audio_remains() {
        // Ten seconds at 16 kHz: a window starts every second from 0 s to 9 s. The one at
        // 9 s has only one second of audio left and is zero padded; a window at 10 s
        // would have none, so it is not produced.
        let starts = window_starts(10 * 16_000, 16_000, WINDOW_SECS, HOP_SECS);
        assert_eq!(starts.len(), 10);
        assert_eq!(starts[0], 0);
        assert_eq!(*starts.last().unwrap(), 9 * 16_000);
    }

    #[test]
    fn windowing_is_the_same_shape_at_any_rate() {
        for rate in [8_000, 16_000, 44_100, 48_000] {
            let starts = window_starts(10 * rate as usize, rate, WINDOW_SECS, HOP_SECS);
            assert_eq!(starts.len(), 10, "rate {rate}");
        }
    }

    #[test]
    fn audio_shorter_than_a_hop_produces_nothing() {
        assert!(window_starts(8_000, 16_000, WINDOW_SECS, HOP_SECS).is_empty());
        assert!(window_starts(0, 16_000, WINDOW_SECS, HOP_SECS).is_empty());
    }

    #[test]
    fn a_degenerate_hop_produces_nothing_rather_than_hanging() {
        assert!(window_starts(16_000, 16_000, WINDOW_SECS, 0.0).is_empty());
    }

    #[test]
    fn class_names_match_the_research_columns() {
        let columns: Vec<_> = LaughClass::ALL.iter().map(|c| c.column()).collect();
        assert_eq!(
            columns,
            ["laughter", "giggle", "snicker", "belly_laugh", "chuckle"]
        );
    }

    #[test]
    fn class_serialises_as_its_column_name() {
        let json = serde_json::to_string(&LaughClass::BellyLaugh).unwrap();
        assert_eq!(json, "\"belly_laugh\"");
    }
}
