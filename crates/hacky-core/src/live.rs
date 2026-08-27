//! Live transcription while a session is still recording.
//!
//! This is the preview pass. It exists so there is something to read while the recording
//! is still running, not because it is the best transcript available. Whisper conditions on text it
//! has already produced, so a whole track handed over at once beats the same audio in
//! slices, and the batch pass in [`crate::transcribe`] is what replaces this once
//! recording stops.
//!
//! Two details matter more than they look.
//!
//! **Windows are cut at quiet points.** Slicing every N seconds regardless of content
//! chops words in half, and Whisper does not recover the halves. The tap looks for the
//! quietest stretch near the end of a window and cuts there instead.
//!
//! **Silence is never sent to the model.** Whisper hallucinates on silence, confidently
//! producing things like "Thank you." or a subtitle credit over a track with nothing on
//! it. A loopback track is silent most of the time by nature, so a window below the noise
//! gate is skipped outright rather than transcribed and filtered afterwards.

use std::sync::{Arc, Mutex};

use crate::TARGET_SAMPLE_RATE;
use crate::error::Result;
use crate::resample::StreamingResampler;
use crate::timeline::SampleSink;

/// Shortest window worth sending to the model.
///
/// This is the floor on how far behind real time the preview runs, since nothing
/// can be shown until this much audio exists. Too short and there is not enough context
/// for the model to resolve a phrase; too long and the preview stops feeling live. Three
/// seconds is roughly a spoken clause.
pub const MIN_WINDOW_SECS: f64 = 3.0;
/// Longest window to accumulate before cutting regardless of where the quiet points are.
pub const MAX_WINDOW_SECS: f64 = 12.0;
/// Fraction at the end of a window to search for a cut point.
const CUT_SEARCH_FRACTION: f64 = 0.3;
/// Width of the quiet stretch to look for, in seconds.
const CUT_PROBE_SECS: f64 = 0.12;
/// RMS below which a window is treated as silence and skipped.
pub const SILENCE_RMS: f32 = 0.003;
/// Most audio to leave waiting for the model before the oldest is discarded.
///
/// The preview only stays a preview if it cannot cost anything. A model slower than real
/// time — large-v3, or any model on the CPU backend — otherwise grows this for the whole
/// session and then holds the stop button until the entire backlog has been transcribed.
/// Two minutes is far more than a healthy preview ever accumulates, so reaching it means
/// the preview has already lost, and the batch pass reads the audio from disk regardless.
pub const MAX_PENDING_SECS: f64 = 120.0;

/// One provisional line of transcript.
#[derive(Debug, Clone)]
pub struct LiveSegment {
    pub track: String,
    pub start_secs: f64,
    pub end_secs: f64,
    pub text: String,
    /// The model's confidence in the line, 0 to 1. See [`crate::merge::confidence_of`].
    pub confidence: f64,
}

struct Buffer {
    /// Audio at [`TARGET_SAMPLE_RATE`] that has not been handed to the model yet.
    ///
    /// Only the pending tail is kept. Retaining the whole session here would put every
    /// track back in memory in full, which is the thing streaming to disk exists to avoid,
    /// and a preview has no use for audio it has already transcribed.
    pending: Vec<f32>,
    /// Samples already handed out and dropped, so positions stay absolute.
    consumed: usize,
    resampler: StreamingResampler,
    finished: bool,
    /// Samples discarded because the preview fell behind. Counted, not silently lost.
    dropped: usize,
    /// Whether falling behind has already been reported, so it is said once per track.
    warned: bool,
}

impl Buffer {
    /// Enforce the promise the `pending` doc makes: only the tail is kept.
    ///
    /// Dropping the oldest audio is the right trade here. The preview is expendable and
    /// the recording on disk is not, so when the model cannot keep up the preview skips
    /// ahead rather than growing without limit and blocking the stop button. `consumed`
    /// advances by exactly what was discarded, so the windows that follow still report
    /// their true position in the session.
    fn trim_to_cap(&mut self) {
        let max_pending = (MAX_PENDING_SECS * TARGET_SAMPLE_RATE as f64) as usize;
        if self.pending.len() <= max_pending {
            return;
        }

        let excess = self.pending.len() - max_pending;
        self.pending.drain(..excess);
        self.consumed += excess;
        self.dropped += excess;

        if !self.warned {
            self.warned = true;
            tracing::warn!(
                cap_secs = MAX_PENDING_SECS,
                "live transcription has fallen behind real time; discarding the oldest \
                 preview audio. the recording and the batch transcript are unaffected"
            );
        }
    }
}

/// Sink half. Attach to a track's timeline alongside the disk writer.
pub struct LiveTap {
    shared: Arc<Mutex<Buffer>>,
    /// Reused so filling a long silence does not allocate on every call.
    silence: Vec<f32>,
}

/// Reader half. Hand to the transcription worker.
///
/// Cloneable so a session can keep one and hand another to the worker.
#[derive(Clone)]
pub struct LiveSource {
    name: String,
    shared: Arc<Mutex<Buffer>>,
}

/// Create a tap and source pair for a track recorded at `sample_rate`.
pub fn tap(name: impl Into<String>, sample_rate: u32) -> Result<(LiveTap, LiveSource)> {
    let shared = Arc::new(Mutex::new(Buffer {
        pending: Vec::new(),
        consumed: 0,
        resampler: StreamingResampler::new(sample_rate, TARGET_SAMPLE_RATE)?,
        finished: false,
        dropped: 0,
        warned: false,
    }));

    Ok((
        LiveTap {
            shared: Arc::clone(&shared),
            silence: vec![0.0; 8_192],
        },
        LiveSource {
            name: name.into(),
            shared,
        },
    ))
}

impl SampleSink for LiveTap {
    fn write_silence(&mut self, frames: usize) -> Result<()> {
        // Silence still has to pass through the resampler, otherwise the live timeline
        // drifts away from the recorded one and the preview timestamps stop matching.
        //
        // Locked once for the whole run rather than once per block: filling a long
        // silence takes thousands of blocks, and each one was a separate lock round trip
        // on a real-time capture thread.
        let Ok(mut buffer) = self.shared.lock() else {
            return Ok(());
        };
        let mut remaining = frames;
        while remaining > 0 {
            let take = remaining.min(self.silence.len());
            let Buffer {
                pending, resampler, ..
            } = &mut *buffer;
            resampler.push(&self.silence[..take], pending)?;
            remaining -= take;
        }
        buffer.trim_to_cap();
        Ok(())
    }

    fn write(&mut self, samples: &[f32]) -> Result<()> {
        let Ok(mut buffer) = self.shared.lock() else {
            return Ok(());
        };
        // Resampled straight into the pending buffer. A scratch Vec here allocated on
        // every packet, on a thread that must not be doing avoidable work.
        let Buffer {
            pending, resampler, ..
        } = &mut *buffer;
        resampler.push(samples, pending)?;
        buffer.trim_to_cap();
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        let Ok(mut buffer) = self.shared.lock() else {
            return Ok(());
        };
        let Buffer {
            pending, resampler, ..
        } = &mut *buffer;
        resampler.finish(pending)?;
        buffer.finished = true;
        Ok(())
    }
}

impl Drop for LiveTap {
    fn drop(&mut self) {
        // The live worker runs until every source reports itself drained, and drained
        // requires `finished`, which only `finish()` sets — and `finish()` is reached
        // only after the capture loop exits cleanly. A capture thread that fails part way
        // through (an unplugged device) drops its sinks without ever getting there, so
        // the worker would wait for a flag that can no longer be set, and the join in
        // LiveTranscriber::drop would never return. Setting it here bounds that wait.
        if let Ok(mut buffer) = self.shared.lock() {
            buffer.finished = true;
        }
    }
}

/// A window of audio ready to transcribe.
pub struct Window {
    /// Position of the first sample within the session, in seconds.
    pub offset_secs: f64,
    pub samples: Vec<f32>,
    /// True when the window is quiet enough that transcribing it would invite
    /// hallucination. The caller should advance past it without calling the model.
    pub is_silent: bool,
}

impl LiveSource {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Take the next window if enough audio has accumulated.
    ///
    /// Returns `None` when there is not yet a window's worth and the track is still
    /// running. Once the track has finished, whatever is left is returned regardless of
    /// length so the tail is not lost.
    pub fn take_window(&self) -> Option<Window> {
        let Ok(mut buffer) = self.shared.lock() else {
            return None;
        };

        let available = buffer.pending.len();
        let min_samples = (MIN_WINDOW_SECS * TARGET_SAMPLE_RATE as f64) as usize;
        let max_samples = (MAX_WINDOW_SECS * TARGET_SAMPLE_RATE as f64) as usize;

        if available == 0 {
            return None;
        }
        if available < min_samples && !buffer.finished {
            return None;
        }

        let take = if buffer.finished && available <= max_samples {
            available
        } else {
            choose_cut(&buffer.pending[..available.min(max_samples)])
        };

        // The window is removed rather than merely marked, so memory tracks what is still
        // waiting to be transcribed instead of the length of the session.
        let samples: Vec<f32> = buffer.pending.drain(..take).collect();
        let offset_secs = buffer.consumed as f64 / TARGET_SAMPLE_RATE as f64;
        buffer.consumed += take;

        Some(Window {
            offset_secs,
            is_silent: rms(&samples) < SILENCE_RMS,
            samples,
        })
    }

    /// True once the track has stopped and everything has been handed out.
    pub fn is_drained(&self) -> bool {
        self.shared
            .lock()
            .map(|buffer| buffer.finished && buffer.pending.is_empty())
            .unwrap_or(true)
    }

    /// Samples still waiting to be transcribed. Used to check the preview is keeping up.
    pub fn pending_secs(&self) -> f64 {
        self.shared
            .lock()
            .map(|buffer| buffer.pending.len() as f64 / TARGET_SAMPLE_RATE as f64)
            .unwrap_or(0.0)
    }
}

/// Pick a cut point near the end of `window`, preferring the quietest stretch.
///
/// Cutting mid-word costs both halves, so this trades a little window length for a much
/// better chance of landing in a pause.
fn choose_cut(window: &[f32]) -> usize {
    let probe = ((CUT_PROBE_SECS * TARGET_SAMPLE_RATE as f64) as usize).max(1);
    if window.len() <= probe * 2 {
        return window.len();
    }

    let search_start = window.len() - (window.len() as f64 * CUT_SEARCH_FRACTION) as usize;
    let search_start = search_start.max(probe);

    let mut best = window.len();
    let mut best_energy = f32::MAX;

    let mut position = search_start;
    while position + probe <= window.len() {
        let energy = rms(&window[position..position + probe]);
        if energy < best_energy {
            best_energy = energy;
            best = position + probe / 2;
        }
        position += probe;
    }

    best
}

/// Whether a buffer is quiet enough that transcribing it would invite hallucination.
pub fn is_silent(samples: &[f32]) -> bool {
    rms(samples) < SILENCE_RMS
}

/// Frame size used when scanning a track for speech, in seconds.
const VAD_FRAME_SECS: f64 = 0.02;
/// Silence shorter than this stays inside a region rather than splitting it.
///
/// This is a direct trade against transcription quality. Whisper conditions on the text it
/// has already produced, so every split throws that context away and the model starts
/// cold. Splitting only on clear breaks keeps regions long enough to carry context, while
/// still anchoring each one to a position measured from the audio.
const VAD_JOIN_GAP_SECS: f64 = 1.5;
/// Regions shorter than this are noise rather than speech.
const VAD_MIN_REGION_SECS: f64 = 0.3;
/// Audio kept either side of a region, so a quiet first consonant is not clipped.
pub const VAD_PADDING_SECS: f64 = 0.2;

/// Find the stretches of a track that actually contain speech.
///
/// This exists because Whisper's timestamps cannot be trusted to locate speech within a
/// track: given a file that is silent for two seconds and then spoken, it reports the
/// speech as starting at zero. For a single track that hardly matters, but the merged transcript
/// is assembled by sorting segments from several tracks by start time, so a collapsed
/// silence puts the wrong track first.
///
/// Transcribing each region separately and telling the model where the region began
/// anchors every segment to a position measured from the audio rather than inferred by the
/// model. Skipping the silence between regions is a useful side effect: it is faster, and
/// silence is what makes Whisper hallucinate.
///
/// Returns `(start_sample, end_sample)` pairs.
pub fn speech_regions(samples: &[f32], sample_rate: u32) -> Vec<(usize, usize)> {
    let frame = ((VAD_FRAME_SECS * sample_rate as f64) as usize).max(1);
    if samples.len() < frame {
        return if is_silent(samples) {
            Vec::new()
        } else {
            vec![(0, samples.len())]
        };
    }

    let join_gap = (VAD_JOIN_GAP_SECS * sample_rate as f64) as usize;
    let min_region = (VAD_MIN_REGION_SECS * sample_rate as f64) as usize;
    let padding = (VAD_PADDING_SECS * sample_rate as f64) as usize;

    let mut regions: Vec<(usize, usize)> = Vec::new();
    let mut current: Option<(usize, usize)> = None;

    for (index, chunk) in samples.chunks(frame).enumerate() {
        let start = index * frame;
        let loud = rms(chunk) >= SILENCE_RMS;

        match (&mut current, loud) {
            (Some(region), true) => region.1 = start + chunk.len(),
            (Some(region), false) => {
                // Only close the region once the silence has run long enough to be a real
                // break rather than a pause between words.
                if start.saturating_sub(region.1) >= join_gap {
                    regions.push(*region);
                    current = None;
                }
            }
            (None, true) => current = Some((start, start + chunk.len())),
            (None, false) => {}
        }
    }
    if let Some(region) = current {
        regions.push(region);
    }

    regions
        .into_iter()
        .filter(|(start, end)| end - start >= min_region)
        .map(|(start, end)| {
            (
                start.saturating_sub(padding),
                (end + padding).min(samples.len()),
            )
        })
        .collect()
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|s| (*s as f64) * (*s as f64)).sum();
    (sum / samples.len() as f64).sqrt() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speech(len: usize) -> Vec<f32> {
        (0..len).map(|i| ((i as f32) * 0.05).sin() * 0.4).collect()
    }

    #[test]
    fn nothing_is_offered_until_a_window_has_accumulated() {
        let (mut tap, source) = tap("Track A", TARGET_SAMPLE_RATE).unwrap();
        tap.write(&speech(TARGET_SAMPLE_RATE as usize)).unwrap(); // 1 second

        assert!(source.take_window().is_none());
    }

    #[test]
    fn a_full_window_is_offered_with_its_offset() {
        let (mut tap, source) = tap("Track A", TARGET_SAMPLE_RATE).unwrap();
        tap.write(&speech(TARGET_SAMPLE_RATE as usize * 8)).unwrap();

        let first = source.take_window().expect("a window should be ready");
        assert_eq!(first.offset_secs, 0.0);
        assert!(!first.is_silent);

        // The next window continues where the first stopped.
        tap.write(&speech(TARGET_SAMPLE_RATE as usize * 8)).unwrap();
        let second = source
            .take_window()
            .expect("a second window should be ready");
        assert!(second.offset_secs > 0.0);
        assert_eq!(
            second.offset_secs,
            first.samples.len() as f64 / TARGET_SAMPLE_RATE as f64
        );
    }

    #[test]
    fn a_silent_window_is_flagged_rather_than_transcribed() {
        let (mut tap, source) = tap("Track B", TARGET_SAMPLE_RATE).unwrap();
        tap.write_silence(TARGET_SAMPLE_RATE as usize * 8).unwrap();

        let window = source
            .take_window()
            .expect("silence still produces a window");
        assert!(
            window.is_silent,
            "a silent window must be flagged so it skips the model"
        );
    }

    #[test]
    fn the_tail_is_released_once_the_track_finishes() {
        let (mut tap, source) = tap("Track A", TARGET_SAMPLE_RATE).unwrap();
        // Less than a full window, so nothing is offered while recording.
        tap.write(&speech(TARGET_SAMPLE_RATE as usize * 2)).unwrap();
        assert!(source.take_window().is_none());

        tap.finish().unwrap();
        let tail = source
            .take_window()
            .expect("the tail must survive the stop");
        assert!(!tail.samples.is_empty());
        assert!(source.is_drained());
    }

    /// Build a track with speech in known places, so region detection can be checked
    /// against the truth rather than against whatever a model reports.
    fn track_with_speech_at(spans: &[(f64, f64)], total_secs: f64) -> Vec<f32> {
        let rate = TARGET_SAMPLE_RATE as f64;
        let mut samples = vec![0.0f32; (total_secs * rate) as usize];
        for (start, end) in spans {
            let from = (start * rate) as usize;
            let to = ((end * rate) as usize).min(samples.len());
            for (index, sample) in samples[from..to].iter_mut().enumerate() {
                *sample = ((index as f32) * 0.05).sin() * 0.4;
            }
        }
        samples
    }

    /// Memory must track what is still waiting to be transcribed, not the length of the
    /// session. Holding the whole session here would undo the point of streaming the
    /// recording to disk.
    #[test]
    fn consumed_audio_does_not_accumulate() {
        let (mut tap, source) = tap("Track A", TARGET_SAMPLE_RATE).unwrap();

        // Ten minutes of audio, drained as it arrives.
        for _ in 0..60 {
            tap.write(&speech(TARGET_SAMPLE_RATE as usize * 10))
                .unwrap();
            while source.take_window().is_some() {}
        }

        // Whatever is left is one window's worth of tail, not ten minutes.
        assert!(
            source.pending_secs() < MAX_WINDOW_SECS,
            "pending audio grew to {}s",
            source.pending_secs()
        );
    }

    #[test]
    fn offsets_stay_absolute_after_windows_are_dropped() {
        let (mut tap, source) = tap("Track A", TARGET_SAMPLE_RATE).unwrap();
        tap.write(&speech(TARGET_SAMPLE_RATE as usize * 30))
            .unwrap();

        let mut last_end = 0.0;
        while let Some(window) = source.take_window() {
            // Each window must report where it sits in the session, not where it sits in
            // the buffer that is left.
            assert!(
                (window.offset_secs - last_end).abs() < 0.001,
                "window at {}s should follow the previous one ending at {last_end}s",
                window.offset_secs
            );
            last_end = window.offset_secs + window.samples.len() as f64 / TARGET_SAMPLE_RATE as f64;
        }
        assert!(last_end > 25.0, "only reached {last_end}s of 30s");
    }

    #[test]
    fn a_silent_track_has_no_speech_regions() {
        let samples = vec![0.0f32; TARGET_SAMPLE_RATE as usize * 5];
        assert!(speech_regions(&samples, TARGET_SAMPLE_RATE).is_empty());
    }

    /// The case that motivated this: speech that starts partway through a track must be
    /// reported at its real position, because the merged transcript is ordered by these times.
    #[test]
    fn speech_after_a_silent_opening_is_located_correctly() {
        let samples = track_with_speech_at(&[(2.2, 4.7)], 6.0);
        let regions = speech_regions(&samples, TARGET_SAMPLE_RATE);

        assert_eq!(regions.len(), 1);
        let start_secs = regions[0].0 as f64 / TARGET_SAMPLE_RATE as f64;
        assert!(
            (start_secs - 2.2).abs() < 0.3,
            "region started at {start_secs}s, expected about 2.2s"
        );
    }

    #[test]
    fn a_long_pause_splits_into_separate_regions() {
        let samples = track_with_speech_at(&[(0.5, 2.0), (5.0, 6.5)], 8.0);
        let regions = speech_regions(&samples, TARGET_SAMPLE_RATE);

        assert_eq!(regions.len(), 2, "a three second gap is a real break");
    }

    #[test]
    fn a_breath_length_pause_does_not_split_a_sentence() {
        // A quarter second gap is a breath inside continuous speech, not a real break.
        let samples = track_with_speech_at(&[(0.5, 2.0), (2.25, 4.0)], 5.0);
        let regions = speech_regions(&samples, TARGET_SAMPLE_RATE);

        assert_eq!(
            regions.len(),
            1,
            "a short pause must stay inside one region"
        );
    }

    #[test]
    fn a_brief_click_is_not_treated_as_speech() {
        let samples = track_with_speech_at(&[(1.0, 1.05)], 4.0);
        assert!(speech_regions(&samples, TARGET_SAMPLE_RATE).is_empty());
    }

    #[test]
    fn the_cut_lands_in_the_quiet_stretch() {
        // Loud, then a clear pause near the end, then loud again.
        let mut window = speech(TARGET_SAMPLE_RATE as usize * 8);
        let quiet_start = TARGET_SAMPLE_RATE as usize * 6;
        let quiet_end = quiet_start + TARGET_SAMPLE_RATE as usize / 2;
        for sample in &mut window[quiet_start..quiet_end] {
            *sample = 0.0;
        }

        let cut = choose_cut(&window);
        assert!(
            cut >= quiet_start && cut <= quiet_end,
            "cut at {cut} should be inside the pause {quiet_start}..{quiet_end}"
        );
    }
}
