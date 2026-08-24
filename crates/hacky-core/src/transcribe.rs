//! Local speech to text, via whisper.cpp.
//!
//! Two passes exist by design.
//!
//! The **live pass** runs while recording, over short windows, so there is something to
//! read on screen while recording is still running. It is a preview and is labelled as one.
//!
//! The **batch pass** runs once recording stops, over each complete track. Whisper
//! conditions on the text it has already produced, so a whole track transcribed in one
//! go is meaningfully better than the same audio transcribed in thirty second slices.
//! The batch result replaces the live text rather than appending to it.
//!
//! Both passes go through [`Transcriber`]. The difference is the model that gets loaded
//! and how much audio is handed over at a time.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::thread::JoinHandle;
use std::time::Duration;

use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

use crate::error::{Error, Result};
use crate::live::{LiveSegment, LiveSource};
use crate::merge::{
    Segment, TrackTranscript, collapse_repeated_phrases, is_real_speech, strip_repeated_prefix,
};

/// Whisper works in units of 10 ms.
const CENTISECONDS: f64 = 100.0;

/// Fraction of real time the live pass may take per window before it is worth saying so.
///
/// Below this there is headroom for a jitter spike or a second track. Above it the
/// preview is one hiccup away from falling behind, and the fix is a smaller model or
/// [`LiveQuality::Fast`] — but only the operator can choose.
const LIVE_BUDGET_WARN: f64 = 0.5;

/// Mel frames Whisper's encoder runs over for a full 30 second window.
const FULL_AUDIO_CTX: f64 = 1500.0;
/// Seconds of audio a full audio context corresponds to.
const FULL_WINDOW_SECS: f64 = 30.0;
/// Never shrink the context below this. Too small and the encoder loses the ability to
/// resolve anything.
const MIN_AUDIO_CTX: i32 = 256;
/// Slack added to the computed context so a window sitting near a boundary is not clipped.
const AUDIO_CTX_MARGIN: i32 = 64;

#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    pub model_path: PathBuf,
    /// `None` lets Whisper detect. Naming the language skips detection and is more
    /// reliable on a short window, which matters for the live pass.
    pub language: Option<String>,
    pub threads: Option<i32>,
    pub use_gpu: bool,
    /// Flash attention. A useful speedup on the encoder, which is where a short window
    /// spends most of its time.
    pub flash_attn: bool,
    /// How hard the live pass works per window. Ignored by the batch pass, which is
    /// always as accurate as it can be.
    pub live_quality: LiveQuality,
}

/// What the live pass trades away to stay live.
///
/// The preview exists to be readable while recording is still running, so for a long time it
/// took every shortcut available: greedy decoding, a shrunken encoder context, no
/// temperature fallback. On a GPU those shortcuts buy speed that is not needed — a three
/// second window finishes in about thirty milliseconds, roughly one per cent of real
/// time. Spending some of that back on accuracy costs latency nobody can perceive against
/// a window that is seconds long to begin with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LiveQuality {
    /// Beam search over the full encoder context, with temperature fallback. Several
    /// times the work per window, and still far inside the budget on a GPU.
    #[default]
    Accurate,
    /// Greedy, reduced encoder context, no fallback. For a CPU-only backend, or any
    /// machine where the preview cannot keep up — check `realtime_factor` in the log.
    Fast,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("models/ggml-large-v3.bin"),
            language: Some("en".to_string()),
            threads: None,
            use_gpu: true,
            flash_attn: true,
            live_quality: LiveQuality::default(),
        }
    }
}

/// A loaded model. Loading is expensive, so hold one and reuse it across tracks.
///
/// The decode state is held here too. Whisper allocates several hundred megabytes of KV
/// cache and compute buffers when a state is created, and the live pass calls this every
/// few seconds, so creating one per window was pure overhead.
pub struct Transcriber {
    state: WhisperState,
    options: TranscribeOptions,
}

impl Transcriber {
    pub fn load(options: TranscribeOptions) -> Result<Self> {
        if !options.model_path.exists() {
            return Err(Error::Transcribe(format!(
                "model not found at {}. Download a whisper.cpp GGML model \
                 (for example ggml-large-v3.bin) and put it there.",
                options.model_path.display()
            )));
        }

        let mut params = WhisperContextParameters::default();
        params.use_gpu(options.use_gpu);
        params.flash_attn(options.flash_attn);

        let context = WhisperContext::new_with_params(&options.model_path, params)
            .map_err(|e| Error::Transcribe(format!("failed to load model: {e}")))?;
        let state = context
            .create_state()
            .map_err(|e| Error::Transcribe(format!("failed to create state: {e}")))?;

        tracing::info!(
            model = %options.model_path.display(),
            gpu = options.use_gpu,
            flash_attn = options.flash_attn,
            "transcription model loaded"
        );

        Ok(Self { state, options })
    }

    /// Transcribe mono audio at [`crate::TARGET_SAMPLE_RATE`] at full quality.
    ///
    /// `offset_secs` is added to every timestamp, so a caller transcribing a window out
    /// of the middle of a track still gets timestamps on the session clock.
    pub fn transcribe(&mut self, samples: &[f32], offset_secs: f64) -> Result<Vec<Segment>> {
        self.run(samples, offset_secs, false)
    }

    /// Transcribe a short window for the live preview.
    ///
    /// Two things always differ from the batch pass. The decoder is asked for a single
    /// segment, which is what whisper.cpp recommends for streaming, and the window is
    /// decoded without the previous window's tokens as a prompt, because across short
    /// windows that makes the model repeat the prompt back.
    ///
    /// Everything else depends on [`TranscribeOptions::live_quality`]. Under
    /// [`LiveQuality::Fast`] the encoder context is shrunk to match the window — Whisper
    /// otherwise runs over a full 30 seconds however little audio it was handed — and
    /// temperature fallback is off. Under the default [`LiveQuality::Accurate`] neither
    /// shortcut is taken, because on a GPU the speed they buy is not needed.
    pub fn transcribe_window(&mut self, samples: &[f32], offset_secs: f64) -> Result<Vec<Segment>> {
        self.run(samples, offset_secs, true)
    }

    fn run(
        &mut self,
        samples: &[f32],
        offset_secs: f64,
        low_latency: bool,
    ) -> Result<Vec<Segment>> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }

        // Beam search is meaningfully more accurate on hard audio than taking the greedy
        // token at every step. The batch pass runs offline at roughly 40x real time and
        // has always been able to afford it; the live pass turns out to be able to afford
        // it too, finishing a three second window in about thirty milliseconds on a GPU.
        // Greedy is kept for the machines where that is not true.
        let cheap = low_latency && self.options.live_quality == LiveQuality::Fast;
        let strategy = if cheap {
            SamplingStrategy::Greedy { best_of: 1 }
        } else {
            SamplingStrategy::BeamSearch {
                beam_size: 5,
                patience: -1.0,
            }
        };
        let mut params = FullParams::new(strategy);
        if let Some(language) = self.options.language.as_deref() {
            params.set_language(Some(language));
        }
        params.set_n_threads(self.options.threads.unwrap_or_else(default_threads));
        params.set_translate(false);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);

        if low_latency {
            params.set_single_segment(true);
            // Each window is decoded on its own, without the previous window's tokens as a
            // prompt. Carrying them sounds like it should help continuity, and it is what
            // makes the batch pass good, but across short windows it makes the model
            // repeat the prompt back: "consecutive windows consecutive windows". Losing a
            // little continuity is the better trade for a preview.
            params.set_no_context(true);

            if cheap {
                // Whisper pads every request to a 30 second window internally, so scaling
                // the context down to the audio that actually exists is most of where the
                // speed comes from. It is also the single largest quality loss on this
                // path, which is why it is no longer the default.
                params.set_audio_ctx(audio_ctx_for(samples.len()));
                params.set_temperature_inc(0.0);
            } else {
                // Full encoder context, and a temperature fallback so a window the model
                // decodes badly is retried rather than emitted as whatever came out.
                params.set_temperature_inc(0.2);
                // Blank and non-speech tokens are where the hallucinated "(upbeat music)"
                // and subtitle-credit artefacts come from, and short windows over a track
                // that is mostly quiet invite exactly that.
                params.set_suppress_blank(true);
                params.set_suppress_nst(true);
            }
        }

        self.state
            .full(params, samples)
            .map_err(|e| Error::Transcribe(format!("transcription failed: {e}")))?;

        let count = self.state.full_n_segments();
        let mut segments = Vec::with_capacity(count.max(0) as usize);

        for index in 0..count {
            let Some(segment) = self.state.get_segment(index) else {
                continue;
            };
            let text = segment
                .to_str_lossy()
                .map_err(|e| Error::Transcribe(format!("bad segment text: {e}")))?
                .trim()
                .to_string();
            if !is_real_speech(&text) {
                continue;
            }
            segments.push(Segment {
                start_secs: segment.start_timestamp() as f64 / CENTISECONDS + offset_secs,
                end_secs: segment.end_timestamp() as f64 / CENTISECONDS + offset_secs,
                text,
            });
        }

        Ok(segments)
    }

    /// Transcribe a whole track in one pass. This is the authoritative result.
    pub fn transcribe_track(&mut self, speaker: &str, samples: &[f32]) -> Result<TrackTranscript> {
        let started = std::time::Instant::now();

        // A track with no speech on it still makes Whisper produce something, so it is
        // not offered one at all. This is common in practice: an endpoint that stays
        // silent, or a loopback endpoint no audio was routed through.
        let regions = crate::live::speech_regions(samples, crate::TARGET_SAMPLE_RATE);
        if regions.is_empty() {
            tracing::info!(speaker, "track is silent, skipping transcription");
            return Ok(TrackTranscript {
                speaker: speaker.to_string(),
                segments: Vec::new(),
            });
        }

        // Each region is transcribed with its own position handed in, because Whisper's
        // timestamps do not locate speech reliably within a track: a file that is quiet
        // for two seconds and then spoken comes back claiming the speech began at zero.
        // The merged transcript is ordered by these timestamps, so an unanchored one
        // puts the wrong track first.
        let mut segments = Vec::new();
        for (start, end) in &regions {
            let offset_secs = *start as f64 / crate::TARGET_SAMPLE_RATE as f64;
            segments.extend(self.transcribe(&samples[*start..*end], offset_secs)?);
        }

        let spoken: usize = regions.iter().map(|(start, end)| end - start).sum();
        tracing::info!(
            speaker,
            segments = segments.len(),
            regions = regions.len(),
            audio_secs = samples.len() as f64 / crate::TARGET_SAMPLE_RATE as f64,
            spoken_secs = spoken as f64 / crate::TARGET_SAMPLE_RATE as f64,
            elapsed_secs = started.elapsed().as_secs_f64(),
            "track transcribed"
        );

        Ok(TrackTranscript {
            speaker: speaker.to_string(),
            segments,
        })
    }
}

/// A running live transcription worker.
pub struct LiveTranscriber {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl LiveTranscriber {
    /// Start transcribing every source as windows become available.
    ///
    /// One worker serves every track in turn rather than one worker per track. A single
    /// GPU running several models at once is slower overall than running them in sequence,
    /// and a ten track session would otherwise try to load ten copies of the model.
    pub fn spawn(
        sources: Vec<LiveSource>,
        options: TranscribeOptions,
        segments: Sender<LiveSegment>,
    ) -> Result<Self> {
        // Load before returning, so a missing model is an error the caller sees rather
        // than a preview that silently never appears.
        let transcriber = Transcriber::load(options)?;
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);

        let join = std::thread::Builder::new()
            .name("live-transcribe".into())
            .spawn(move || run_live(transcriber, sources, segments, worker_stop))?;

        Ok(Self {
            stop,
            join: Some(join),
        })
    }

    /// Ask the worker to finish the audio it has and stop.
    pub fn finish(mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

impl Drop for LiveTranscriber {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn run_live(
    mut transcriber: Transcriber,
    sources: Vec<LiveSource>,
    segments: Sender<LiveSegment>,
    stop: Arc<AtomicBool>,
) {
    // The last line emitted per track. Short windows sometimes make the model repeat the
    // phrase it just produced, which reads as a stutter in the preview. Rather than guess
    // at why the decoder does it, an identical consecutive line is simply not emitted.
    let mut last_text: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    // Tracks already told about a tight real-time budget.
    let mut warned_slow: std::collections::HashSet<String> = std::collections::HashSet::new();

    loop {
        let mut did_work = false;

        for source in &sources {
            let Some(window) = source.take_window() else {
                continue;
            };
            did_work = true;

            // Whisper invents speech when handed silence, and a loopback track is silent
            // most of the time, so quiet windows are skipped rather than filtered later.
            if window.is_silent {
                tracing::debug!(
                    track = source.name(),
                    offset_secs = window.offset_secs,
                    "skipping silent window"
                );
                continue;
            }

            let started = std::time::Instant::now();
            let window_secs = window.samples.len() as f64 / crate::TARGET_SAMPLE_RATE as f64;

            // Split the window on silence before transcribing it, exactly as the batch
            // pass splits a track. Two things make the window's own boundaries useless as
            // timestamps: the live pass sets `single_segment`, so Whisper returns one
            // segment covering whatever it was handed, and `choose_cut` deliberately ends
            // a window at the quietest stretch near its end — which during a pause is
            // *inside* the pause. The segment therefore ran from the start of the speech
            // to somewhere in the middle of the following silence, and the gap left over
            // was far shorter than the real pause, so a genuine break never showed up.
            //
            // Regions are cut at `VAD_JOIN_GAP_SECS`, well below the threshold at which a
            // pause starts a new line. That is the same division of labour the batch pass
            // uses: the VAD anchors each segment to real audio, and `PAUSE_BREAK_SECS`
            // decides which anchored segments belong on one line.
            let regions = crate::live::speech_regions(&window.samples, crate::TARGET_SAMPLE_RATE);
            if regions.is_empty() {
                continue;
            }

            let mut found = Vec::new();
            let mut failed = false;
            for (start, end) in &regions {
                let region_start =
                    window.offset_secs + *start as f64 / crate::TARGET_SAMPLE_RATE as f64;
                let region_end =
                    window.offset_secs + *end as f64 / crate::TARGET_SAMPLE_RATE as f64;

                match transcriber.transcribe_window(&window.samples[*start..*end], region_start) {
                    Ok(segments) => found.extend(segments.into_iter().map(|mut segment| {
                        // Trust the region for *where*, and the model only for *what*.
                        //
                        // The live pass sets `single_segment`, and Whisper pads whatever it
                        // is handed out to its fixed 30 s analysis frame, so the end
                        // timestamp it reports for a 2 s clip can land tens of seconds past
                        // the audio that actually exists. Left alone that pushes `end_secs`
                        // far beyond the next segment's start, every later gap computes
                        // negative, and the transcript joins into one paragraph for the
                        // whole session no matter how long the pauses were.
                        //
                        // The region boundaries are measured from the samples themselves,
                        // so they are the honest answer to where this speech sat.
                        segment.start_secs = segment.start_secs.clamp(region_start, region_end);
                        segment.end_secs = segment.end_secs.clamp(segment.start_secs, region_end);
                        segment
                    })),
                    Err(error) => {
                        // A failed preview window is not worth ending the session over.
                        tracing::warn!(track = source.name(), %error, "live window failed");
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                continue;
            }

            let elapsed = started.elapsed().as_secs_f64();
            // A factor above 1 means the pass cannot keep up with the audio and the
            // preview will fall further behind the longer a session runs.
            tracing::debug!(
                track = source.name(),
                window_secs,
                elapsed_secs = elapsed,
                realtime_factor = elapsed / window_secs.max(0.001),
                regions = regions.len(),
                segments = found.len(),
                // The placement, not just the count. A line that will not break is almost
                // always a timestamp problem, and without these the only way to tell is to
                // infer it from window offsets.
                first_start_secs = found.first().map(|s: &Segment| s.start_secs),
                last_end_secs = found.last().map(|s: &Segment| s.end_secs),
                "live window transcribed"
            );

            // Said once per track rather than per window: a preview that is close to the
            // line will trip this on most windows, and a wall of identical warnings is
            // how a useful one gets ignored.
            let factor = elapsed / window_secs.max(0.001);
            if factor > LIVE_BUDGET_WARN && warned_slow.insert(source.name().to_string()) {
                tracing::warn!(
                    track = source.name(),
                    realtime_factor = factor,
                    "the live pass is using most of its real-time budget; a smaller live                      model, or the fast live-quality setting, would give it room"
                );
            }

            for segment in found {
                let previous = last_text.get(source.name()).cloned().unwrap_or_default();
                // Two separate artefacts of short windows: the model looping inside one
                // line, and the next line restating the end of the last one.
                let text = collapse_repeated_phrases(&segment.text);
                let text = strip_repeated_prefix(&previous, &text);

                if !is_real_speech(&text) {
                    tracing::debug!(
                        track = source.name(),
                        original = %segment.text,
                        "dropping live line that only repeated the last one"
                    );
                    continue;
                }
                last_text.insert(source.name().to_string(), text.clone());

                let live = LiveSegment {
                    track: source.name().to_string(),
                    start_secs: segment.start_secs,
                    end_secs: segment.end_secs,
                    text,
                };
                if segments.send(live).is_err() {
                    // Nothing is listening any more.
                    return;
                }
            }
        }

        if stop.load(Ordering::Relaxed) && sources.iter().all(|source| source.is_drained()) {
            return;
        }
        if !did_work {
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

/// Encoder context wide enough for this many samples, and no wider.
///
/// Whisper pads every request to a 30 second window internally, so without this a two
/// second window costs as much encoder time as a full one. Scaling the context down is
/// the same trick whisper.cpp's own streaming example uses.
fn audio_ctx_for(sample_count: usize) -> i32 {
    let secs = sample_count as f64 / crate::TARGET_SAMPLE_RATE as f64;
    let scaled = (secs / FULL_WINDOW_SECS * FULL_AUDIO_CTX).ceil() as i32;
    (scaled + AUDIO_CTX_MARGIN).clamp(MIN_AUDIO_CTX, FULL_AUDIO_CTX as i32)
}

/// Leave a couple of cores free so a transcription pass does not starve a recording that
/// may still be running.
fn default_threads() -> i32 {
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    available.saturating_sub(2).max(1) as i32
}

/// Where a model file is expected to live by default.
pub fn default_model_path(models_dir: &Path, name: &str) -> PathBuf {
    models_dir.join(name)
}
