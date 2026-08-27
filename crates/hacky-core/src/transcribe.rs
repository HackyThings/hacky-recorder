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

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
    WhisperTokenId,
};

use crate::error::{Error, Result};
use crate::live::{LiveSegment, LiveSource};
use crate::merge::{
    PendingToken, Segment, Token, TrackTranscript, collapse_repeated_phrases, confidence_of,
    is_real_speech, strip_repeated_prefix, words_from_tokens,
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
    /// How many tracks the batch pass decodes at once. See
    /// [`Transcriber::transcribe_tracks`] for why more than one helps on a GPU.
    pub parallel_tracks: usize,
}

/// Tracks decoded at once by default.
///
/// The decoder is where a batch pass spends its time, and it is latency-bound: one token
/// at a time, each a small graph that leaves most of a GPU idle. A second decode state
/// fills those gaps with another track's tokens. Measured on a real two track session
/// of twenty minutes with large-v3 on Vulkan, one worker took 94 s and two took 68 s,
/// with the same words out of both. Sessions rarely have a third track with much on
/// it, so two is where the gain is.
pub const DEFAULT_PARALLEL_TRACKS: usize = 2;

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
            parallel_tracks: DEFAULT_PARALLEL_TRACKS,
        }
    }
}

/// A loaded model. Loading is expensive, so hold one and reuse it across tracks.
///
/// The decode state is held here too. Whisper allocates several hundred megabytes of KV
/// cache and compute buffers when a state is created, and the live pass calls this every
/// few seconds, so creating one per window was pure overhead.
///
/// The context the state was created from is kept as well, because the batch pass
/// creates a state per track off it, several at a time. The model weights are shared;
/// only the per-decode buffers are duplicated.
pub struct Transcriber {
    context: WhisperContext,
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

        let started = Instant::now();
        let mut params = WhisperContextParameters::default();
        params.use_gpu(options.use_gpu);
        params.flash_attn(options.flash_attn);

        let context = WhisperContext::new_with_params(&options.model_path, params)
            .map_err(|e| Error::Transcribe(format!("failed to load model: {e}")))?;
        let state = context
            .create_state()
            .map_err(|e| Error::Transcribe(format!("failed to create state: {e}")))?;

        // The load is a fixed cost paid before any audio is touched — seconds for the
        // batch model from a warm cache, longer from a cold disk — so it is worth being
        // able to see it next to the time the pass itself took.
        tracing::info!(
            model = %options.model_path.display(),
            gpu = options.use_gpu,
            flash_attn = options.flash_attn,
            load_secs = started.elapsed().as_secs_f64(),
            "transcription model loaded"
        );

        Ok(Self {
            context,
            state,
            options,
        })
    }

    /// The model this was loaded from.
    pub fn model_path(&self) -> &Path {
        &self.options.model_path
    }

    /// Transcribe mono audio at [`crate::TARGET_SAMPLE_RATE`] at full quality.
    ///
    /// `offset_secs` is added to every timestamp, so a caller transcribing a window out
    /// of the middle of a track still gets timestamps on the session clock.
    pub fn transcribe(&mut self, samples: &[f32], offset_secs: f64) -> Result<Vec<Segment>> {
        let setup = decode_setup(&self.options, &self.context, None);
        decode(&mut self.state, &setup, samples, offset_secs, false)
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
        let setup = decode_setup(&self.options, &self.context, None);
        decode(&mut self.state, &setup, samples, offset_secs, true)
    }
}

/// What one `whisper_full` call needs besides the audio and the state it runs on.
#[derive(Clone, Copy)]
struct DecodeSetup<'a> {
    options: &'a TranscribeOptions,
    threads: i32,
    /// The end-of-text token. Every special token — timestamps, language, task — has an
    /// id at or above it, which is how whisper.cpp itself tells text from markup.
    eot: WhisperTokenId,
    /// Set by whoever wants the call to stop. Polled by whisper.cpp after every encoder
    /// pass and every decoded token.
    cancel: Option<&'a AtomicBool>,
}

/// A free function over the fields rather than a method on [`Transcriber`], so a caller
/// can hold the setup and `&mut self.state` at the same time.
fn decode_setup<'a>(
    options: &'a TranscribeOptions,
    context: &WhisperContext,
    cancel: Option<&'a AtomicBool>,
) -> DecodeSetup<'a> {
    DecodeSetup {
        options,
        threads: options.threads.unwrap_or_else(default_threads),
        eot: context.token_eot(),
        cancel,
    }
}

/// whisper.cpp's abort callback: `user_data` is the [`AtomicBool`] from
/// [`DecodeSetup::cancel`], and returning true aborts the call.
///
/// whisper-rs 0.16 has a "safe" wrapper for this, but it registers a trampoline
/// monomorphised on the closure type over a pointer to a double-boxed `dyn FnMut`, which
/// reads the wrong memory the first time it fires. The raw pair with a plain pointer is
/// the sound path.
unsafe extern "C" fn abort_when_set(user_data: *mut c_void) -> bool {
    // SAFETY: `decode` passes a pointer to an `AtomicBool` it borrows for longer than the
    // `whisper_full` call that invokes this, and nothing frees it meanwhile.
    unsafe { (*(user_data as *const AtomicBool)).load(Ordering::Relaxed) }
}

/// One `whisper_full` call over `samples`, on whichever decode state the caller owns.
///
/// A free function rather than a method so the batch pass can drive several states at
/// once without any of them needing the whole [`Transcriber`].
fn decode(
    state: &mut WhisperState,
    setup: &DecodeSetup<'_>,
    samples: &[f32],
    offset_secs: f64,
    low_latency: bool,
) -> Result<Vec<Segment>> {
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    let cancelled = || {
        setup
            .cancel
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    };
    if cancelled() {
        return Err(Error::Cancelled);
    }
    let options = setup.options;

    // Beam search is meaningfully more accurate on hard audio than taking the greedy
    // token at every step. The batch pass runs offline well faster than real time and
    // has always been able to afford it; the live pass turns out to be able to afford
    // it too, finishing a three second window in about thirty milliseconds on a GPU.
    // Greedy is kept for the machines where that is not true.
    let cheap = low_latency && options.live_quality == LiveQuality::Fast;
    let strategy = if cheap {
        SamplingStrategy::Greedy { best_of: 1 }
    } else {
        SamplingStrategy::BeamSearch {
            beam_size: 5,
            patience: -1.0,
        }
    };
    let mut params = FullParams::new(strategy);
    if let Some(language) = options.language.as_deref() {
        params.set_language(Some(language));
    }
    params.set_n_threads(setup.threads);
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

    if !low_latency {
        // Per-token timestamps, so the batch pass can put a time on every word. This is
        // post-processing over the tokens the decoder already produced, so the words do
        // not change; `max_len` is left at zero so whisper does not re-split the
        // segments around them either.
        params.set_token_timestamps(true);
    }

    if let Some(flag) = setup.cancel {
        // SAFETY: `flag` outlives this function, and so the `full` call below, which is
        // the only thing that invokes the callback.
        unsafe {
            params.set_abort_callback(Some(abort_when_set));
            params.set_abort_callback_user_data(flag as *const AtomicBool as *mut c_void);
        }
    }

    if let Err(error) = state.full(params, samples) {
        // Only the flag says whether this was asked for. whisper reports an abort with
        // the same negative codes it uses for a genuine encode or decode failure.
        return if cancelled() {
            Err(Error::Cancelled)
        } else {
            Err(Error::Transcribe(format!("transcription failed: {error}")))
        };
    }

    let count = state.full_n_segments();
    let mut segments = Vec::with_capacity(count.max(0) as usize);

    for index in 0..count {
        let Some(segment) = state.get_segment(index) else {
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
        let start_secs = segment.start_timestamp() as f64 / CENTISECONDS + offset_secs;
        let end_secs = segment.end_timestamp() as f64 / CENTISECONDS + offset_secs;

        // Every token the decoder emitted, with the probability it gave it. The
        // timestamp tokens that open and close a segment are in the list too, at
        // probabilities near one, and must not count.
        //
        // Whisper's vocabulary is byte-level, so one character can be split across
        // tokens, and a token's bytes on their own are then not a string at all. Bytes
        // are gathered until they decode, and the pieces that made up a character are
        // handed on as one token with the lowest of their probabilities.
        let mut tokens = Vec::with_capacity(segment.n_tokens().max(0) as usize);
        let mut pending = PendingToken::default();
        // Token times are on the region's clock like the segment's, and are -1 when
        // they were not computed. Clamped into the segment: whisper pads its analysis
        // frame, and a token can land in the padding.
        let at = |centis: i64| {
            (centis >= 0)
                .then(|| (centis as f64 / CENTISECONDS + offset_secs).clamp(start_secs, end_secs))
        };
        for token_index in 0..segment.n_tokens() {
            let Some(token) = segment.get_token(token_index) else {
                continue;
            };
            let data = token.token_data();
            let bytes = token.to_bytes().unwrap_or_default();
            if token.token_id() >= setup.eot {
                // A special token is complete on its own; whatever was pending before
                // it never finished a character.
                tokens.extend(pending.take());
                tokens.push(Token {
                    text: String::from_utf8_lossy(bytes).into_owned(),
                    special: true,
                    p: token.token_probability(),
                    t0_secs: at(data.t0),
                    t1_secs: at(data.t1),
                });
                continue;
            }
            pending.push(bytes, token.token_probability(), at(data.t0), at(data.t1));
            tokens.extend(pending.take_if_complete());
        }
        tokens.extend(pending.take());
        let words = words_from_tokens(&tokens);
        let confidence = confidence_of(&words);

        segments.push(Segment {
            start_secs,
            end_secs,
            text,
            confidence,
            no_speech: segment.no_speech_probability() as f64,
            // The live pass has no token times, so its words would carry none; it keeps
            // the score and drops the words.
            words: if low_latency { Vec::new() } else { words },
        });
    }

    Ok(segments)
}

/// One track's audio, handed to the batch pass. Mono at [`crate::TARGET_SAMPLE_RATE`].
#[derive(Debug, Clone, Copy)]
pub struct TrackAudio<'a> {
    pub name: &'a str,
    pub samples: &'a [f32],
}

/// How far a batch pass has got. Reported once before any audio is decoded, then after
/// every region of speech a worker finishes, then once more as each track completes.
///
/// Progress is measured in seconds of speech rather than in tracks or regions, because
/// that is what the decoder's time is proportional to. A track that is mostly silent
/// is cheap, and a bar that counted it as a whole track would jump.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchProgress {
    /// The track the report is about.
    pub track: String,
    /// Seconds of speech decoded so far, over every track.
    pub done_secs: f64,
    /// Seconds of speech in the whole pass.
    pub total_secs: f64,
    /// Tracks finished so far.
    pub tracks_done: usize,
    pub track_count: usize,
}

impl BatchProgress {
    /// Completion as a fraction from 0 to 1.
    pub fn fraction(&self) -> f64 {
        if self.total_secs <= 0.0 {
            1.0
        } else {
            (self.done_secs / self.total_secs).clamp(0.0, 1.0)
        }
    }
}

/// Something to tell about batch progress. Called from whichever thread made the
/// progress, so it has to be shareable between them.
pub type ProgressSink<'a> = &'a (dyn Fn(BatchProgress) + Sync);

impl Transcriber {
    /// Transcribe a whole track in one pass. This is the authoritative result.
    pub fn transcribe_track(&self, speaker: &str, samples: &[f32]) -> Result<TrackTranscript> {
        let track = TrackAudio {
            name: speaker,
            samples,
        };
        self.transcribe_tracks(&[track], &|_| {}, None)?
            .pop()
            .ok_or_else(|| Error::Transcribe("no transcript came back".into()))
    }

    /// Transcribe every track in full, several at a time, reporting progress as it goes.
    ///
    /// Tracks come back in the order they were given. A track with no speech on it costs
    /// nothing and comes back empty: Whisper produces something when handed silence, so
    /// silence is never offered to it. This is common in practice — an endpoint that
    /// stayed quiet, or a loopback endpoint nothing was routed through.
    ///
    /// Up to [`TranscribeOptions::parallel_tracks`] tracks are decoded at once, each on
    /// a decode state of its own created from the shared model. This is worth doing
    /// because a batch pass on a GPU is bound by the decoder, which produces one token
    /// at a time through a graph small enough to leave the device mostly idle between
    /// launches. A second state's tokens fill those gaps. The encoder, by contrast, is
    /// one large graph that already saturates the GPU, so the gain comes almost
    /// entirely from the decoders overlapping. Whisper's own `whisper_full_parallel`
    /// splits a single track into chunks instead, and is documented to cost accuracy
    /// at the chunk boundaries; decoding whole tracks in parallel keeps each track's
    /// context intact.
    ///
    /// The words that come out do not depend on the worker count or on the order the
    /// tracks are given in. That was checked, not assumed: see the note on states in
    /// the body.
    pub fn transcribe_tracks(
        &self,
        tracks: &[TrackAudio<'_>],
        on_progress: ProgressSink<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<TrackTranscript>> {
        let started = Instant::now();
        let rate = crate::TARGET_SAMPLE_RATE as f64;
        let cancelled = || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));

        // Every track is scanned before any is decoded, so the total is known from the
        // first report and the bar never has to guess how much is left.
        let regions: Vec<Vec<(usize, usize)>> = tracks
            .iter()
            .map(|track| crate::live::speech_regions(track.samples, crate::TARGET_SAMPLE_RATE))
            .collect();
        let to_do: Vec<usize> = (0..tracks.len())
            .filter(|index| !regions[*index].is_empty())
            .collect();
        for (index, track) in tracks.iter().enumerate() {
            if regions[index].is_empty() {
                tracing::info!(
                    speaker = track.name,
                    "track is silent, skipping transcription"
                );
            }
        }
        let total_secs: f64 = regions
            .iter()
            .flatten()
            .map(|(start, end)| (end - start) as f64 / rate)
            .sum();

        // Every worker gets the full thread count rather than a share of it (see
        // `setup`). The threads only run the mel stage and whatever the backend leaves
        // on the CPU, which is a sliver of the pass, and a worker configured differently
        // from the sequential pass would be a worker that could decode differently from
        // it. The transcript should not depend on how many tracks were decoded at once.
        let workers = self.options.parallel_tracks.clamp(1, to_do.len().max(1));

        let tally = Mutex::new(Tally::default());
        let report = |track: &str, done_delta: f64, finished: bool| {
            let mut tally = tally.lock().unwrap_or_else(PoisonError::into_inner);
            tally.done_secs += done_delta;
            if finished {
                tally.tracks_done += 1;
            }
            on_progress(BatchProgress {
                track: track.to_string(),
                done_secs: tally.done_secs,
                total_secs,
                tracks_done: tally.tracks_done,
                track_count: tracks.len(),
            });
        };
        if let Some(first) = to_do.first() {
            report(tracks[*first].name, 0.0, false);
        }

        // Tracks are claimed from a shared counter rather than dealt out up front, so a
        // long track and a short one do not leave a worker idle.
        let next = AtomicUsize::new(0);
        let results: Vec<Mutex<Option<Result<TrackTranscript>>>> =
            tracks.iter().map(|_| Mutex::new(None)).collect();

        let context = &self.context;
        let setup = decode_setup(&self.options, context, cancel);
        // Every track decodes on a state created for it and dropped after it. A reused
        // state is not a clean one: with the carried prompt cleared and the thread count
        // held equal, the second track through a state still came out a hundred-odd
        // words different, over a twenty minute track, from the same track decoded
        // first — whichever track that was. A fresh state per track gave the same words
        // in every order and at every worker count. It costs a GPU allocation per
        // track, well under a second against a pass that takes a minute.
        let work = || {
            loop {
                // A cancelled pass claims nothing more; the tracks in flight stop on
                // their own within a token or an encoder pass.
                if cancelled() {
                    return;
                }
                let Some(&index) = to_do.get(next.fetch_add(1, Ordering::Relaxed)) else {
                    return;
                };
                let track = tracks[index];
                let result = context
                    .create_state()
                    .map_err(|e| Error::Transcribe(format!("failed to create a decode state: {e}")))
                    .and_then(|mut state| {
                        transcribe_regions(&mut state, &setup, track, &regions[index], &|secs| {
                            report(track.name, secs, false)
                        })
                    });
                report(track.name, 0.0, true);
                *results[index]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner) = Some(result);
            }
        };

        if workers == 1 {
            work();
        } else {
            let work = &work;
            std::thread::scope(|scope| {
                for worker in 1..workers {
                    std::thread::Builder::new()
                        .name(format!("batch-transcribe-{worker}"))
                        .spawn_scoped(scope, work)
                        .expect("spawning a batch worker thread");
                }
                work();
            });
        }

        // Checked before any track's error, so a cancel reads as a cancel even when a
        // worker was cut off mid-call and reported that as its result.
        if cancelled() {
            tracing::info!(
                elapsed_secs = started.elapsed().as_secs_f64(),
                "batch pass cancelled"
            );
            return Err(Error::Cancelled);
        }

        let mut transcripts = Vec::with_capacity(tracks.len());
        for (index, track) in tracks.iter().enumerate() {
            let result = results[index]
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take();
            transcripts.push(match result {
                Some(result) => result?,
                None => TrackTranscript {
                    speaker: track.name.to_string(),
                    segments: Vec::new(),
                },
            });
        }

        tracing::info!(
            tracks = tracks.len(),
            workers,
            spoken_secs = total_secs,
            elapsed_secs = started.elapsed().as_secs_f64(),
            "batch pass complete"
        );

        Ok(transcripts)
    }
}

/// Running totals behind [`BatchProgress`], shared by every worker.
#[derive(Debug, Default)]
struct Tally {
    done_secs: f64,
    tracks_done: usize,
}

/// Transcribe the speech regions of one track, one `whisper_full` call per region.
///
/// Each region is transcribed with its own position handed in, because Whisper's
/// timestamps do not locate speech reliably within a track: a file that is quiet for two
/// seconds and then spoken comes back claiming the speech began at zero. The merged
/// transcript is ordered by these timestamps, so an unanchored one puts the wrong track
/// first. Context still carries from one region to the next: the decode state keeps the
/// previous call's tokens as the prompt for the next unless told not to.
///
/// `on_region` is told how many seconds of speech each finished region held.
fn transcribe_regions(
    state: &mut WhisperState,
    setup: &DecodeSetup<'_>,
    track: TrackAudio<'_>,
    regions: &[(usize, usize)],
    on_region: &dyn Fn(f64),
) -> Result<TrackTranscript> {
    let started = Instant::now();
    let rate = crate::TARGET_SAMPLE_RATE as f64;
    let speaker = track.name;

    let mut segments = Vec::new();
    for (start, end) in regions {
        let offset_secs = *start as f64 / rate;
        // `decode` checks the cancel flag itself before it starts and whisper polls it
        // while it runs, so there is nothing to check here between regions.
        segments.extend(decode(
            state,
            setup,
            &track.samples[*start..*end],
            offset_secs,
            false,
        )?);
        on_region((end - start) as f64 / rate);
    }

    let spoken: usize = regions.iter().map(|(start, end)| end - start).sum();
    tracing::info!(
        speaker,
        segments = segments.len(),
        regions = regions.len(),
        audio_secs = track.samples.len() as f64 / rate,
        spoken_secs = spoken as f64 / rate,
        elapsed_secs = started.elapsed().as_secs_f64(),
        "track transcribed"
    );

    Ok(TrackTranscript {
        speaker: speaker.to_string(),
        segments,
    })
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
                    confidence: segment.confidence,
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
