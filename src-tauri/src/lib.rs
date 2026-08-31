//! Desktop front end.
//!
//! The window owns no audio logic. It configures tracks, starts and stops a
//! [`hacky_core::session::Session`], and polls it for the waveform and transcript data the
//! UI draws. Everything that matters lives in `hacky-core`, which is also why the CLI and
//! this app cannot drift apart.

mod config;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;

use serde::{Deserialize, Serialize};
use tauri::ipc::Channel;
use tauri::{Manager, State};
use tauri_plugin_dialog::DialogExt;

use hacky_core::devices::{self, Endpoint};
use hacky_core::live::LiveSegment;
use hacky_core::merge::{self, Entry, LabeledSegment, Legend, TranscriptFormat, Word};
use hacky_core::monitor::WaveformPoint;
use hacky_core::session::{Session, SessionConfig};
use hacky_core::stream::{self, SessionManifest};

/// One row in the left pane.
#[derive(Debug, Clone, Deserialize)]
pub struct TrackSetup {
    pub name: String,
    /// Endpoint id as reported by [`list_devices`]. Empty means the system default.
    pub device_name: Option<String>,
    pub endpoint: Endpoint,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeviceOption {
    pub name: String,
    pub endpoint: Endpoint,
    pub is_default: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct WaveformUpdate {
    pub name: String,
    pub points: Vec<WaveformPoint>,
}

/// One line of transcript as the window shows it. Goes both ways: the window hands its
/// lines back to [`render_transcript`], so this deserializes too.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptLine {
    pub track: String,
    pub start_secs: f64,
    /// Where this segment stops. The window needs it to tell a pause from a run-on: the
    /// gap that matters is this end to the next start, not start to start, which would
    /// scale with how much was said rather than with how long the silence was.
    pub end_secs: f64,
    pub text: String,
    /// True while this came from the live pass and may still be replaced.
    pub provisional: bool,
    /// The model's confidence in the line, 0 to 1.
    #[serde(default = "one")]
    pub confidence: f64,
    /// How likely the model thought the window held no speech at all, 0 to 1. High
    /// beside text is the signature of a hallucination.
    #[serde(default)]
    pub no_speech: f64,
    /// Per-word scores and times. Only the batch pass produces these.
    #[serde(default)]
    pub words: Vec<Word>,
    /// Set when this line is something heard rather than something said. Absent on
    /// every ordinary line, so a window that predates the tone pass is unaffected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub event: Option<hacky_core::merge::EventKind>,
    /// The event's score, from 0 to 1. Only meaningful beside `event`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak: Option<f32>,
    /// Which laugh class scored highest. Carried so that rendering what the window holds
    /// reports the class the pass actually found instead of flattening every event to the
    /// default one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<hacky_core::tone::LaughClass>,
}

fn one() -> f64 {
    1.0
}

impl TranscriptLine {
    /// Every entry of a transcript as a line the window can show, events included.
    fn from_entries(entries: Vec<Entry>) -> Vec<Self> {
        entries
            .into_iter()
            .map(|entry| match entry {
                Entry::Speech { segment, .. } => Self::from_labeled(segment),
                Entry::Event(event) => Self {
                    track: event.speaker,
                    start_secs: event.start_secs,
                    end_secs: event.end_secs,
                    // What was heard, in the words the legend uses. Not a claim about
                    // why it happened.
                    text: "laughs".to_string(),
                    provisional: false,
                    confidence: 1.0,
                    no_speech: 0.0,
                    words: Vec::new(),
                    event: Some(event.event),
                    peak: Some(event.peak),
                    class: Some(event.class),
                },
            })
            .collect()
    }

    fn from_live(segment: LiveSegment) -> Self {
        Self {
            track: segment.track,
            start_secs: segment.start_secs,
            end_secs: segment.end_secs,
            text: segment.text,
            provisional: true,
            confidence: segment.confidence,
            no_speech: 0.0,
            words: Vec::new(),
            event: None,
            peak: None,
            class: None,
        }
    }

    fn from_labeled(segment: LabeledSegment) -> Self {
        Self {
            track: segment.speaker,
            start_secs: segment.start_secs,
            end_secs: segment.end_secs,
            text: segment.text,
            provisional: false,
            confidence: segment.confidence,
            no_speech: segment.no_speech,
            words: segment.words,
            event: None,
            peak: None,
            class: None,
        }
    }

    /// What the window is holding, back as transcript entries.
    ///
    /// Lossy on purpose, and only used for rendering what is on screen: the window does
    /// not carry the copies of events listed under a line, so they do not come back.
    /// The file on disk keeps them.
    fn into_entries(lines: Vec<Self>) -> Vec<Entry> {
        lines
            .into_iter()
            .map(|line| match (line.event, line.peak) {
                (Some(event), peak) => Entry::Event(hacky_core::merge::LaughEvent {
                    speaker: line.track,
                    event,
                    start_secs: line.start_secs,
                    end_secs: line.end_secs,
                    peak: peak.unwrap_or_default(),
                    class: line.class.unwrap_or_default(),
                }),
                _ => Entry::Speech {
                    segment: line.into_labeled(),
                    tone: None,
                    reactions: Vec::new(),
                },
            })
            .collect()
    }

    fn into_labeled(self) -> LabeledSegment {
        LabeledSegment {
            speaker: self.track,
            start_secs: self.start_secs,
            end_secs: self.end_secs,
            text: self.text,
            confidence: self.confidence,
            no_speech: self.no_speech,
            words: self.words,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Poll {
    pub recording: bool,
    pub paused: bool,
    pub elapsed_secs: f64,
    pub waveforms: Vec<WaveformUpdate>,
    pub lines: Vec<TranscriptLine>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StopResult {
    pub stem: String,
    pub output_dir: String,
    pub tracks: Vec<FinishedSummary>,
    /// Preview lines produced while the live pass was shutting down. The UI's poll timer
    /// has already stopped by the time stop returns, so these would otherwise be
    /// transcribed and then thrown away unread.
    pub lines: Vec<TranscriptLine>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FinishedSummary {
    pub name: String,
    pub device_name: String,
    pub wav_path: String,
    pub duration_secs: f64,
    pub silence_filled_frames: u64,
    pub overlap_trimmed_frames: u64,
}

/// Where a batch pass has got to, streamed to the window over a channel while
/// [`transcribe_last`] runs.
#[derive(Debug, Clone, Serialize)]
pub struct BatchProgressEvent {
    /// `loading` while the model is being brought onto the GPU, `transcribing` while
    /// audio is being decoded, `writing` while the transcript files are produced.
    pub stage: &'static str,
    /// The track the report is about, if any.
    pub track: String,
    /// Fraction of the transcription work done, from 0 to 1.
    pub fraction: f64,
    pub tracks_done: usize,
    pub track_count: usize,
}

/// One session found in the output folder.
#[derive(Debug, Clone, Serialize)]
pub struct SessionInfo {
    pub stem: String,
    pub started_at: String,
    pub tracks: Vec<SessionTrackInfo>,
    /// `<stem>.json` exists, so the session can be opened without transcribing.
    pub has_transcript: bool,
    /// `<stem>.md` exists. Without the JSON — the command line writes Markdown alone by
    /// default — the window cannot open or rename it, only re-transcribe it.
    pub has_markdown: bool,
    /// A raw stream file is still beside the manifest: the session did not stop cleanly
    /// (or was kept on purpose) and the WAVs may be missing or short.
    pub needs_recovery: bool,
    /// Every track's WAV is present, so the session can be transcribed.
    pub wavs_present: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionTrackInfo {
    pub name: String,
    pub device_name: String,
}

/// What the batch pass works on: a session's tracks by name and WAV file.
///
/// No samples. The WAV was written seconds ago, is already at the target rate, and the
/// read is trivial next to a minute of decoding — while holding hundreds of megabytes
/// of samples across the model load was not. This shape is also what a session opened
/// from the list produces, so both go through the same pass.
#[derive(Debug, Clone)]
struct BatchSubject {
    stem: String,
    output_dir: PathBuf,
    tracks: Vec<SubjectTrack>,
}

#[derive(Debug, Clone)]
struct SubjectTrack {
    name: String,
    wav_path: PathBuf,
}

impl BatchSubject {
    fn from_manifest(manifest: &SessionManifest, output_dir: &Path) -> Self {
        Self {
            stem: manifest.stem.clone(),
            output_dir: output_dir.to_path_buf(),
            tracks: manifest
                .tracks
                .iter()
                .map(|track| SubjectTrack {
                    name: track.name.clone(),
                    // The WAV sits beside the raw file it was made from, under the same
                    // name; this is how the session itself derives it.
                    wav_path: output_dir.join(&track.raw_file).with_extension("wav"),
                })
                .collect(),
        }
    }

    fn transcript_path(&self) -> PathBuf {
        self.output_dir.join(&self.stem).with_extension("json")
    }
}

/// Everything the window needs to remember between commands.
#[derive(Default)]
pub struct AppState {
    session: Mutex<Option<Session>>,
    live: Mutex<Option<Receiver<LiveSegment>>>,
    live_pass: Mutex<Option<LivePassHandle>>,
    /// The session the transcript pane is about: the one just recorded, or one opened
    /// from the list.
    subject: Mutex<Option<BatchSubject>>,
    #[cfg_attr(not(feature = "transcribe"), allow(dead_code))]
    batch: Mutex<BatchModel>,
    /// Set by [`cancel_transcribe`], read by the running pass. Never locked, so a cancel
    /// cannot be blocked by the pass it is cancelling.
    #[cfg_attr(not(feature = "transcribe"), allow(dead_code))]
    cancel_batch: AtomicBool,
}

/// The batch model, held between passes.
///
/// Bringing large-v3 onto the GPU is a fixed cost paid before any audio is touched: a
/// few seconds when the three gigabyte file is still in the OS cache, considerably
/// longer from a cold disk. So it is loaded in the background the moment a recording
/// stops, while the preview is still being read, and kept afterwards so a second
/// Re-transcribe starts at once. It is let go when the next recording starts: the live
/// model needs the GPU then, and a machine with less memory than a workstation should
/// not have to hold both.
///
/// The lock is held for the whole of a load and the whole of a pass. A Re-transcribe
/// click that lands mid-load waits for the model rather than loading a second copy.
#[derive(Default)]
struct BatchModel {
    #[cfg(feature = "transcribe")]
    loaded: Option<hacky_core::transcribe::Transcriber>,
}

/// Holds the live worker so it stops when the session does.
struct LivePassHandle {
    #[cfg(feature = "transcribe")]
    inner: hacky_core::transcribe::LiveTranscriber,
}

impl LivePassHandle {
    fn finish(self) {
        #[cfg(feature = "transcribe")]
        self.inner.finish();
    }
}

#[tauri::command]
fn list_devices() -> Result<Vec<DeviceOption>, String> {
    let mut options = Vec::new();
    for endpoint in [Endpoint::Input, Endpoint::Output] {
        for device in devices::list(endpoint).map_err(|e| e.to_string())? {
            options.push(DeviceOption {
                name: device.name,
                endpoint,
                is_default: device.is_default,
            });
        }
    }
    Ok(options)
}

#[tauri::command]
fn start_session(
    state: State<'_, AppState>,
    tracks: Vec<TrackSetup>,
    output_dir: String,
    prefix: String,
    live: bool,
    live_model: String,
) -> Result<(), String> {
    if tracks.is_empty() {
        return Err("add at least one track before recording".into());
    }

    let mut slot = state.session.lock().map_err(|_| "state is poisoned")?;
    if slot.is_some() {
        return Err("a recording is already running".into());
    }

    release_batch_model(&state);

    let configs = tracks
        .into_iter()
        .map(|track| hacky_core::capture::CaptureConfig {
            name: track.name,
            endpoint: track.endpoint,
            device_name: track.device_name.filter(|name| !name.is_empty()),
            raw_path: PathBuf::new(),
            live,
        })
        .collect();

    let session = Session::start(SessionConfig {
        tracks: configs,
        output_dir: PathBuf::from(output_dir),
        prefix,
        live_transcription: live,
    })
    .map_err(|e| e.to_string())?;

    if live {
        match start_live_pass(&session, &live_model) {
            Ok((pass, receiver)) => {
                *state.live.lock().map_err(|_| "state is poisoned")? = Some(receiver);
                *state.live_pass.lock().map_err(|_| "state is poisoned")? = Some(pass);
            }
            Err(error) => {
                // Every endpoint is already open and recording by this point, and the
                // session never reaches `slot` if we return here — so it would be dropped
                // with nothing able to stop it. Shut it down properly instead, or a
                // missing model file leaves the machine recording invisibly and every
                // later Record click stacks another set of threads on top. The live
                // checkbox is on by default, so this is an ordinary path, not a rare one.
                if let Err(stop_error) = session.stop(false) {
                    tracing::error!(
                        %stop_error,
                        "could not stop cleanly after the live pass failed to start"
                    );
                }
                return Err(error);
            }
        }
    }

    // The transcript pane now belongs to the recording that is starting.
    *state.subject.lock().map_err(|_| "state is poisoned")? = None;
    *slot = Some(session);
    Ok(())
}

/// English models the live pass can use, best first.
///
/// The preview runs at around one per cent of real time on a GPU, so what limits its
/// accuracy is the model, not the machine. Whichever of these is installed and largest
/// gets used, which means downloading a better one is the whole of the upgrade.
#[cfg(feature = "transcribe")]
const LIVE_MODELS: [&str; 4] = [
    "ggml-medium.en.bin",
    "ggml-small.en.bin",
    "ggml-base.en.bin",
    "ggml-tiny.en.bin",
];

/// Pick the model for the live pass: what was asked for if it exists, else the best
/// installed.
///
/// Falling back rather than failing matters because the window ships with the live
/// checkbox ticked. A hard-coded path that happens not to exist used to take the whole
/// recording down with it.
#[cfg(feature = "transcribe")]
fn resolve_live_model(requested: &str) -> Result<PathBuf, String> {
    if !requested.is_empty() {
        let path = PathBuf::from(requested);
        if path.exists() {
            return Ok(path);
        }
        tracing::warn!(
            requested,
            "requested live model is missing; looking for another"
        );
    }

    let dir = Path::new("models");
    for name in LIVE_MODELS {
        let candidate = dir.join(name);
        if candidate.exists() {
            return Ok(candidate);
        }
    }

    Err(format!(
        "no live transcription model found in {}. Run run.bat menu, option [6], to download one.",
        dir.display()
    ))
}

#[cfg(feature = "transcribe")]
fn start_live_pass(
    session: &Session,
    live_model: &str,
) -> Result<(LivePassHandle, Receiver<LiveSegment>), String> {
    use hacky_core::transcribe::{LiveTranscriber, TranscribeOptions};

    let model_path = resolve_live_model(live_model)?;
    tracing::info!(model = %model_path.display(), "live pass model");

    let options = TranscribeOptions {
        model_path,
        language: Some("en".to_string()),
        ..TranscribeOptions::default()
    };

    let (tx, rx) = std::sync::mpsc::channel();
    let inner = LiveTranscriber::spawn(session.live_sources().to_vec(), options, tx)
        .map_err(|e| e.to_string())?;

    Ok((LivePassHandle { inner }, rx))
}

#[cfg(not(feature = "transcribe"))]
fn start_live_pass(
    _session: &Session,
    _live_model: &str,
) -> Result<(LivePassHandle, Receiver<LiveSegment>), String> {
    Err("this build has no transcription support; rebuild with scripts/build-transcribe.ps1".into())
}

/// Called on a timer by the UI. Returns only what is new since the last call.
#[tauri::command]
fn poll(state: State<'_, AppState>) -> Result<Poll, String> {
    let session = state.session.lock().map_err(|_| "state is poisoned")?;

    let Some(session) = session.as_ref() else {
        return Ok(Poll {
            recording: false,
            paused: false,
            elapsed_secs: 0.0,
            waveforms: Vec::new(),
            lines: Vec::new(),
        });
    };

    let waveforms = session
        .drain_waveforms()
        .into_iter()
        .map(|update| WaveformUpdate {
            name: update.name,
            points: update.points,
        })
        .collect();

    let mut lines = Vec::new();
    if let Ok(receiver) = state.live.lock()
        && let Some(receiver) = receiver.as_ref()
    {
        // Non-blocking, because this runs on the UI's timer and must not stall it.
        while let Ok(segment) = receiver.try_recv() {
            lines.push(TranscriptLine::from_live(segment));
        }
    }

    Ok(Poll {
        recording: true,
        paused: session.is_paused(),
        elapsed_secs: session.elapsed_secs(),
        waveforms,
        lines,
    })
}

fn set_paused(state: &AppState, paused: bool) -> Result<(), String> {
    let session = state.session.lock().map_err(|_| "state is poisoned")?;
    let session = session.as_ref().ok_or("no recording is running")?;
    session.set_paused(paused);
    Ok(())
}

/// Keep recording, but silence, until resumed. See [`Session::set_paused`].
#[tauri::command]
fn pause_session(state: State<'_, AppState>) -> Result<(), String> {
    set_paused(&state, true)
}

#[tauri::command]
fn resume_session(state: State<'_, AppState>) -> Result<(), String> {
    set_paused(&state, false)
}

/// Marked `async` so Tauri runs it off the window's event loop. Converting every track is
/// a full read, resample and WAV write; on the UI thread that freezes the window and
/// Windows paints "Not Responding" over it. Nothing here holds a lock across an await —
/// there are no awaits — so the plain `Mutex` state is still correct on a worker thread.
#[tauri::command(async)]
fn stop_session(
    app: tauri::AppHandle,
    state: State<'_, AppState>,
    keep_raw: bool,
    batch_model: String,
) -> Result<StopResult, String> {
    let session = state
        .session
        .lock()
        .map_err(|_| "state is poisoned")?
        .take()
        .ok_or("no recording is running")?;

    let summary = session.stop(keep_raw).map_err(|e| e.to_string())?;

    // Stopped after the session so the tail of each track still reaches the preview.
    if let Some(pass) = state
        .live_pass
        .lock()
        .map_err(|_| "state is poisoned")?
        .take()
    {
        pass.finish();
    }

    // Collect that tail before letting go of the receiver. `pass.finish()` above joins
    // the worker, which transcribes every remaining window on the way out; dropping the
    // receiver first would pay for all of it and then discard the result unread, which is
    // the opposite of what the comment above promises. The UI's poll timer has already
    // stopped by now, so these lines have nowhere else to arrive.
    let mut lines = Vec::new();
    if let Some(receiver) = state.live.lock().map_err(|_| "state is poisoned")?.take() {
        while let Ok(segment) = receiver.try_recv() {
            lines.push(TranscriptLine::from_live(segment));
        }
    }

    let result = StopResult {
        lines,
        stem: summary.stem.clone(),
        output_dir: summary.output_dir.display().to_string(),
        tracks: summary
            .tracks
            .iter()
            .map(|track| FinishedSummary {
                name: track.name.clone(),
                device_name: track.device_name.clone(),
                wav_path: track.wav_path.display().to_string(),
                duration_secs: track.duration_secs,
                silence_filled_frames: track.stats.silence_inserted_frames,
                overlap_trimmed_frames: track.stats.overlap_dropped_frames,
            })
            .collect(),
    };

    // What the batch pass will work on. The samples the session handed back are dropped
    // here: the WAVs are what the pass reads.
    *state.subject.lock().map_err(|_| "state is poisoned")? = Some(BatchSubject {
        stem: summary.stem,
        output_dir: summary.output_dir,
        tracks: summary
            .tracks
            .into_iter()
            .map(|track| SubjectTrack {
                name: track.name,
                wav_path: track.wav_path,
            })
            .collect(),
    });

    // Started after everything above has been written, not before: the load reads
    // gigabytes from disk, and the WAV conversion had the disk first.
    warm_batch_model(app, batch_model);

    Ok(result)
}

/// Let go of the batch model before the live one loads, so a GPU with less memory than a
/// workstation does not have to hold both. The lock is only tried: a pass or a warm-up
/// that is using the model right now is not worth blocking a Record click on, and the
/// model is simply kept in that case.
fn release_batch_model(state: &AppState) {
    #[cfg(feature = "transcribe")]
    if let Ok(mut batch) = state.batch.try_lock()
        && batch.loaded.take().is_some()
    {
        tracing::info!("batch model released for the recording");
    }
    #[cfg(not(feature = "transcribe"))]
    let _ = state;
}

/// Load the batch model in the background, so it is on the GPU by the time Re-transcribe
/// is clicked. A model already loaded from the same file is kept as it is.
#[cfg(feature = "transcribe")]
fn warm_batch_model(app: tauri::AppHandle, model: String) {
    use tauri::Manager;

    let spawned = std::thread::Builder::new()
        .name("batch-warm".into())
        .spawn(move || {
            let state = app.state::<AppState>();
            let mut batch = state
                .batch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if batch
                .loaded
                .as_ref()
                .is_some_and(|loaded| loaded.model_path() == Path::new(&model))
            {
                return;
            }
            // Dropped before the load rather than after, so two models are never on
            // the GPU at once.
            batch.loaded = None;
            tracing::info!(model, "warming the batch model");
            match load_batch_model(&model) {
                Ok(loaded) => batch.loaded = Some(loaded),
                // Not an error yet: if the file is missing, Re-transcribe will say so
                // when it is clicked, which is when the message can be acted on.
                Err(error) => tracing::warn!(%error, "could not warm the batch model"),
            }
        });
    if let Err(error) = spawned {
        tracing::warn!(%error, "could not start warming the batch model");
    }
}

#[cfg(not(feature = "transcribe"))]
fn warm_batch_model(_app: tauri::AppHandle, _model: String) {}

#[cfg(feature = "transcribe")]
fn load_batch_model(model: &str) -> Result<hacky_core::transcribe::Transcriber, String> {
    use hacky_core::transcribe::{TranscribeOptions, Transcriber};

    let options = TranscribeOptions {
        model_path: PathBuf::from(model),
        language: Some("en".to_string()),
        ..TranscribeOptions::default()
    };
    Transcriber::load(options).map_err(|e| e.to_string())
}

/// Re-transcribe the current session in full. This result replaces the live text.
///
/// `async` for the same reason as [`stop_session`], and more urgently: this loads a model
/// and runs it over every track, which is minutes of work, not seconds.
///
/// Progress goes back over `on_progress` as it happens, since the call itself only
/// returns at the end. `None` means the pass was cancelled: the window keeps what it
/// was showing.
#[tauri::command(async)]
fn transcribe_last(
    state: State<'_, AppState>,
    model: String,
    formats: Vec<String>,
    on_progress: Channel<BatchProgressEvent>,
) -> Result<Option<Vec<TranscriptLine>>, String> {
    // Cloned out rather than held: the pass takes a minute, and nothing else should
    // have to wait behind it to look at what the window is showing.
    let subject = state
        .subject
        .lock()
        .map_err(|_| "state is poisoned")?
        .clone()
        .ok_or("nothing has been recorded or opened yet")?;
    run_batch_pass(&state, &subject, &model, &formats, &on_progress)
}

/// Ask a running batch pass to stop. Returns at once; the pass itself returns within a
/// token or an encoder pass and reports as cancelled.
#[tauri::command]
fn cancel_transcribe(state: State<'_, AppState>) {
    state.cancel_batch.store(true, Ordering::Relaxed);
    tracing::info!("batch pass cancel requested");
}

/// Read a track's WAV back as mono at the target rate, which is how it was written.
#[cfg(feature = "transcribe")]
fn load_track(track: &SubjectTrack) -> Result<Vec<f32>, String> {
    let (samples, rate) = hacky_core::writer::read_wav_mono(&track.wav_path)
        .map_err(|e| format!("could not read {}: {e}", track.wav_path.display()))?;
    hacky_core::resample::resample_mono(&samples, rate, hacky_core::TARGET_SAMPLE_RATE)
        .map_err(|e| e.to_string())
}

/// Listen for laughter on every track, if this build can and the config asks for it.
///
/// Returns nothing rather than failing. The words are the point of the batch pass, and a
/// transcript missing its laughter is a far smaller loss than no transcript at all, so a
/// missing model or a tagger error is logged and the pass is skipped.
#[cfg(feature = "transcribe")]
#[cfg_attr(not(feature = "tone"), allow(unused_variables))]
fn tone_pass(
    state: &AppState,
    audio: &[hacky_core::TrackAudio<'_>],
) -> Option<(Vec<hacky_core::merge::LaughEvent>, f32)> {
    #[cfg(not(feature = "tone"))]
    {
        None
    }
    #[cfg(feature = "tone")]
    {
        let settings = config::read_settings(std::path::Path::new(config::CONFIG_FILE)).tone;
        if !settings.enabled {
            // Logged rather than passed over in silence: a transcript with no events and
            // one written by a pass that never ran look identical from the outside, and
            // this is the only record of which happened.
            tracing::info!("tone pass not enabled in config.toml; no laughter detection");
            return None;
        }
        let options = hacky_core::tone::ToneOptions {
            threshold: settings.threshold,
            ..hacky_core::tone::ToneOptions::default()
        };
        match hacky_core::tone::tag_tracks(audio, options, Some(&state.cancel_batch)) {
            // The threshold travels with the events: the legend has to describe the pass
            // that actually ran, not the default it might not have used.
            Ok(events) => Some((events, settings.threshold)),
            Err(error) => {
                tracing::warn!(%error, "tone pass skipped; transcript written without events");
                None
            }
        }
    }
}

/// Write the transcript files for a session: the formats asked for, and always JSON.
///
/// JSON is what the session list opens and what a rename rewrites from. It is written
/// last so a JSON failure does not leave the others behind it unwritten.
fn write_transcript_files(
    subject: &BatchSubject,
    entries: &[Entry],
    legend: Option<&Legend>,
    formats: &[TranscriptFormat],
) -> Result<(), String> {
    let stem_path = subject.output_dir.join(&subject.stem);
    let mut wanted: Vec<TranscriptFormat> = Vec::new();
    for format in formats {
        if *format != TranscriptFormat::Json && !wanted.contains(format) {
            wanted.push(*format);
        }
    }
    wanted.push(TranscriptFormat::Json);

    for format in wanted {
        let path = stem_path.with_extension(format.extension());
        let body = match legend {
            Some(legend) => format.render_entries(entries, &subject.stem, legend),
            // No pass ran, so nothing claims one did: the plain list of lines.
            None => {
                let speech: Vec<LabeledSegment> = entries
                    .iter()
                    .filter_map(|entry| match entry {
                        Entry::Speech { segment, .. } => Some(segment.clone()),
                        Entry::Event(_) => None,
                    })
                    .collect();
                format.render(&speech, &subject.stem)
            }
        }
        .map_err(|e| e.to_string())?;
        std::fs::write(&path, body)
            .map_err(|e| format!("could not write {}: {e}", path.display()))?;
    }
    Ok(())
}

/// The formats the window asked for, by name, checked before any work is done.
#[cfg(feature = "transcribe")]
fn parse_formats(names: &[String]) -> Result<Vec<TranscriptFormat>, String> {
    names
        .iter()
        .map(|name| {
            TranscriptFormat::parse(name)
                .ok_or_else(|| format!("unknown transcript format {name:?}"))
        })
        .collect()
}

#[cfg(feature = "transcribe")]
fn run_batch_pass(
    state: &AppState,
    subject: &BatchSubject,
    model: &str,
    formats: &[String],
    on_progress: &Channel<BatchProgressEvent>,
) -> Result<Option<Vec<TranscriptLine>>, String> {
    use hacky_core::merge;
    use hacky_core::transcribe::{BatchProgress, TrackAudio};

    // Check the format names before loading a model and spending minutes on inference.
    // Rejecting one from inside the write loop below threw away all of that work and left
    // a half-written set of files behind.
    let formats = parse_formats(formats)?;

    // A cancel from a previous pass must not cancel this one.
    state.cancel_batch.store(false, Ordering::Relaxed);
    let cancelled = || state.cancel_batch.load(Ordering::Relaxed);

    let track_count = subject.tracks.len();
    let report = |stage: &'static str, track: &str, tracks_done: usize, fraction: f64| {
        // A window that has gone away has nothing to be told; the pass still finishes
        // and writes its files.
        let _ = on_progress.send(BatchProgressEvent {
            stage,
            track: track.to_string(),
            fraction,
            tracks_done,
            track_count,
        });
    };

    // Reported before taking the lock, because the lock is what a warm-up in progress
    // is holding, and waiting on it is the load as far as the window is concerned.
    report("loading", "", 0, 0.0);

    // The audio first, and before the model lock: a missing file fails now rather than
    // after a load, and the read overlaps a warm-up that is still running.
    let mut samples = Vec::with_capacity(track_count);
    for track in &subject.tracks {
        samples.push(load_track(track)?);
    }

    let mut batch = state.batch.lock().map_err(|_| "state is poisoned")?;
    if cancelled() {
        return Ok(None);
    }
    if batch
        .loaded
        .as_ref()
        .is_none_or(|loaded| loaded.model_path() != Path::new(model))
    {
        batch.loaded = None;
        batch.loaded = Some(load_batch_model(model)?);
    }
    let Some(transcriber) = batch.loaded.as_ref() else {
        return Err("the batch model is not loaded".into());
    };

    let audio: Vec<TrackAudio<'_>> = subject
        .tracks
        .iter()
        .zip(&samples)
        .map(|(track, samples)| TrackAudio {
            name: &track.name,
            samples,
        })
        .collect();
    let sink = |progress: BatchProgress| {
        report(
            "transcribing",
            &progress.track,
            progress.tracks_done,
            progress.fraction(),
        );
    };
    let transcripts = match transcriber.transcribe_tracks(&audio, &sink, Some(&state.cancel_batch))
    {
        Ok(transcripts) => transcripts,
        Err(hacky_core::Error::Cancelled) => return Ok(None),
        Err(error) => return Err(error.to_string()),
    };
    report("writing", "", track_count, 1.0);

    let events = tone_pass(state, &audio);
    let merged = merge::merge(&transcripts);
    let joined = merge::coalesce(&merged, merge::pause_break_gap());
    let legend = events
        .as_ref()
        .map(|(_, threshold)| Legend::for_threshold(*threshold));
    let entries = merge::with_events(
        joined.clone(),
        events.map(|(events, _)| events).unwrap_or_default(),
        hacky_core::tone::DEFAULT_REACTION_LOOKBACK_SECS,
    );
    write_transcript_files(subject, &entries, legend.as_ref(), &formats)?;

    Ok(Some(TranscriptLine::from_entries(entries)))
}

#[cfg(not(feature = "transcribe"))]
fn run_batch_pass(
    _state: &AppState,
    _subject: &BatchSubject,
    _model: &str,
    _formats: &[String],
    _on_progress: &Channel<BatchProgressEvent>,
) -> Result<Option<Vec<TranscriptLine>>, String> {
    Err("this build has no transcription support; rebuild with scripts/build-transcribe.ps1".into())
}

/// The transcript the window is showing, in one of the file formats. Nothing is written;
/// this is for the viewer.
#[tauri::command]
fn render_transcript(
    lines: Vec<TranscriptLine>,
    format: String,
    title: String,
) -> Result<String, String> {
    let format = TranscriptFormat::parse(&format)
        .ok_or_else(|| format!("unknown transcript format {format:?}"))?;

    // Events on screen mean a tone pass produced them, so the rendering says so. With
    // none, this is the transcript it always was.
    if lines.iter().any(|line| line.event.is_some()) {
        let entries = TranscriptLine::into_entries(lines);
        // The window does not carry the threshold its events were found at, so the
        // configured one is the closest thing to the truth available here. It is the same
        // value the pass read, unless it was edited in between.
        // The window holds the events but not the reaction copies listed under a line, so
        // the legend for this rendering does not describe them.
        let legend = Legend::for_threshold(
            config::read_settings(std::path::Path::new(config::CONFIG_FILE))
                .tone
                .threshold,
        )
        .without_reactions();
        return format
            .render_entries(&entries, &title, &legend)
            .map_err(|e| e.to_string());
    }

    let segments: Vec<LabeledSegment> = lines
        .into_iter()
        .map(TranscriptLine::into_labeled)
        .collect();
    format.render(&segments, &title).map_err(|e| e.to_string())
}

/// Write the transcript the window is showing to a file the user picks.
///
/// The body is rendered here rather than lifted out of the window, so what lands on disk
/// is the same bytes the session's own files carry — the viewer holds highlighted HTML,
/// which is a rendering of a rendering.
///
/// Returns the path written, or `None` when the dialog was dismissed. Cancelling is an
/// answer, not a failure, and the window says nothing about it.
///
/// Declared `async` so the blocking dialog runs off the main thread. On the main thread
/// it would be waiting on the event loop that has to pump it.
#[tauri::command(async)]
fn save_transcript_as(
    app: tauri::AppHandle,
    lines: Vec<TranscriptLine>,
    format: String,
    title: String,
) -> Result<Option<String>, String> {
    let parsed = TranscriptFormat::parse(&format)
        .ok_or_else(|| format!("unknown transcript format {format:?}"))?;
    let body = render_transcript(lines, format, title.clone())?;

    let config_path = Path::new(config::CONFIG_FILE);
    let settings = config::read_settings(config_path);
    let mut chooser = app
        .dialog()
        .file()
        .set_title("Save transcript")
        .set_file_name(suggested_file_name(&title, parsed.extension()))
        .add_filter(format_label(parsed), &[parsed.extension()]);
    if let Some(dir) = start_directory(&settings) {
        chooser = chooser.set_directory(dir);
    }
    // Owned by the window, so it cannot open behind the window that asked for it.
    if let Some(window) = app.get_webview_window("main") {
        chooser = chooser.set_parent(&window);
    }

    let Some(chosen) = chooser.blocking_save_file() else {
        tracing::debug!("save dialog dismissed");
        return Ok(None);
    };
    let path = chosen
        .into_path()
        .map_err(|error| format!("that is not a path this can write to: {error}"))?;

    std::fs::write(&path, body)
        .map_err(|error| format!("could not write {}: {error}", path.display()))?;

    // Remembering where it went is a convenience, so a config that will not take the
    // setting loses the convenience and nothing else. The file is already written.
    if let Some(dir) = path.parent()
        && let Err(error) = config::remember_save_dir(config_path, dir)
    {
        tracing::warn!(%error, "could not remember the save folder");
    }

    tracing::info!(path = %path.display(), "transcript saved");
    Ok(Some(path.display().to_string()))
}

/// Where the save dialog opens: where the last one landed, else the output folder.
///
/// A remembered folder that has been deleted or unplugged since is skipped rather than
/// handed to the dialog, which would open somewhere arbitrary instead. Both are made
/// absolute, because `output_dir` is normally relative to the working directory and a
/// dialog has no reason to share it.
fn start_directory(settings: &config::AppConfig) -> Option<PathBuf> {
    let remembered = Path::new(&settings.export.last_dir);
    let candidate = if !settings.export.last_dir.is_empty() && remembered.is_dir() {
        remembered
    } else {
        Path::new(&settings.session.output_dir)
    };
    if !candidate.is_dir() {
        return None;
    }
    std::path::absolute(candidate).ok()
}

/// The name the dialog opens with: the session's own stem, and the format's extension.
///
/// The stem is generated from a timestamp, so this is belt and braces — but a title can
/// also arrive from a renamed session, and a file name is not a place to find out that
/// something in it is a path separator.
fn suggested_file_name(title: &str, extension: &str) -> String {
    let cleaned: String = title
        .chars()
        .map(|c| {
            if c.is_control() || r#"<>:"/\|?*"#.contains(c) {
                '_'
            } else {
                c
            }
        })
        .collect();
    let stem = cleaned.trim().trim_matches('.').trim();
    let stem = if stem.is_empty() { "transcript" } else { stem };
    format!("{stem}.{extension}")
}

/// What the file type is called in the dialog's filter list.
fn format_label(format: TranscriptFormat) -> &'static str {
    match format {
        TranscriptFormat::Markdown => "Markdown",
        TranscriptFormat::Srt => "SubRip subtitles",
        TranscriptFormat::Json => "JSON",
    }
}

/// Every session in the output folder, newest first.
///
/// A session is a manifest. It is written before any audio exists and never removed, so
/// it is the one file every session has, whatever else happened to it.
#[tauri::command]
fn list_sessions(output_dir: String) -> Result<Vec<SessionInfo>, String> {
    let dir = PathBuf::from(output_dir);
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        // A folder that does not exist yet has no sessions; that is not an error.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("could not read {}: {error}", dir.display())),
    };

    let mut sessions = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        // Suffix, not extension: the transcript is `<stem>.json` too.
        if !name.ends_with(stream::MANIFEST_SUFFIX) {
            continue;
        }
        let manifest = match SessionManifest::read(&path) {
            Ok(manifest) => manifest,
            Err(error) => {
                tracing::warn!(path = %path.display(), %error, "skipping unreadable manifest");
                continue;
            }
        };

        let subject = BatchSubject::from_manifest(&manifest, &dir);
        sessions.push(SessionInfo {
            has_transcript: subject.transcript_path().exists(),
            has_markdown: subject.transcript_path().with_extension("md").exists(),
            needs_recovery: manifest
                .tracks
                .iter()
                .any(|track| dir.join(&track.raw_file).exists()),
            wavs_present: !subject.tracks.is_empty()
                && subject.tracks.iter().all(|track| track.wav_path.exists()),
            tracks: manifest
                .tracks
                .iter()
                .map(|track| SessionTrackInfo {
                    name: track.name.clone(),
                    device_name: track.device_name.clone(),
                })
                .collect(),
            stem: manifest.stem,
            started_at: manifest.started_at,
        });
    }

    // Newest first by the manifest's own clock; the stem breaks ties and orders any
    // manifest with an unreadable time.
    sessions.sort_by(|a, b| {
        b.started_at
            .cmp(&a.started_at)
            .then_with(|| b.stem.cmp(&a.stem))
    });
    Ok(sessions)
}

/// Make a past session the subject of the transcript pane. Returns its transcript if it
/// has one; an empty list otherwise, in which case Re-transcribe produces it.
#[tauri::command]
fn open_session(
    state: State<'_, AppState>,
    output_dir: String,
    stem: String,
) -> Result<Vec<TranscriptLine>, String> {
    if state
        .session
        .lock()
        .map_err(|_| "state is poisoned")?
        .is_some()
    {
        return Err("stop the recording before opening another session".into());
    }

    let dir = PathBuf::from(output_dir);
    let manifest = SessionManifest::read(&SessionManifest::path_for(&dir, &stem))
        .map_err(|e| e.to_string())?;
    let subject = BatchSubject::from_manifest(&manifest, &dir);

    let lines = match std::fs::read_to_string(subject.transcript_path()) {
        Ok(json) => {
            let (_legend, entries) = merge::parse_transcript(&json)
                .map_err(|e| format!("could not parse the transcript for {stem}: {e}"))?;
            TranscriptLine::from_entries(entries)
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => return Err(format!("could not read the transcript for {stem}: {error}")),
    };

    tracing::info!(stem, lines = lines.len(), "session opened");
    *state.subject.lock().map_err(|_| "state is poisoned")? = Some(subject);
    *state.live.lock().map_err(|_| "state is poisoned")? = None;
    Ok(lines)
}

/// Rebuild the WAVs of a session that did not stop cleanly, from the raw stream files
/// it left behind. Returns the WAVs written.
#[tauri::command(async)]
fn recover_session(output_dir: String, stem: String) -> Result<Vec<String>, String> {
    let dir = Path::new(&output_dir);
    let manifest_path = SessionManifest::path_for(dir, &stem);
    let written = stream::recover(&manifest_path).map_err(|e| e.to_string())?;

    // The raw streams have been turned into WAVs, which is what a clean stop does
    // before removing them. Left behind, they would keep the session flagged as
    // needing recovery, and every click would redo the conversion.
    let manifest = SessionManifest::read(&manifest_path).map_err(|e| e.to_string())?;
    for track in &manifest.tracks {
        let raw_path = dir.join(&track.raw_file);
        match std::fs::remove_file(&raw_path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                tracing::warn!(path = %raw_path.display(), %error, "could not remove a recovered raw stream")
            }
        }
    }

    tracing::info!(stem, tracks = written.len(), "session recovered");
    Ok(written
        .into_iter()
        .map(|path| path.display().to_string())
        .collect())
}

/// Give a speaker of the current session a new name, in every transcript file the
/// session has and in its manifest. The audio files keep their names: the raw stream
/// name in the manifest is what recovery keys on, and a player may have a WAV open.
#[tauri::command]
fn rename_speaker(state: State<'_, AppState>, from: String, to: String) -> Result<(), String> {
    let to = to.trim().to_string();
    if to.is_empty() {
        return Err("a speaker needs a name".into());
    }
    if from == to {
        return Ok(());
    }

    let mut subject_slot = state.subject.lock().map_err(|_| "state is poisoned")?;
    let subject = subject_slot
        .as_mut()
        .ok_or("nothing has been recorded or opened yet")?;
    if subject.tracks.iter().any(|track| track.name == to) {
        return Err(format!("there is already a track called {to}"));
    }

    // The transcript files, regenerated from the JSON so every format agrees. A session
    // with no JSON yet has nothing on disk to rename; the window relabels its own lines.
    // Unless it has a Markdown transcript alone — the command line's default — which
    // cannot be relabeled reliably from its text and would be left saying the old name.
    let transcript_path = subject.transcript_path();
    if !transcript_path.exists() && transcript_path.with_extension("md").exists() {
        return Err(
            "this session's transcript is Markdown only; re-transcribe it first so the \
             files can be renamed"
                .into(),
        );
    }
    if transcript_path.exists() {
        let json = std::fs::read_to_string(&transcript_path)
            .map_err(|e| format!("could not read {}: {e}", transcript_path.display()))?;
        let (legend, mut entries) = merge::parse_transcript(&json)
            .map_err(|e| format!("could not parse {}: {e}", transcript_path.display()))?;
        merge::rename_speaker(&mut entries, &from, &to);
        let stem_path = subject.output_dir.join(&subject.stem);
        let mut formats = vec![TranscriptFormat::Json];
        for format in [TranscriptFormat::Markdown, TranscriptFormat::Srt] {
            if stem_path.with_extension(format.extension()).exists() {
                formats.push(format);
            }
        }
        write_transcript_files(subject, &entries, legend.as_ref(), &formats)?;
    }

    // The manifest, so the session list shows the new name.
    let manifest_path = SessionManifest::path_for(&subject.output_dir, &subject.stem);
    if manifest_path.exists() {
        let mut manifest = SessionManifest::read(&manifest_path).map_err(|e| e.to_string())?;
        for track in &mut manifest.tracks {
            if track.name == from {
                track.name = to.clone();
            }
        }
        manifest
            .write(&subject.output_dir)
            .map_err(|e| e.to_string())?;
    }

    for track in &mut subject.tracks {
        if track.name == from {
            track.name = to.clone();
        }
    }
    tracing::info!(stem = %subject.stem, from, to, "speaker renamed");
    Ok(())
}

/// Discard the current transcript and the session it came from.
///
/// Refused while a recording is running: the session would keep appending to a transcript
/// the user believes they cleared, and the subject this drops is the one `stop_session`
/// is about to write.
#[tauri::command]
fn reset_transcript(state: State<'_, AppState>) -> Result<(), String> {
    if state
        .session
        .lock()
        .map_err(|_| "state is poisoned")?
        .is_some()
    {
        return Err("stop the recording before resetting the transcript".into());
    }

    *state.subject.lock().map_err(|_| "state is poisoned")? = None;
    *state.live.lock().map_err(|_| "state is poisoned")? = None;

    // The files stay on disk. This clears what the window is holding, not the
    // recording itself, which is still there in the session list.
    tracing::info!("transcript reset");
    Ok(())
}

#[tauri::command]
fn transcription_available() -> bool {
    cfg!(feature = "transcribe")
}

pub fn run() {
    let _guard =
        hacky_core::logging::init(std::path::Path::new(hacky_core::logging::DEFAULT_LOG_DIR));

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .manage(AppState::default())
        .invoke_handler(tauri::generate_handler![
            list_devices,
            start_session,
            stop_session,
            pause_session,
            resume_session,
            poll,
            transcribe_last,
            cancel_transcribe,
            transcription_available,
            reset_transcript,
            render_transcript,
            save_transcript_as,
            list_sessions,
            open_session,
            recover_session,
            rename_speaker,
            config::load_config,
            config::save_config,
        ])
        .run(tauri::generate_context!())
        .expect("failed to start the application");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segment(speaker: &str, start: f64, end: f64, text: &str) -> LabeledSegment {
        LabeledSegment {
            speaker: speaker.to_string(),
            start_secs: start,
            end_secs: end,
            text: text.to_string(),
            confidence: 1.0,
            no_speech: 0.0,
            words: Vec::new(),
        }
    }

    fn laugh(speaker: &str, start: f64, end: f64) -> hacky_core::merge::LaughEvent {
        hacky_core::merge::LaughEvent {
            speaker: speaker.to_string(),
            event: hacky_core::merge::EventKind::Laughter,
            start_secs: start,
            end_secs: end,
            peak: 0.8,
            // Deliberately not the default, so a round trip that quietly resets the class
            // fails instead of passing.
            class: hacky_core::tone::LaughClass::BellyLaugh,
        }
    }

    #[test]
    fn the_window_is_given_events_as_well_as_speech() {
        let entries = merge::with_events(
            vec![segment("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track B", 3.0, 4.0)],
            3.0,
        );
        let lines = TranscriptLine::from_entries(entries);

        assert_eq!(lines.len(), 2);
        assert!(lines[0].event.is_none(), "the line that was said");
        assert_eq!(lines[1].event, Some(hacky_core::merge::EventKind::Laughter));
        assert_eq!(lines[1].track, "Track B");
        assert_eq!(lines[1].peak, Some(0.8));
    }

    #[test]
    fn an_event_line_survives_the_round_trip_through_the_window() {
        // The window hands its lines back to render_transcript, and an event must come
        // back as an event rather than as a line someone said.
        let entries = merge::with_events(
            vec![segment("Track A", 0.0, 2.0, "alpha")],
            vec![laugh("Track B", 3.0, 4.0)],
            3.0,
        );
        let lines = TranscriptLine::from_entries(entries);
        let back = TranscriptLine::into_entries(lines);

        assert!(matches!(back[0], Entry::Speech { .. }));
        match &back[1] {
            Entry::Event(event) => {
                assert_eq!(event.speaker, "Track B");
                assert_eq!(event.peak, 0.8, "the score survives");
                assert_eq!(
                    event.class,
                    hacky_core::tone::LaughClass::BellyLaugh,
                    "the class survives; it used to be reset to the default"
                );
            }
            Entry::Speech { .. } => panic!("an event came back as speech"),
        }
    }

    #[test]
    fn a_transcript_with_no_events_reaches_the_window_unchanged() {
        let entries =
            merge::with_events(vec![segment("Track A", 0.0, 2.0, "alpha")], Vec::new(), 3.0);
        let lines = TranscriptLine::from_entries(entries);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].event.is_none());
        assert_eq!(lines[0].text, "alpha");
    }

    #[test]
    fn a_saved_file_is_named_after_the_session_and_the_format() {
        assert_eq!(
            suggested_file_name("session_2026-01-02_030405", "json"),
            "session_2026-01-02_030405.json"
        );
        assert_eq!(suggested_file_name("notes", "md"), "notes.md");
    }

    #[test]
    fn a_name_that_is_not_a_file_name_is_made_into_one() {
        // A renamed session reaches this as a title. A file name is not the place to
        // find out that something in it is a path separator.
        assert_eq!(suggested_file_name(r"a/b\c", "srt"), "a_b_c.srt");
        assert_eq!(suggested_file_name("what? *", "md"), "what_ _.md");
        assert_eq!(suggested_file_name("   ", "json"), "transcript.json");
        assert_eq!(suggested_file_name("", "json"), "transcript.json");
    }

    /// A directory that exists, to point the dialog at.
    fn scratch_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hacky-recorder-save-test-{}-{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn settings(last_dir: &str, output_dir: &str) -> config::AppConfig {
        config::AppConfig {
            session: config::SessionConfig {
                output_dir: output_dir.to_string(),
                live_transcript: true,
            },
            export: config::ExportConfig {
                last_dir: last_dir.to_string(),
            },
            ..config::AppConfig::default()
        }
    }

    #[test]
    fn the_dialog_opens_where_the_last_save_landed() {
        let remembered = scratch_dir("remembered");
        let output = scratch_dir("output");
        let chosen = start_directory(&settings(
            &remembered.to_string_lossy(),
            &output.to_string_lossy(),
        ))
        .expect("a folder that exists is offered");
        assert_eq!(chosen, remembered);
    }

    #[test]
    fn a_remembered_folder_that_is_gone_falls_back_to_the_output_folder() {
        let output = scratch_dir("fallback");
        let missing = output.join("deleted-since");
        let chosen = start_directory(&settings(
            &missing.to_string_lossy(),
            &output.to_string_lossy(),
        ))
        .expect("the output folder is still there");
        assert_eq!(chosen, output);
    }

    #[test]
    fn nothing_is_offered_when_neither_folder_exists() {
        let gone = scratch_dir("neither").join("not-here");
        assert!(
            start_directory(&settings(&gone.to_string_lossy(), &gone.to_string_lossy())).is_none()
        );
    }

    #[test]
    fn a_relative_output_folder_is_made_absolute_for_the_dialog() {
        // output_dir is normally "recordings", relative to the working directory. A
        // dialog has no reason to share that, and would open somewhere arbitrary.
        let chosen = start_directory(&settings("", ".")).expect("the working directory exists");
        assert!(chosen.is_absolute(), "the dialog was given {chosen:?}");
    }
}
