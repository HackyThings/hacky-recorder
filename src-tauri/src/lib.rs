//! Desktop front end.
//!
//! The window owns no audio logic. It configures tracks, starts and stops a
//! [`hacky_core::session::Session`], and polls it for the waveform and transcript data the
//! UI draws. Everything that matters lives in `hacky-core`, which is also why the CLI and
//! this app cannot drift apart.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::mpsc::Receiver;

use serde::{Deserialize, Serialize};
use tauri::State;

use hacky_core::devices::{self, Endpoint};
use hacky_core::live::LiveSegment;
use hacky_core::monitor::WaveformPoint;
use hacky_core::session::{Session, SessionConfig, SessionSummary};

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

#[derive(Debug, Clone, Serialize)]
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
}

#[derive(Debug, Clone, Serialize)]
pub struct Poll {
    pub recording: bool,
    pub elapsed_secs: f64,
    pub waveforms: Vec<WaveformUpdate>,
    pub lines: Vec<TranscriptLine>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StopResult {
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

/// Everything the window needs to remember between commands.
#[derive(Default)]
pub struct AppState {
    session: Mutex<Option<Session>>,
    live: Mutex<Option<Receiver<LiveSegment>>>,
    live_pass: Mutex<Option<LivePassHandle>>,
    last_summary: Mutex<Option<SessionSummary>>,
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

    let dir = std::path::Path::new("models");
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
            lines.push(TranscriptLine {
                track: segment.track,
                start_secs: segment.start_secs,
                end_secs: segment.end_secs,
                text: segment.text,
                provisional: true,
            });
        }
    }

    Ok(Poll {
        recording: true,
        elapsed_secs: session.elapsed_secs(),
        waveforms,
        lines,
    })
}

/// Marked `async` so Tauri runs it off the window's event loop. Converting every track is
/// a full read, resample and WAV write; on the UI thread that freezes the window and
/// Windows paints "Not Responding" over it. Nothing here holds a lock across an await —
/// there are no awaits — so the plain `Mutex` state is still correct on a worker thread.
#[tauri::command(async)]
fn stop_session(state: State<'_, AppState>, keep_raw: bool) -> Result<StopResult, String> {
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
            lines.push(TranscriptLine {
                track: segment.track,
                start_secs: segment.start_secs,
                end_secs: segment.end_secs,
                text: segment.text,
                provisional: true,
            });
        }
    }

    let result = StopResult {
        lines,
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

    // Kept so the batch pass can transcribe without re-reading the files from disk.
    *state.last_summary.lock().map_err(|_| "state is poisoned")? = Some(summary);

    Ok(result)
}

/// Re-transcribe the last recording in full. This result replaces the live text.
///
/// `async` for the same reason as [`stop_session`], and more urgently: this loads a model
/// and runs it over every track, which is minutes of work, not seconds.
#[tauri::command(async)]
fn transcribe_last(
    state: State<'_, AppState>,
    model: String,
    formats: Vec<String>,
) -> Result<Vec<TranscriptLine>, String> {
    let summary = state.last_summary.lock().map_err(|_| "state is poisoned")?;
    let summary = summary.as_ref().ok_or("nothing has been recorded yet")?;
    run_batch_pass(summary, &model, &formats)
}

#[cfg(feature = "transcribe")]
fn run_batch_pass(
    summary: &SessionSummary,
    model: &str,
    formats: &[String],
) -> Result<Vec<TranscriptLine>, String> {
    use hacky_core::merge;
    use hacky_core::transcribe::{TranscribeOptions, Transcriber};

    // Check the format names before loading a model and spending minutes on inference.
    // Rejecting one from inside the write loop below threw away all of that work and left
    // a half-written set of files behind.
    for format in formats {
        if !matches!(format.as_str(), "markdown" | "md" | "srt" | "json") {
            return Err(format!("unknown transcript format {format:?}"));
        }
    }

    let options = TranscribeOptions {
        model_path: PathBuf::from(model),
        language: Some("en".to_string()),
        ..TranscribeOptions::default()
    };
    let mut transcriber = Transcriber::load(options).map_err(|e| e.to_string())?;

    let mut transcripts = Vec::with_capacity(summary.tracks.len());
    for track in &summary.tracks {
        transcripts.push(
            transcriber
                .transcribe_track(&track.name, &track.samples)
                .map_err(|e| e.to_string())?,
        );
    }

    let merged = merge::merge(&transcripts);
    let joined = merge::coalesce(&merged, merge::pause_break_gap());
    let stem_path = summary.output_dir.join(&summary.stem);

    for format in formats {
        let (path, body) = match format.as_str() {
            // Both spellings, matching what the CLI has always accepted.
            "markdown" | "md" => (
                stem_path.with_extension("md"),
                merge::to_markdown(&joined, &summary.stem),
            ),
            "srt" => (stem_path.with_extension("srt"), merge::to_srt(&joined)),
            "json" => (
                stem_path.with_extension("json"),
                merge::to_json(&joined).map_err(|e| e.to_string())?,
            ),
            other => return Err(format!("unknown transcript format {other:?}")),
        };
        std::fs::write(&path, body).map_err(|e| e.to_string())?;
    }

    Ok(joined
        .into_iter()
        .map(|segment| TranscriptLine {
            track: segment.speaker,
            start_secs: segment.start_secs,
            end_secs: segment.end_secs,
            text: segment.text,
            provisional: false,
        })
        .collect())
}

#[cfg(not(feature = "transcribe"))]
fn run_batch_pass(
    _summary: &SessionSummary,
    _model: &str,
    _formats: &[String],
) -> Result<Vec<TranscriptLine>, String> {
    Err("this build has no transcription support; rebuild with scripts/build-transcribe.ps1".into())
}

/// Discard the current transcript and the recording it came from.
///
/// Refused while a recording is running: the session would keep appending to a transcript
/// the user believes they cleared, and the summary this drops is the one `stop_session`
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

    *state.last_summary.lock().map_err(|_| "state is poisoned")? = None;
    *state.live.lock().map_err(|_| "state is poisoned")? = None;

    // The WAV files stay on disk. This clears what the window is holding, not the
    // recording itself, which is still there to be transcribed again.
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
            poll,
            transcribe_last,
            transcription_available,
            reset_transcript,
        ])
        .run(tauri::generate_context!())
        .expect("failed to start the application");
}
