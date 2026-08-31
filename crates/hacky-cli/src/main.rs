//! Command line front end.
//!
//! Useful on its own, and useful as a way to exercise the core without the desktop UI in
//! the way.

mod tone;
mod transcription;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};

use transcription::Models;

/// Transcript formats the writers know how to produce.
const TRANSCRIPT_FORMATS: [&str; 4] = ["markdown", "md", "srt", "json"];

/// Parse `--duration`, rejecting anything the recording loop would panic on.
///
/// `Duration::from_secs_f64` panics on NaN, on a negative value, and on one too large to
/// represent. Left unchecked, `--duration nan` parses cleanly, opens every endpoint,
/// starts streaming, and only then brings the recording down partway through.
fn recording_seconds(text: &str) -> std::result::Result<f64, String> {
    let seconds: f64 = text
        .parse()
        .map_err(|_| format!("{text:?} is not a number of seconds"))?;
    if seconds <= 0.0 {
        return Err("--duration must be greater than zero".into());
    }
    std::time::Duration::try_from_secs_f64(seconds)
        .map_err(|_| format!("{seconds} is not a usable number of seconds"))?;
    Ok(seconds)
}

#[derive(Parser)]
#[command(
    name = "hacky-recorder",
    version,
    about = "Record several audio endpoints at once"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

// Record carries far more options than the other subcommands, so the variants differ a lot
// in size. Boxing it is the usual fix, but clap's Subcommand derive needs the struct
// inline, and this enum is constructed exactly once at startup.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Command {
    /// List the audio endpoints available on this machine.
    Devices,
    /// Record until you press Enter.
    Record(RecordArgs),
    /// Rebuild WAV files from a session that crashed, using its .session.json manifest.
    Recover(RecoverArgs),
    /// Transcribe WAV files that already exist, one track per file.
    Transcribe(TranscribeArgs),
    /// Score WAV files for laughter, one track per file, and print what was heard.
    Tone(ToneArgs),
}

#[derive(Args)]
struct ToneArgs {
    /// One WAV file per track. Each is read at its own sample rate.
    #[arg(required = true)]
    files: Vec<PathBuf>,

    /// Track names, in the same order as the files. Defaults to each file's name.
    #[arg(long, value_delimiter = ',')]
    names: Vec<String>,

    /// Directory holding model.int8.onnx and class_labels_indices.csv.
    #[arg(
        long,
        default_value = "models/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"
    )]
    model: PathBuf,

    /// Score at or above which a window counts as laughing.
    #[arg(long, default_value_t = hacky_core::tone::DEFAULT_THRESHOLD)]
    threshold: f32,

    /// Print merged episodes rather than every window's score.
    #[arg(long)]
    episodes: bool,
}

#[derive(Args)]
struct TranscribeArgs {
    /// One WAV file per track. Each is decoded independently, so audio that overlaps in
    /// time stays separate as long as it landed on different tracks.
    #[arg(required = true)]
    files: Vec<PathBuf>,

    /// Track names, in the same order as the files. Defaults to each file's name.
    #[arg(long, value_delimiter = ',')]
    names: Vec<String>,

    /// Where to write the transcript, without an extension. Defaults to the first file.
    #[arg(long)]
    out: Option<PathBuf>,

    #[arg(long, default_value = "models/ggml-large-v3.bin")]
    model: PathBuf,

    #[arg(long, default_value = "en")]
    language: String,

    /// Tracks to decode at once. Each needs its own decode state on the GPU. Defaults
    /// to two, which is where the gain is on a GPU; one is the same as the old sequential pass.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..))]
    parallel: Option<u8>,

    #[arg(
        long,
        value_delimiter = ',',
        default_value = "markdown",
        value_parser = TRANSCRIPT_FORMATS
    )]
    formats: Vec<String>,
}

#[derive(Args)]
struct RecoverArgs {
    /// Path to the session manifest left behind by the interrupted run.
    manifest: PathBuf,
}

#[derive(Args)]
struct RecordArgs {
    /// Name for the microphone track. Becomes the file name and the track label.
    #[arg(long, default_value = "Track 1")]
    mic_name: String,

    /// Name for the loopback track, meaning whatever is rendering to the output endpoint.
    #[arg(long, default_value = "Track 2")]
    loopback_name: String,

    /// Microphone to record. Partial, case-insensitive. Defaults to the system default.
    #[arg(long)]
    mic_device: Option<String>,

    /// Playback endpoint to capture. Partial, case-insensitive. Defaults to the system
    /// default. Wear headphones so this endpoint's output does not bleed into the
    /// microphone track.
    #[arg(long)]
    loopback_device: Option<String>,

    /// Directory to write recordings into.
    #[arg(long, default_value = "recordings")]
    out: PathBuf,

    /// File name prefix.
    #[arg(long, default_value = "session")]
    prefix: String,

    /// Record only the microphone.
    #[arg(long, conflicts_with = "loopback_only")]
    mic_only: bool,

    /// Record only the playback endpoint.
    #[arg(long, conflicts_with = "mic_only")]
    loopback_only: bool,

    /// Keep the intermediate raw stream files instead of removing them after conversion.
    #[arg(long)]
    keep_raw: bool,

    /// Stop automatically after this many seconds instead of waiting for Enter.
    /// Useful for scripted checks.
    #[arg(long, value_parser = recording_seconds)]
    duration: Option<f64>,

    /// Transcribe as you record, printing provisional lines prefixed by track name.
    /// This is a preview; --transcribe produces the transcript worth keeping.
    #[arg(long)]
    live: bool,

    /// Transcribe each complete track after recording stops. More accurate than --live,
    /// because Whisper conditions on the text it has already produced.
    #[arg(long)]
    transcribe: bool,

    /// Model for the live pass. Small and fast beats large and accurate here.
    #[arg(long, default_value = "models/ggml-base.en.bin")]
    live_model: PathBuf,

    /// Model for the batch pass.
    #[arg(long, default_value = "models/ggml-large-v3.bin")]
    model: PathBuf,

    /// Language hint. "auto" detects instead, at some cost to short windows.
    #[arg(long, default_value = "en")]
    language: String,

    /// Tracks the batch pass decodes at once. See `transcribe --help`.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..))]
    parallel: Option<u8>,

    /// Transcript formats to write: markdown, srt, json.
    ///
    /// Checked by clap rather than by the writer loop, which only reached an unknown name
    /// after the batch pass had already spent minutes on inference and written some of
    /// the other formats.
    #[arg(
        long,
        value_delimiter = ',',
        default_value = "markdown",
        value_parser = TRANSCRIPT_FORMATS
    )]
    formats: Vec<String>,
}

fn main() -> Result<()> {
    // Held for the life of the process so buffered log lines are not lost on exit.
    let _log_guard = hacky_core::logging::init(Path::new(hacky_core::logging::DEFAULT_LOG_DIR))
        .context("failed to start logging")?;

    match Cli::parse().command {
        Command::Devices => devices(),
        Command::Record(args) => record(args),
        Command::Recover(args) => recover(args),
        Command::Transcribe(args) => transcribe(args),
        Command::Tone(args) => tone::run(tone::Request {
            files: args.files,
            names: args.names,
            model_dir: args.model,
            threshold: args.threshold,
            episodes: args.episodes,
        }),
    }
}

/// Transcribe existing WAV files, one track per file.
fn transcribe(args: TranscribeArgs) -> Result<()> {
    use hacky_core::{TARGET_SAMPLE_RATE, resample, writer};

    let stem = args
        .out
        .clone()
        .unwrap_or_else(|| args.files[0].with_extension(""));

    let mut tracks = Vec::with_capacity(args.files.len());
    for (index, file) in args.files.iter().enumerate() {
        let name = args.names.get(index).cloned().unwrap_or_else(|| {
            file.file_stem()
                .map(|stem| stem.to_string_lossy().to_string())
                .unwrap_or_else(|| format!("Track {}", index + 1))
        });

        let (samples, rate) = writer::read_wav_mono(file)
            .with_context(|| format!("failed to read {}", file.display()))?;
        let samples = resample::resample_mono(&samples, rate, TARGET_SAMPLE_RATE)
            .with_context(|| format!("failed to resample {}", file.display()))?;

        tracks.push(transcription::FileTrack { name, samples });
    }

    let models = Models {
        batch: args.model,
        language: (args.language != "auto").then_some(args.language),
        parallel_tracks: args.parallel.map(usize::from),
        ..Models::default()
    };

    println!("Transcribing {} track(s)...", tracks.len());
    let written = transcription::transcribe_files(tracks, &models, &stem, &args.formats)?;

    println!();
    for path in written {
        println!("transcript: {}", path.display());
    }
    Ok(())
}

/// Rebuild WAV files from a session that crashed before it could finish.
fn recover(args: RecoverArgs) -> Result<()> {
    let produced = hacky_core::stream::recover(&args.manifest)
        .with_context(|| format!("failed to recover {}", args.manifest.display()))?;

    if produced.is_empty() {
        println!("Nothing to recover; no raw track files remain beside that manifest.");
        return Ok(());
    }
    for path in produced {
        println!("recovered {}", path.display());
    }
    Ok(())
}

#[cfg(windows)]
fn devices() -> Result<()> {
    use hacky_core::devices::{Endpoint, list};

    for (label, endpoint) in [("Inputs", Endpoint::Input), ("Outputs", Endpoint::Output)] {
        println!("{label}:");
        for device in list(endpoint).context("failed to enumerate endpoints")? {
            let marker = if device.is_default { " (default)" } else { "" };
            println!("  {}{}", device.name, marker);
        }
        println!();
    }
    Ok(())
}

#[cfg(windows)]
fn record(args: RecordArgs) -> Result<()> {
    use hacky_core::capture::CaptureConfig;
    use hacky_core::devices::Endpoint;
    use hacky_core::session::{Session, SessionConfig};

    let mut tracks = Vec::new();
    if !args.loopback_only {
        tracks.push(CaptureConfig {
            name: args.mic_name,
            endpoint: Endpoint::Input,
            device_name: args.mic_device,
            // Filled in by the session, which owns the naming scheme.
            raw_path: PathBuf::new(),
            live: args.live,
        });
    }
    if !args.mic_only {
        tracks.push(CaptureConfig {
            name: args.loopback_name,
            endpoint: Endpoint::Output,
            device_name: args.loopback_device,
            raw_path: PathBuf::new(),
            live: args.live,
        });
    }

    let session = Session::start(SessionConfig {
        tracks,
        output_dir: args.out,
        prefix: args.prefix,
        live_transcription: args.live,
    })
    .context("failed to start recording")?;

    let models = Models {
        live: args.live_model,
        batch: args.model,
        language: (args.language != "auto").then_some(args.language),
        parallel_tracks: args.parallel.map(usize::from),
    };

    // Started before the wait so the preview is running for the whole recording. A
    // failure here stops the session rather than recording silently without the preview
    // the user asked for.
    let live_pass = if args.live {
        let log_path = session
            .output_dir()
            .join(format!("{}.live.md", session.stem()));
        let pass = transcription::LivePass::start(
            session.live_sources().to_vec(),
            &models,
            log_path,
            session.stem(),
        )?;
        println!("Live transcript: {}", pass.log_path().display());
        Some(pass)
    } else {
        None
    };

    match args.duration {
        Some(seconds) => {
            println!("Recording for {seconds:.0}s.");
            let _ = std::io::stdout().flush();
            std::thread::sleep(std::time::Duration::from_secs_f64(seconds));
        }
        None => {
            println!("Recording. Press Enter to stop.");
            let _ = std::io::stdout().flush();
            let mut buffer = [0u8; 1];
            let _ = std::io::stdin().read(&mut buffer);
        }
    }

    let summary = session
        .stop(args.keep_raw)
        .context("failed to finish recording")?;

    // Stopped after the session so the tail of each track still reaches the preview.
    if let Some(pass) = live_pass {
        pass.finish();
    }

    println!();
    for track in &summary.tracks {
        println!(
            "{:<12} {:>7.1}s  {}",
            track.name,
            track.duration_secs,
            track.wav_path.display()
        );
        println!(
            "             endpoint: {}  |  silence filled: {} frames, overlap trimmed: {} frames, discontinuities: {}",
            track.device_name,
            track.stats.silence_inserted_frames,
            track.stats.overlap_dropped_frames,
            track.stats.discontinuities
        );
    }

    if args.transcribe {
        let written = transcription::batch_pass(&summary, &models, &args.formats)?;
        println!();
        for path in written {
            println!("transcript: {}", path.display());
        }
    }

    Ok(())
}

#[cfg(not(windows))]
fn devices() -> Result<()> {
    anyhow::bail!("audio capture is only implemented for Windows (WASAPI)")
}

#[cfg(not(windows))]
fn record(_args: RecordArgs) -> Result<()> {
    anyhow::bail!("audio capture is only implemented for Windows (WASAPI)")
}
