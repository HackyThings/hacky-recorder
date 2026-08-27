//! One capture thread per track.
//!
//! Both kinds of track run identical code. The only difference is which endpoint gets
//! opened: a capture endpoint, or a render endpoint opened in the capture direction.
//! WASAPI turns the second case into loopback automatically when a render endpoint is
//! initialized in the capture direction, which is why there is no separate loopback path
//! here.
//!
//! **Polling, not events.** An event-driven loopback stream stops signalling while the
//! endpoint is idle, which is exactly when nothing is rendering to it. Rather than keeping a
//! dummy render stream alive purely to keep the clock ticking, the loop polls, asks the
//! endpoint whether a packet is waiting, and sleeps when one is not. Silence then simply
//! produces no packets, and [`crate::timeline`] reconstructs it from the timestamps of
//! whatever arrives next. That keeps the two cases identical and removes a whole class of
//! "why did the recording go quiet" bug.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use wasapi::{Direction, SampleType, StreamMode, WaveFormat};
use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};

use crate::devices::{self, Endpoint};
use crate::error::{Error, Result};
use crate::live::{self, LiveSource};
use crate::monitor::{self, WaveformReader};
use crate::resample::downmix_to_mono_into;
use crate::stream::RawTrackWriter;
use crate::timeline::{Packet, SampleSink, TeeSink, Timeline, TimelineStats};

/// Ticks per second in the units WASAPI reports buffer timestamps in.
const TICKS_PER_SECOND: i128 = 10_000_000;

/// How many device periods of headroom to request. Enough that a scheduling hiccup does
/// not drop audio, small enough that stopping is responsive.
const BUFFER_PERIODS: i64 = 8;

/// Upper bound on how long the loop sleeps when no packet is waiting.
const MAX_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// What to record, and what to call it.
#[derive(Debug, Clone)]
pub struct CaptureConfig {
    /// Track name. Becomes the file name and the track label in the transcript.
    pub name: String,
    pub endpoint: Endpoint,
    /// Partial, case-insensitive endpoint name. `None` uses the system default.
    pub device_name: Option<String>,
    /// Where this track streams to while it records. Written continuously, so a crash
    /// costs seconds rather than the whole session.
    pub raw_path: PathBuf,
    /// Also feed this track to a live transcription tap.
    pub live: bool,
}

/// What a track reports about itself once its stream is open.
#[derive(Clone)]
pub struct TrackReady {
    pub waveform: WaveformReader,
    /// The endpoint's native rate, which is only knowable after opening it.
    pub sample_rate: u32,
    /// Friendly name of the endpoint that was actually opened.
    pub device_name: String,
    /// Present when this track was configured for live transcription.
    pub live: Option<LiveSource>,
}

/// A finished track. The audio itself is on disk, not in this struct.
#[derive(Debug)]
pub struct CapturedTrack {
    pub name: String,
    pub raw_path: PathBuf,
    pub frames: u64,
    pub sample_rate: u32,
    pub device_name: String,
    pub stats: TimelineStats,
}

/// A running capture thread.
pub struct CaptureHandle {
    stop: Arc<AtomicBool>,
    /// `None` once the thread has been collected. Only [`CaptureHandle::join`] takes it.
    join: Option<JoinHandle<Result<CapturedTrack>>>,
}

impl CaptureHandle {
    /// Ask the thread to stop, without waiting for it.
    ///
    /// Separate from [`CaptureHandle::join`] so a session can signal every track at once
    /// and only then start collecting them. Collecting a track is slow, and a track that
    /// has not been signalled yet is still recording.
    pub fn signal_stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Wait for the thread to exit and collect the track. Signals first, so this is
    /// correct whether or not [`CaptureHandle::signal_stop`] was already called.
    pub fn join(&mut self) -> Result<CapturedTrack> {
        self.signal_stop();
        match self.join.take() {
            Some(handle) => match handle.join() {
                Ok(result) => result,
                Err(_) => Err(Error::Capture("capture thread panicked".into())),
            },
            None => Err(Error::Capture(
                "capture thread has already been collected".into(),
            )),
        }
    }

    /// Signal the thread to stop and collect the track.
    pub fn finish(mut self) -> Result<CapturedTrack> {
        self.join()
    }
}

impl Drop for CaptureHandle {
    fn drop(&mut self) {
        // Without this, a handle dropped on any error path — a failed live pass, an
        // early return out of a stop loop — detaches a live WASAPI thread. The stop flag
        // is the loop's only exit, so that thread would keep writing to disk for the
        // life of the process, and every subsequent recording would stack another one.
        //
        // Signal but do not join: dropping must not block, and the thread flushes and
        // closes its own file on the way out.
        self.signal_stop();
    }
}

/// The system-wide performance counter, in the same 100 ns units WASAPI stamps buffers
/// with, so session timing and packet timing are directly comparable.
pub fn now_100ns() -> i64 {
    let mut frequency = 0i64;
    let mut counter = 0i64;
    unsafe {
        if QueryPerformanceFrequency(&mut frequency).is_err() || frequency == 0 {
            return 0;
        }
        if QueryPerformanceCounter(&mut counter).is_err() {
            return 0;
        }
    }
    ((counter as i128 * TICKS_PER_SECOND) / frequency as i128) as i64
}

/// Start capturing. Returns once the stream is confirmed open, so a bad device name
/// fails immediately rather than producing an empty file half an hour later.
///
/// The returned [`WaveformReader`] carries live level data for this track while it
/// records, and can be polled from any thread.
///
/// `paused` is shared by every track of a session: while it is set, the thread keeps
/// polling the endpoint but writes silence in place of what it reads, so the recording
/// stays continuous and every track pauses on the same instant.
pub fn spawn(
    config: CaptureConfig,
    origin_100ns: i64,
    paused: Arc<AtomicBool>,
) -> Result<(CaptureHandle, TrackReady)> {
    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = Arc::clone(&stop);
    let (ready_tx, ready_rx) = mpsc::channel::<std::result::Result<TrackReady, String>>();
    let name = config.name.clone();

    let join = thread::Builder::new()
        .name(format!("capture-{name}"))
        .spawn(move || run(config, origin_100ns, thread_stop, paused, ready_tx))?;

    match ready_rx.recv() {
        Ok(Ok(ready)) => Ok((
            CaptureHandle {
                stop,
                join: Some(join),
            },
            ready,
        )),
        Ok(Err(message)) => {
            let _ = join.join();
            Err(Error::Capture(format!("track {name}: {message}")))
        }
        Err(_) => Err(Error::Capture(format!(
            "track {name}: thread died during startup"
        ))),
    }
}

/// Everything that has to succeed before a track can be considered started.
struct Stream {
    client: wasapi::AudioClient,
    capture: wasapi::AudioCaptureClient,
    device_name: String,
    sample_rate: u32,
    channels: usize,
    block_align: usize,
    buffer_frames: u32,
    poll_interval: Duration,
}

fn open_stream(config: &CaptureConfig) -> Result<Stream> {
    // COM is per-thread, and this is a fresh capture thread.
    devices::ensure_com_initialized()?;

    let device = devices::open(config.endpoint, config.device_name.as_deref())?;
    let device_name = device
        .get_friendlyname()
        .unwrap_or_else(|_| "unknown".into());
    let mut client = device
        .get_iaudioclient()
        .map_err(|e| Error::Device(e.to_string()))?;

    // Follow the endpoint's own mix format for rate and channel count, but ask for 32-bit
    // float samples with automatic conversion so the loop never has to decode integer
    // formats of varying width.
    let mix = client
        .get_mixformat()
        .map_err(|e| Error::Device(e.to_string()))?;
    let sample_rate = mix.get_samplespersec();
    let channels = mix.get_nchannels() as usize;
    if channels == 0 {
        return Err(Error::UnsupportedFormat(
            "endpoint reports zero channels".into(),
        ));
    }
    let format = WaveFormat::new(
        32,
        32,
        &SampleType::Float,
        sample_rate as usize,
        channels,
        None,
    );

    let (default_period, _min_period) = client
        .get_device_period()
        .map_err(|e| Error::Device(e.to_string()))?;
    let mode = StreamMode::PollingShared {
        autoconvert: true,
        buffer_duration_hns: default_period * BUFFER_PERIODS,
    };

    // Direction::Capture against a render endpoint is what makes this loopback. Against a
    // capture endpoint it is an ordinary recording. Same call either way.
    client
        .initialize_client(&format, &Direction::Capture, &mode)
        .map_err(|e| Error::Capture(e.to_string()))?;

    let capture = client
        .get_audiocaptureclient()
        .map_err(|e| Error::Capture(e.to_string()))?;
    let buffer_frames = client
        .get_buffer_size()
        .map_err(|e| Error::Capture(e.to_string()))?;
    let block_align = format.get_blockalign() as usize;

    // Wake up around twice per device period so packets are collected promptly without
    // spinning.
    let period_micros = (default_period / 10).max(1_000) as u64;
    let poll_interval = Duration::from_micros(period_micros / 2).min(MAX_POLL_INTERVAL);

    client
        .start_stream()
        .map_err(|e| Error::Capture(e.to_string()))?;

    Ok(Stream {
        client,
        capture,
        device_name,
        sample_rate,
        channels,
        block_align,
        buffer_frames,
        poll_interval,
    })
}

fn run(
    config: CaptureConfig,
    origin_100ns: i64,
    stop: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    ready: mpsc::Sender<std::result::Result<TrackReady, String>>,
) -> Result<CapturedTrack> {
    // The raw writer and the waveform monitor both need the endpoint's rate, so neither
    // can exist until the stream is open. Any failure up to this point is reported back
    // to the caller instead of leaving it waiting.
    let opened = open_stream(&config).and_then(|stream| {
        let raw = RawTrackWriter::create(config.raw_path.clone(), stream.sample_rate)?;

        // With live transcription on, the track goes to disk and to the tap at the same
        // time. Disk is the primary sink, so a failing preview cannot cost the recording.
        let (sink, live): (Box<dyn SampleSink>, Option<LiveSource>) = if config.live {
            let (tap, source) = live::tap(&config.name, stream.sample_rate)?;
            (
                Box::new(TeeSink::new(Box::new(raw), Box::new(tap))),
                Some(source),
            )
        } else {
            (Box::new(raw), None)
        };

        Ok((stream, sink, live))
    });

    let (stream, waveform, sink) = match opened {
        Ok((stream, sink, live)) => {
            let (monitor, reader) = monitor::channel(stream.sample_rate);
            let _ = ready.send(Ok(TrackReady {
                waveform: reader,
                sample_rate: stream.sample_rate,
                device_name: stream.device_name.clone(),
                live,
            }));
            (stream, monitor, sink)
        }
        Err(error) => {
            let _ = ready.send(Err(error.to_string()));
            return Err(error);
        }
    };

    tracing::info!(
        track = %config.name,
        device = %stream.device_name,
        sample_rate = stream.sample_rate,
        channels = stream.channels,
        raw = %config.raw_path.display(),
        "track started"
    );

    let mut timeline = Timeline::new(stream.sample_rate, origin_100ns, sink);
    let mut raw = vec![0u8; stream.buffer_frames as usize * stream.block_align];
    let mut interleaved: Vec<f32> =
        Vec::with_capacity(stream.buffer_frames as usize * stream.channels);
    let mut mono: Vec<f32> = Vec::with_capacity(stream.buffer_frames as usize);

    while !stop.load(Ordering::Relaxed) {
        let mut drained_a_packet = false;

        // Drain everything queued before sleeping, so a scheduling delay does not
        // compound into an overflow.
        loop {
            let waiting = stream
                .capture
                .get_next_packet_size()
                .map_err(|e| Error::Capture(e.to_string()))?
                .unwrap_or(0);
            if waiting == 0 {
                break;
            }

            let (frames, info) = stream
                .capture
                .read_from_device(&mut raw)
                .map_err(|e| Error::Capture(e.to_string()))?;
            if frames == 0 {
                break;
            }
            drained_a_packet = true;

            let bytes = frames as usize * stream.block_align;
            interleaved.clear();
            interleaved.extend(
                raw[..bytes]
                    .chunks_exact(4)
                    .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]])),
            );
            mono.clear();
            downmix_to_mono_into(&interleaved, stream.channels, &mut mono);

            // Feed the live display before the timeline takes ownership of the decision
            // about where these samples belong. A silent buffer is drawn as silence.
            //
            // Zeroed in place rather than into a fresh Vec: a loopback endpoint is silent
            // most of the time, so that allocated on most packets, on a thread that must
            // not be doing avoidable work. The timeline ignores the contents of a packet
            // marked silent and writes zeros itself, so this loses nothing.
            //
            // A paused session is recorded the same way: the endpoint keeps being read,
            // so nothing queues up or drifts, and what was read is replaced with silence
            // before anything downstream sees it. The timeline stays continuous, every
            // track pauses on the same instant, and the live tap skips the windows as
            // quiet. The packet keeps the driver's own `silent` flag, so the timeline's
            // count of silent frames stays what the driver reported.
            if info.flags.silent || paused.load(Ordering::Relaxed) {
                mono.fill(0.0);
            }
            waveform.push(&mono);

            timeline.push(Packet {
                // A driver that admits its timestamp is wrong is more useful than one
                // that does not; the timeline falls back to appending in that case.
                qpc_100ns: (!info.flags.timestamp_error).then_some(info.timestamp as i64),
                samples: &mono,
                silent: info.flags.silent,
                discontinuity: info.flags.data_discontinuity,
            })?;
        }

        if !drained_a_packet {
            thread::sleep(stream.poll_interval);
        }
    }

    let _ = stream.client.stop_stream();

    // A track that was silent when the user hit stop would otherwise end early. Pad it so
    // every track in the session covers the same span of wall-clock time.
    timeline.pad_to(now_100ns())?;
    timeline.finish()?;

    let stats = timeline.stats().clone();
    tracing::info!(
        track = %config.name,
        frames = timeline.len_frames(),
        duration_secs = timeline.duration_secs(),
        silence_filled = stats.silence_inserted_frames,
        overlap_trimmed = stats.overlap_dropped_frames,
        overlap_dropped_packets = stats.overlap_dropped_packets,
        implausible_gaps = stats.implausible_gaps,
        discontinuities = stats.discontinuities,
        timestamp_errors = stats.timestamp_errors,
        "track finished"
    );

    Ok(CapturedTrack {
        name: config.name,
        raw_path: config.raw_path,
        frames: timeline.len_frames() as u64,
        sample_rate: timeline.sample_rate(),
        device_name: stream.device_name,
        stats,
    })
}
