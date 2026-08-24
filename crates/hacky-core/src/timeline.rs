//! Turning a stream of capture packets into a continuous, wall-clock-aligned track.
//!
//! This module exists because two things go wrong when you naively append capture
//! buffers to a buffer and call it a recording.
//!
//! **Silence.** A WASAPI loopback stream stops handing you packets while nothing is
//! rendering to the endpoint. Append-only reconstruction therefore deletes every pause
//! on the output endpoint, and the track slides earlier and earlier relative to an input
//! track that kept running the whole time.
//!
//! **Drift.** A microphone and a playback endpoint are driven by separate hardware
//! clocks. Neither is exactly the rate it claims. Append-only reconstruction accumulates
//! that error for the length of the recording, so two tracks that lined up at the start
//! do not line up at the end.
//!
//! Both are solved the same way: never append blindly. Every packet carries a QPC
//! timestamp on the system-wide clock, so each packet is *placed* at the position that
//! timestamp implies, relative to a shared session origin. Gaps become silence and
//! overlaps get trimmed. The result is a track whose length is governed by elapsed
//! wall-clock time rather than by how many frames a particular device decided to emit.
//!
//! Note on drift magnitude: how large the error gets in practice is not something this
//! project has measured, and the anecdotal reports of it are not solid. The design
//! treats drift as a risk to eliminate structurally rather than a quantity to correct by
//! a known constant.
//!
//! ## Why this is append-only, and why that matters
//!
//! Placement only ever extends the track or trims the *incoming* packet. Nothing already
//! emitted is ever revised. That property is what allows a [`SampleSink`] to be a file on
//! disk rather than a buffer in memory, which is what keeps a crash forty minutes into a
//! recording from costing forty minutes of audio.

use std::sync::{Arc, Mutex};

use serde::Serialize;

use crate::error::Result;

/// 100-nanosecond ticks per second, the unit WASAPI reports QPC positions in.
const TICKS_PER_SECOND: i64 = 10_000_000;

/// Somewhere for a timeline to put finished samples.
///
/// Implementations only ever see forward progress, so a sink may stream to disk without
/// ever seeking backwards.
pub trait SampleSink: Send {
    /// Emit `frames` samples of silence.
    fn write_silence(&mut self, frames: usize) -> Result<()>;
    /// Emit real samples.
    fn write(&mut self, samples: &[f32]) -> Result<()>;
    /// Called once when the track ends, so a buffered sink can flush.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A sink that keeps everything in memory. Used by tests and by callers who genuinely
/// want the samples in hand.
#[derive(Debug, Default, Clone)]
pub struct MemorySink {
    samples: Arc<Mutex<Vec<f32>>>,
}

impl MemorySink {
    pub fn samples(&self) -> Vec<f32> {
        self.samples.lock().map(|s| s.clone()).unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.samples.lock().map(|s| s.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl SampleSink for MemorySink {
    fn write_silence(&mut self, frames: usize) -> Result<()> {
        if let Ok(mut samples) = self.samples.lock() {
            let target = samples.len() + frames;
            samples.resize(target, 0.0);
        }
        Ok(())
    }

    fn write(&mut self, samples: &[f32]) -> Result<()> {
        if let Ok(mut buffer) = self.samples.lock() {
            buffer.extend_from_slice(samples);
        }
        Ok(())
    }
}

/// Forwards everything to two sinks.
///
/// Used to send a track to disk and to the live transcription tap at the same time. The
/// primary sink is the one that must not fail: if the secondary errors, it is logged and
/// dropped rather than taking the recording down with it, because a preview feature has
/// no business ending a session.
pub struct TeeSink {
    primary: Box<dyn SampleSink>,
    secondary: Option<Box<dyn SampleSink>>,
}

impl TeeSink {
    pub fn new(primary: Box<dyn SampleSink>, secondary: Box<dyn SampleSink>) -> Self {
        Self {
            primary,
            secondary: Some(secondary),
        }
    }

    fn secondary<F>(&mut self, action: F)
    where
        F: FnOnce(&mut Box<dyn SampleSink>) -> Result<()>,
    {
        let Some(sink) = self.secondary.as_mut() else {
            return;
        };
        if let Err(error) = action(sink) {
            tracing::warn!(%error, "secondary sink failed and was detached");
            self.secondary = None;
        }
    }
}

impl SampleSink for TeeSink {
    fn write_silence(&mut self, frames: usize) -> Result<()> {
        self.primary.write_silence(frames)?;
        self.secondary(|sink| sink.write_silence(frames));
        Ok(())
    }

    fn write(&mut self, samples: &[f32]) -> Result<()> {
        self.primary.write(samples)?;
        self.secondary(|sink| sink.write(samples));
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.secondary(|sink| sink.finish());
        self.primary.finish()
    }
}

/// One packet of audio, already downmixed to mono at the endpoint's own sample rate.
#[derive(Debug, Clone, Copy)]
pub struct Packet<'a> {
    /// Position of the packet's first frame on the system-wide performance counter, in
    /// 100 ns units. `None` when the driver flagged the timestamp as unreliable, in
    /// which case the packet is appended contiguously instead of placed.
    pub qpc_100ns: Option<i64>,
    pub samples: &'a [f32],
    /// The driver marked this buffer silent. Its contents are then undefined and must be
    /// treated as zeros rather than written through.
    pub silent: bool,
    /// The driver signalled a break in the stream before this packet.
    pub discontinuity: bool,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq, Eq)]
pub struct TimelineStats {
    pub packets: u64,
    /// Frames of silence synthesized to cover gaps between packets.
    pub silence_inserted_frames: u64,
    /// Frames trimmed from packets that overlapped audio already written.
    pub overlap_dropped_frames: u64,
    /// Packets the overlap trim consumed entirely. Distinct from the frame count because
    /// trimming jitter off the head of a packet and discarding a whole packet are very
    /// different events, and only the second one loses audio outright.
    pub overlap_dropped_packets: u64,
    /// Frames written as zeros because the driver flagged the buffer silent.
    pub silent_frames: u64,
    pub discontinuities: u64,
    pub timestamp_errors: u64,
    /// Packets whose timestamp implied a gap too large to be a real endpoint stall.
    pub implausible_gaps: u64,
}

/// Places packets onto a single shared clock and forwards them to a sink.
pub struct Timeline {
    sample_rate: u32,
    origin_100ns: i64,
    jitter_tolerance_frames: usize,
    max_gap_frames: usize,
    written_frames: usize,
    sink: Box<dyn SampleSink>,
    stats: TimelineStats,
}

impl Timeline {
    /// Default slack before a placement correction is applied, in milliseconds.
    ///
    /// Packet arrival jitters by a fraction of a buffer period even on a healthy stream.
    /// Correcting for that noise would chop audio constantly, so corrections only apply
    /// once the discrepancy exceeds ordinary jitter.
    pub const DEFAULT_JITTER_TOLERANCE_MS: u32 = 2;

    /// Largest gap a timestamp may imply before it is treated as wrong rather than as a
    /// real stall. Endpoints do go quiet for minutes at a time, so this is generous; it
    /// exists to catch a garbage timestamp, not to second-guess a long silence.
    pub const MAX_GAP_SECS: u32 = 600;

    pub fn new(sample_rate: u32, origin_100ns: i64, sink: Box<dyn SampleSink>) -> Self {
        Self::with_tolerance(
            sample_rate,
            origin_100ns,
            sink,
            Self::DEFAULT_JITTER_TOLERANCE_MS,
        )
    }

    pub fn with_tolerance(
        sample_rate: u32,
        origin_100ns: i64,
        sink: Box<dyn SampleSink>,
        tolerance_ms: u32,
    ) -> Self {
        Self {
            sample_rate,
            origin_100ns,
            jitter_tolerance_frames: (sample_rate as u64 * tolerance_ms as u64 / 1000) as usize,
            max_gap_frames: sample_rate as usize * Self::MAX_GAP_SECS as usize,
            written_frames: 0,
            sink,
            stats: TimelineStats::default(),
        }
    }

    pub fn push(&mut self, packet: Packet<'_>) -> Result<()> {
        self.stats.packets += 1;
        if packet.discontinuity {
            self.stats.discontinuities += 1;
        }

        let Some(qpc) = packet.qpc_100ns else {
            // No trustworthy timestamp, so there is nothing better to do than continue
            // from wherever the previous packet ended.
            self.stats.timestamp_errors += 1;
            return self.emit(packet.samples, packet.silent);
        };

        let target = self.frames_since_origin(qpc);
        let current = self.written_frames;

        if target > current.saturating_add(self.jitter_tolerance_frames) {
            let gap = target - current;

            // A driver reporting a wild timestamp would otherwise have the track fill the
            // disk with silence to reach it. Past a threshold no real endpoint stall can
            // explain, the timestamp is treated as the fault rather than the audio.
            if gap > self.max_gap_frames {
                self.note_implausible(gap, "ahead of");
                return self.emit(packet.samples, packet.silent);
            }

            // The endpoint went quiet, or we were starved. Fill the hole so the track
            // stays aligned with wall-clock time.
            self.sink.write_silence(gap)?;
            self.written_frames += gap;
            self.stats.silence_inserted_frames += gap as u64;
        } else if target.saturating_add(self.jitter_tolerance_frames) < current {
            // This packet overlaps audio already written, which is what a device clock
            // running fast looks like. Drop the overlapping head rather than letting the
            // track run ahead of the wall clock.
            let overlap = current - target;

            // The mirror of the guard above, and it matters more than that one. A
            // timestamp stuck implausibly far behind the write cursor — a stream-relative
            // position, or a clock that stopped advancing — makes `drop` saturate at the
            // whole packet, and that sustains itself: discarding the packet leaves the
            // cursor exactly where it was, so the next one is discarded too. The track
            // then fills with nothing but the padding at the end, and the session comes
            // back as a full-length WAV of silence. Appending is always the safer answer
            // than silently throwing the audio away.
            if overlap > self.max_gap_frames {
                self.note_implausible(overlap, "behind");
                return self.emit(packet.samples, packet.silent);
            }

            let drop = overlap.min(packet.samples.len());
            self.stats.overlap_dropped_frames += drop as u64;
            if drop == packet.samples.len() {
                self.stats.overlap_dropped_packets += 1;
            }
            return self.emit(&packet.samples[drop..], packet.silent);
        }

        self.emit(packet.samples, packet.silent)
    }

    /// Count an implausible timestamp, and log it on a widening ladder.
    ///
    /// A driver on the wrong epoch produces one of these for every packet, roughly a
    /// hundred a second per track, and the condition is self-sustaining. Logging each one
    /// would put millions of lines into `logs/` and a synchronous stderr write on the
    /// capture thread, so only the 1st, 2nd, 4th, 8th … are written out. The running
    /// total is in [`TimelineStats::implausible_gaps`] either way.
    fn note_implausible(&mut self, frames: usize, direction: &str) {
        self.stats.implausible_gaps += 1;
        let count = self.stats.implausible_gaps;
        if count.is_power_of_two() {
            tracing::warn!(
                offset_secs = frames as f64 / self.sample_rate as f64,
                direction,
                count,
                "ignoring an implausible packet timestamp; appending instead"
            );
        }
    }

    /// Frames between the session origin and `qpc`, clamped at zero for packets that
    /// claim to predate the origin.
    fn frames_since_origin(&self, qpc: i64) -> usize {
        let delta = qpc.saturating_sub(self.origin_100ns).max(0) as i128;
        (delta * self.sample_rate as i128 / TICKS_PER_SECOND as i128) as usize
    }

    fn emit(&mut self, samples: &[f32], silent: bool) -> Result<()> {
        if silent {
            self.stats.silent_frames += samples.len() as u64;
            self.sink.write_silence(samples.len())?;
        } else {
            self.sink.write(samples)?;
        }
        self.written_frames += samples.len();
        Ok(())
    }

    /// Pad the track out to a known end time so every track in a session ends together.
    pub fn pad_to(&mut self, end_100ns: i64) -> Result<()> {
        let target = self.frames_since_origin(end_100ns);
        if target > self.written_frames {
            let gap = target - self.written_frames;
            self.sink.write_silence(gap)?;
            self.written_frames += gap;
            self.stats.silence_inserted_frames += gap as u64;
        }
        Ok(())
    }

    /// Flush the sink. Call once, after the last packet.
    pub fn finish(&mut self) -> Result<()> {
        self.sink.finish()
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn len_frames(&self) -> usize {
        self.written_frames
    }

    pub fn duration_secs(&self) -> f64 {
        self.written_frames as f64 / self.sample_rate as f64
    }

    pub fn stats(&self) -> &TimelineStats {
        &self.stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 16_000;

    /// QPC value for a given number of frames after the origin.
    fn at_frame(frames: usize) -> Option<i64> {
        Some(frames as i64 * TICKS_PER_SECOND / RATE as i64)
    }

    fn tone(len: usize) -> Vec<f32> {
        (0..len).map(|i| (i % 7) as f32 * 0.1).collect()
    }

    fn packet(qpc: Option<i64>, samples: &[f32]) -> Packet<'_> {
        Packet {
            qpc_100ns: qpc,
            samples,
            silent: false,
            discontinuity: false,
        }
    }

    /// A timeline plus a handle on what it wrote.
    fn harness() -> (Timeline, MemorySink) {
        let sink = MemorySink::default();
        (Timeline::new(RATE, 0, Box::new(sink.clone())), sink)
    }

    #[test]
    fn contiguous_packets_concatenate() {
        let (mut tl, sink) = harness();
        let a = tone(160);
        let b = tone(160);
        tl.push(packet(at_frame(0), &a)).unwrap();
        tl.push(packet(at_frame(160), &b)).unwrap();

        assert_eq!(tl.len_frames(), 320);
        assert_eq!(tl.stats().silence_inserted_frames, 0);
        assert_eq!(tl.stats().overlap_dropped_frames, 0);
        let written = sink.samples();
        assert_eq!(&written[..160], &a[..]);
        assert_eq!(&written[160..], &b[..]);
    }

    #[test]
    fn gap_is_filled_with_silence() {
        let (mut tl, sink) = harness();
        let a = tone(160);
        let b = tone(160);
        tl.push(packet(at_frame(0), &a)).unwrap();
        // Endpoint went quiet for a full second before producing packets again.
        tl.push(packet(at_frame(160 + RATE as usize), &b)).unwrap();

        assert_eq!(tl.len_frames(), 160 + RATE as usize + 160);
        assert_eq!(tl.stats().silence_inserted_frames, RATE as u64);
        let written = sink.samples();
        assert!(written[200..1_000].iter().all(|s| *s == 0.0));
        assert_eq!(&written[160 + RATE as usize..], &b[..]);
    }

    #[test]
    fn overlapping_packet_has_its_head_trimmed() {
        let (mut tl, sink) = harness();
        let a = tone(1_000);
        let b = tone(1_000);
        tl.push(packet(at_frame(0), &a)).unwrap();
        // Claims to start 500 frames in, but 1000 frames are already written.
        tl.push(packet(at_frame(500), &b)).unwrap();

        assert_eq!(tl.len_frames(), 1_500);
        assert_eq!(tl.stats().overlap_dropped_frames, 500);
        assert_eq!(&sink.samples()[1_000..], &b[500..]);
    }

    #[test]
    fn jitter_inside_tolerance_is_not_corrected() {
        let (mut tl, _sink) = harness();
        let a = tone(160);
        let b = tone(160);
        tl.push(packet(at_frame(0), &a)).unwrap();
        // 16 frames early at 16 kHz is 1 ms, inside the 2 ms default tolerance.
        tl.push(packet(at_frame(144), &b)).unwrap();

        assert_eq!(tl.len_frames(), 320);
        assert_eq!(tl.stats().overlap_dropped_frames, 0);
        assert_eq!(tl.stats().silence_inserted_frames, 0);
    }

    #[test]
    fn silent_packets_are_written_as_zeros() {
        let (mut tl, sink) = harness();
        let garbage = vec![0.9_f32; 160];
        tl.push(Packet {
            qpc_100ns: at_frame(0),
            samples: &garbage,
            silent: true,
            discontinuity: false,
        })
        .unwrap();

        assert_eq!(tl.len_frames(), 160);
        assert!(sink.samples().iter().all(|s| *s == 0.0));
        assert_eq!(tl.stats().silent_frames, 160);
    }

    #[test]
    fn missing_timestamps_fall_back_to_appending() {
        let (mut tl, _sink) = harness();
        let a = tone(160);
        tl.push(packet(None, &a)).unwrap();
        tl.push(packet(None, &a)).unwrap();

        assert_eq!(tl.len_frames(), 320);
        assert_eq!(tl.stats().timestamp_errors, 2);
    }

    /// The point of the whole module: a device whose clock runs fast must not make the
    /// track run long. Wall clock wins.
    #[test]
    fn fast_device_clock_does_not_accumulate_drift() {
        let (mut tl, _sink) = harness();
        let chunk = tone(160); // 10 ms per packet
        let packets = 3_000; // 30 seconds of wall clock

        for i in 0..packets {
            // Device emits 10 ms of audio every 9.99 ms of real time, a 0.1% fast clock.
            // Append-only reconstruction would finish 30 ms long.
            let qpc = (i as f64 * 0.00999 * TICKS_PER_SECOND as f64) as i64;
            tl.push(packet(Some(qpc), &chunk)).unwrap();
        }

        let expected = (packets as f64 * 0.00999 * RATE as f64) as usize;
        let error_frames = tl.len_frames().abs_diff(expected);
        // Inside one packet plus the tolerance window, and crucially not growing with the
        // length of the recording.
        assert!(
            error_frames <= 160 + RATE as usize * 2 / 1000,
            "drifted by {error_frames} frames"
        );
        assert!(tl.stats().overlap_dropped_frames > 0);
    }

    /// A driver reporting a timestamp hours into the future must not make the track write
    /// silence until the disk fills.
    #[test]
    fn an_implausible_timestamp_is_ignored_rather_than_filled() {
        let (mut tl, sink) = harness();
        let a = tone(160);
        tl.push(packet(at_frame(0), &a)).unwrap();

        // Two hours ahead, which no endpoint stall explains.
        let absurd = 2 * 3_600 * TICKS_PER_SECOND;
        tl.push(packet(Some(absurd), &a)).unwrap();

        assert_eq!(
            tl.len_frames(),
            320,
            "the packet should simply follow the last one"
        );
        assert_eq!(sink.len(), 320);
        assert_eq!(tl.stats().implausible_gaps, 1);
        assert_eq!(tl.stats().silence_inserted_frames, 0);
    }

    #[test]
    fn a_long_but_believable_gap_is_still_filled() {
        let (mut tl, _sink) = harness();
        let a = tone(160);
        tl.push(packet(at_frame(0), &a)).unwrap();

        // Five minutes with no audio is entirely normal on a loopback track.
        let five_minutes = 300 * TICKS_PER_SECOND;
        tl.push(packet(Some(five_minutes), &a)).unwrap();

        assert_eq!(tl.stats().implausible_gaps, 0);
        assert!(tl.stats().silence_inserted_frames > 0);
    }

    #[test]
    fn pad_to_extends_the_tail() {
        let (mut tl, sink) = harness();
        let a = tone(160);
        tl.push(packet(at_frame(0), &a)).unwrap();
        tl.pad_to(at_frame(RATE as usize).unwrap()).unwrap();

        assert_eq!(tl.len_frames(), RATE as usize);
        assert_eq!(sink.len(), RATE as usize);
        assert_eq!(tl.stats().silence_inserted_frames, RATE as u64 - 160);
    }
}
