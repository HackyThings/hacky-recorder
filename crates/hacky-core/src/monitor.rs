//! Live waveform data for a track that is currently recording.
//!
//! A capture thread produces audio far faster than any UI wants to draw it, so samples
//! are reduced to one point per bucket of a few milliseconds. Each point keeps the
//! minimum and maximum in that bucket, which is what gives a waveform its filled shape,
//! plus RMS for a level meter.
//!
//! The producer never blocks on the consumer. If nothing drains the buffer, the oldest
//! points are discarded and a counter records how many were lost, so a stalled UI can
//! never stall a recording.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use serde::Serialize;

/// Waveform buckets produced per second. Comfortably finer than a 60 Hz redraw.
pub const POINTS_PER_SECOND: u32 = 100;

/// How many points to retain when nothing is draining them.
const DEFAULT_CAPACITY: usize = POINTS_PER_SECOND as usize * 30;

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct WaveformPoint {
    pub min: f32,
    pub max: f32,
    pub rms: f32,
}

#[derive(Debug)]
struct State {
    points: VecDeque<WaveformPoint>,
    capacity: usize,
    bucket_frames: usize,
    min: f32,
    max: f32,
    sum_squares: f64,
    count: usize,
    dropped: u64,
}

impl State {
    fn reset_bucket(&mut self) {
        self.min = f32::MAX;
        self.max = f32::MIN;
        self.sum_squares = 0.0;
        self.count = 0;
    }

    fn flush_bucket(&mut self) {
        if self.count == 0 {
            return;
        }
        let point = WaveformPoint {
            min: self.min,
            max: self.max,
            rms: (self.sum_squares / self.count as f64).sqrt() as f32,
        };
        if self.points.len() == self.capacity {
            self.points.pop_front();
            self.dropped += 1;
        }
        self.points.push_back(point);
        self.reset_bucket();
    }
}

/// Producer half, owned by a capture thread.
#[derive(Debug, Clone)]
pub struct WaveformMonitor {
    state: Arc<Mutex<State>>,
}

/// Consumer half, owned by whatever is drawing.
#[derive(Debug, Clone)]
pub struct WaveformReader {
    state: Arc<Mutex<State>>,
}

/// Create a producer and consumer pair for one track.
pub fn channel(sample_rate: u32) -> (WaveformMonitor, WaveformReader) {
    let bucket_frames = (sample_rate / POINTS_PER_SECOND).max(1) as usize;
    let state = Arc::new(Mutex::new(State {
        points: VecDeque::with_capacity(DEFAULT_CAPACITY),
        capacity: DEFAULT_CAPACITY,
        bucket_frames,
        min: f32::MAX,
        max: f32::MIN,
        sum_squares: 0.0,
        count: 0,
        dropped: 0,
    }));

    (
        WaveformMonitor {
            state: Arc::clone(&state),
        },
        WaveformReader { state },
    )
}

impl WaveformMonitor {
    /// Fold another block of mono samples into the current bucket.
    pub fn push(&self, samples: &[f32]) {
        let Ok(mut state) = self.state.lock() else {
            // A poisoned lock means the reader panicked. Losing the waveform is
            // survivable; losing the recording is not, so this is swallowed.
            return;
        };

        for sample in samples {
            state.min = state.min.min(*sample);
            state.max = state.max.max(*sample);
            state.sum_squares += (*sample as f64) * (*sample as f64);
            state.count += 1;

            if state.count >= state.bucket_frames {
                state.flush_bucket();
            }
        }
    }
}

impl WaveformReader {
    /// Take every point produced since the last call.
    pub fn drain(&self) -> Vec<WaveformPoint> {
        let Ok(mut state) = self.state.lock() else {
            return Vec::new();
        };
        state.points.drain(..).collect()
    }

    /// How many points were discarded because nothing drained them in time.
    pub fn dropped(&self) -> u64 {
        self.state.lock().map(|state| state.dropped).unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn produces_one_point_per_bucket() {
        let (monitor, reader) = channel(16_000);
        // 16 kHz at 100 points per second is 160 frames per bucket.
        monitor.push(&vec![0.5; 160 * 3]);

        let points = reader.drain();
        assert_eq!(points.len(), 3);
        assert!((points[0].rms - 0.5).abs() < 1e-6);
        assert_eq!(points[0].max, 0.5);
    }

    #[test]
    fn a_partial_bucket_is_held_until_it_fills() {
        let (monitor, reader) = channel(16_000);
        monitor.push(&vec![0.25; 80]);
        assert!(reader.drain().is_empty());

        monitor.push(&vec![0.25; 80]);
        assert_eq!(reader.drain().len(), 1);
    }

    #[test]
    fn keeps_the_extremes_within_a_bucket() {
        let (monitor, reader) = channel(16_000);
        let mut samples = vec![0.0; 160];
        samples[10] = -0.8;
        samples[20] = 0.9;
        monitor.push(&samples);

        let points = reader.drain();
        assert_eq!(points[0].min, -0.8);
        assert_eq!(points[0].max, 0.9);
    }

    #[test]
    fn draining_twice_does_not_repeat_points() {
        let (monitor, reader) = channel(16_000);
        monitor.push(&vec![0.1; 160]);

        assert_eq!(reader.drain().len(), 1);
        assert!(reader.drain().is_empty());
    }

    #[test]
    fn an_undrained_buffer_drops_the_oldest_rather_than_growing() {
        let (monitor, reader) = channel(16_000);
        let buckets = DEFAULT_CAPACITY + 50;
        monitor.push(&vec![0.2; 160 * buckets]);

        assert_eq!(reader.drain().len(), DEFAULT_CAPACITY);
        assert_eq!(reader.dropped(), 50);
    }
}
