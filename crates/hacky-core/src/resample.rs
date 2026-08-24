//! Channel downmixing and sample rate conversion.
//!
//! Endpoints hand back whatever format they are mixing at, typically 32-bit float
//! stereo at 48 kHz. Whisper wants 16 kHz mono, so every track passes through here on
//! the way out.
//!
//! Conversion happens once, when a session stops, rather than per packet while
//! recording. That is a deliberate trade. An FFT resampler has an inherent output
//! delay, and threading that delay back through per-packet timestamps is exactly the
//! kind of off-by-a-few-milliseconds bug that would quietly misalign two tracks. Doing
//! it in one pass at the end means the timeline stays in the device's own frame domain
//! while recording, where the QPC timestamps are directly meaningful.
//!
//! The cost is memory: a track is held at its native rate until the session ends,
//! which is roughly 350 MB per hour per track at 48 kHz. Streaming the conversion with
//! explicit delay compensation is the obvious future improvement.

use rubato::{FftFixedIn, Resampler};

use crate::error::{Error, Result};

/// Frames per resampler chunk. Large enough to keep the FFT efficient, small enough
/// that the tail handling stays cheap.
const CHUNK_FRAMES: usize = 4_096;
const SUB_CHUNKS: usize = 2;

/// Average interleaved multi-channel audio down to a single channel.
///
/// Averaging rather than taking channel zero matters for loopback capture, where an
/// application may pan a source or emit audio on only one channel.
pub fn downmix_to_mono(interleaved: &[f32], channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(interleaved.len().checked_div(channels).unwrap_or(0));
    downmix_to_mono_into(interleaved, channels, &mut out);
    out
}

/// [`downmix_to_mono`] appending into a caller-owned buffer.
///
/// The capture loop runs this on every packet, so it reuses one scratch buffer rather
/// than allocating a few hundred times a second.
pub fn downmix_to_mono_into(interleaved: &[f32], channels: usize, out: &mut Vec<f32>) {
    if channels == 0 {
        return;
    }
    if channels == 1 {
        out.extend_from_slice(interleaved);
        return;
    }

    let scale = 1.0 / channels as f32;
    out.extend(
        interleaved
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() * scale),
    );
}

/// A rate converter that survives across calls.
///
/// Long recordings are converted a chunk at a time so they never have to fit in memory
/// whole. That only works if the filter keeps its state between chunks; building a fresh
/// resampler per chunk would leave an audible seam at every boundary and trim the startup
/// delay over and over.
pub struct StreamingResampler {
    inner: Option<FftFixedIn<f32>>,
    pending: Vec<f32>,
    /// Output frames still to be discarded to compensate for the filter's startup delay.
    delay_remaining: usize,
}

impl StreamingResampler {
    pub fn new(from_rate: u32, to_rate: u32) -> Result<Self> {
        if from_rate == to_rate {
            return Ok(Self {
                inner: None,
                pending: Vec::new(),
                delay_remaining: 0,
            });
        }

        let resampler = FftFixedIn::<f32>::new(
            from_rate as usize,
            to_rate as usize,
            CHUNK_FRAMES,
            SUB_CHUNKS,
            1,
        )
        .map_err(|e| Error::Resample(e.to_string()))?;
        let delay_remaining = resampler.output_delay();

        Ok(Self {
            inner: Some(resampler),
            pending: Vec::new(),
            delay_remaining,
        })
    }

    /// Feed input and append whatever output is ready.
    pub fn push(&mut self, input: &[f32], output: &mut Vec<f32>) -> Result<()> {
        let Some(resampler) = self.inner.as_mut() else {
            output.extend_from_slice(input);
            return Ok(());
        };

        self.pending.extend_from_slice(input);
        let mut consumed = 0;

        loop {
            let needed = resampler.input_frames_next();
            if self.pending.len() - consumed < needed {
                break;
            }
            let batch = resampler
                .process(&[&self.pending[consumed..consumed + needed]], None)
                .map_err(|e| Error::Resample(e.to_string()))?;
            append_trimmed(&batch[0], &mut self.delay_remaining, output);
            consumed += needed;
        }

        self.pending.drain(..consumed);
        Ok(())
    }

    /// Push the last partial chunk through and drain the filter.
    pub fn finish(&mut self, output: &mut Vec<f32>) -> Result<()> {
        let Some(resampler) = self.inner.as_mut() else {
            return Ok(());
        };

        if !self.pending.is_empty() {
            let batch = resampler
                .process_partial(Some(&[&self.pending[..]]), None)
                .map_err(|e| Error::Resample(e.to_string()))?;
            append_trimmed(&batch[0], &mut self.delay_remaining, output);
            self.pending.clear();
        }

        let batch = resampler
            .process_partial::<Vec<f32>>(None, None)
            .map_err(|e| Error::Resample(e.to_string()))?;
        append_trimmed(&batch[0], &mut self.delay_remaining, output);

        Ok(())
    }
}

/// Append `batch`, skipping any startup delay that has not been discarded yet.
fn append_trimmed(batch: &[f32], delay_remaining: &mut usize, output: &mut Vec<f32>) {
    if *delay_remaining == 0 {
        output.extend_from_slice(batch);
        return;
    }
    let skip = (*delay_remaining).min(batch.len());
    *delay_remaining -= skip;
    output.extend_from_slice(&batch[skip..]);
}

/// Convert a mono buffer from `from_rate` to `to_rate` in one call.
///
/// The resampler's own output delay is trimmed from the front so the returned buffer
/// starts at the same instant the input did. Without that, two tracks captured at
/// different device rates would end up offset from each other by a constant.
pub fn resample_mono(input: &[f32], from_rate: u32, to_rate: u32) -> Result<Vec<f32>> {
    if from_rate == to_rate {
        return Ok(input.to_vec());
    }
    if input.is_empty() {
        return Ok(Vec::new());
    }

    let expected = (input.len() as u64 * to_rate as u64 / from_rate as u64) as usize;
    let mut output = Vec::with_capacity(expected);
    let mut resampler = StreamingResampler::new(from_rate, to_rate)?;

    resampler.push(input, &mut output)?;
    resampler.finish(&mut output)?;
    output.truncate(expected);

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn downmix_averages_channels() {
        let stereo = [1.0, 0.0, 0.5, 0.5, -1.0, 1.0];
        assert_eq!(downmix_to_mono(&stereo, 2), vec![0.5, 0.5, 0.0]);
    }

    #[test]
    fn downmix_passes_mono_through() {
        let mono = [0.1, 0.2, 0.3];
        assert_eq!(downmix_to_mono(&mono, 1), mono.to_vec());
    }

    #[test]
    fn downmix_ignores_a_trailing_partial_frame() {
        // A truncated final frame is dropped rather than producing a bogus sample.
        let stereo = [1.0, 1.0, 1.0];
        assert_eq!(downmix_to_mono(&stereo, 2), vec![1.0]);
    }

    #[test]
    fn matching_rates_short_circuit() {
        let input = vec![0.25; 100];
        assert_eq!(resample_mono(&input, 16_000, 16_000).unwrap(), input);
    }

    #[test]
    fn downsampling_produces_the_expected_length() {
        let input = vec![0.0; 48_000];
        let output = resample_mono(&input, 48_000, 16_000).unwrap();
        assert_eq!(output.len(), 16_000);
    }

    #[test]
    fn non_integer_ratio_produces_the_expected_length() {
        let input = vec![0.0; 44_100];
        let output = resample_mono(&input, 44_100, 16_000).unwrap();
        assert_eq!(output.len(), 16_000);
    }

    /// A sine well below the Nyquist limit of the output rate should survive the trip
    /// with its amplitude intact and still be sitting where it started in time, which is
    /// what "the delay was trimmed" actually means in practice.
    ///
    /// The tolerance is loose on purpose. Delay compensation works in whole output
    /// frames while the filter's true group delay does not have to land on one, and the
    /// overlap-add stage adds a little ripple. What the assertion actually rules out is
    /// the failure that matters: a track arriving offset by a meaningful amount of time,
    /// which would show up here as a deviation near the amplitude of the tone itself.
    #[test]
    fn a_tone_survives_downsampling_in_phase() {
        let from = 48_000;
        let to = 16_000;
        let freq = 440.0;
        let input: Vec<f32> = (0..from)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / from as f32).sin())
            .collect();

        let output = resample_mono(&input, from, to).unwrap();

        // Skip the filter's settling region at each end before comparing.
        let skip = 800;
        let mut worst = 0.0f32;
        let mut peak = 0.0f32;
        let tail = output.len() - skip;
        for (i, actual) in output.iter().enumerate().take(tail).skip(skip) {
            let expected = (2.0 * std::f32::consts::PI * freq * i as f32 / to as f32).sin();
            worst = worst.max((actual - expected).abs());
            peak = peak.max(actual.abs());
        }

        assert!(worst < 0.1, "worst deviation was {worst}");
        assert!(
            (0.9..=1.1).contains(&peak),
            "amplitude was not preserved: peak {peak}"
        );
    }

    #[test]
    fn empty_input_is_handled() {
        assert!(resample_mono(&[], 48_000, 16_000).unwrap().is_empty());
    }
}
