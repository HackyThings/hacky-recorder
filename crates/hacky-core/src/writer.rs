//! WAV output.
//!
//! Tracks are written as 16-bit PCM. Whisper takes float samples either way, and 16-bit
//! is both plenty for speech and half the size on disk.

use std::path::Path;

use crate::error::{Error, Result};

/// Write mono float samples to a 16-bit PCM WAV file.
///
/// Samples outside the valid range are clamped rather than allowed to wrap, since a
/// wrapped sample turns a loud moment into a burst of noise.
pub fn write_wav_mono(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };

    let mut writer = hound::WavWriter::create(path, spec).map_err(|source| Error::Wav {
        path: path.to_path_buf(),
        source,
    })?;

    for sample in samples {
        let scaled = (sample.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        writer.write_sample(scaled).map_err(|source| Error::Wav {
            path: path.to_path_buf(),
            source,
        })?;
    }

    writer.finalize().map_err(|source| Error::Wav {
        path: path.to_path_buf(),
        source,
    })?;

    // Commit it before returning. The caller treats a returned Ok as "this WAV exists"
    // and deletes the raw stream it was built from, so until the bytes are actually on
    // the device there is a window where a power loss takes both copies — in a design
    // whose whole point is that a crash is cheap. The raw writer syncs every ten seconds
    // for exactly this reason; the finished file deserves the same.
    // Opened for write, not read: on Windows `sync_all` is FlushFileBuffers, which the
    // handle must hold write access to use.
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)?
        .sync_all()?;

    Ok(())
}

/// Read a WAV file as mono samples, reporting its sample rate.
///
/// Accepts the integer and float formats a recorder is likely to produce, and averages
/// multiple channels down rather than taking the first, so a file with content
/// panned to one channel is not silently halved.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path).map_err(|source| Error::Wav {
        path: path.to_path_buf(),
        source,
    })?;

    let spec = reader.spec();
    let channels = spec.channels.max(1) as usize;

    let interleaved: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|source| Error::Wav {
                path: path.to_path_buf(),
                source,
            })?,
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1_i64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|sample| sample.map(|value| value as f32 * scale))
                .collect::<std::result::Result<Vec<_>, _>>()
                .map_err(|source| Error::Wav {
                    path: path.to_path_buf(),
                    source,
                })?
        }
    };

    Ok((
        crate::resample::downmix_to_mono(&interleaved, channels),
        spec.sample_rate,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_through_a_wav_file() {
        let dir = std::env::temp_dir().join("hacky-recorder-writer-test");
        let path = dir.join("tone.wav");
        let samples: Vec<f32> = (0..1_000).map(|i| (i as f32 / 1_000.0) - 0.5).collect();

        write_wav_mono(&path, &samples, 16_000).unwrap();

        let mut reader = hound::WavReader::open(&path).unwrap();
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, 16_000);
        assert_eq!(reader.spec().bits_per_sample, 16);

        let decoded: Vec<f32> = reader
            .samples::<i16>()
            .map(|s| s.unwrap() as f32 / i16::MAX as f32)
            .collect();
        assert_eq!(decoded.len(), samples.len());
        for (original, decoded) in samples.iter().zip(&decoded) {
            assert!((original - decoded).abs() < 1e-3);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_written_file_reads_back_as_mono_at_the_same_rate() {
        let dir = std::env::temp_dir().join("hacky-recorder-read-test");
        let path = dir.join("tone.wav");
        let samples: Vec<f32> = (0..500).map(|i| (i as f32 / 500.0) - 0.5).collect();

        write_wav_mono(&path, &samples, 16_000).unwrap();
        let (decoded, rate) = read_wav_mono(&path).unwrap();

        assert_eq!(rate, 16_000);
        assert_eq!(decoded.len(), samples.len());
        for (original, decoded) in samples.iter().zip(&decoded) {
            assert!((original - decoded).abs() < 1e-3);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn out_of_range_samples_clamp_instead_of_wrapping() {
        let dir = std::env::temp_dir().join("hacky-recorder-writer-clamp");
        let path = dir.join("hot.wav");

        write_wav_mono(&path, &[4.0, -4.0], 16_000).unwrap();

        let mut reader = hound::WavReader::open(&path).unwrap();
        let decoded: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(decoded, vec![i16::MAX, -i16::MAX]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
