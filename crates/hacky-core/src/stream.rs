//! Streaming tracks to disk while they record, and putting them back together afterwards.
//!
//! Nothing is held in memory waiting for the user to press stop. Every sample the
//! timeline emits goes straight into a plain file, so losing power forty minutes into a
//! recording costs the last couple of seconds rather than the whole session.
//!
//! The on-disk format during recording is deliberately headerless: little-endian `f32`
//! samples, mono, at the endpoint's own rate. A WAV would need its header rewritten with
//! the final length, which is exactly the field a crash leaves wrong. A raw file has
//! nothing to corrupt, so whatever reached the disk is usable.
//!
//! Alongside the raw files sits a small JSON manifest describing the session. That is
//! what makes recovery possible: it records the sample rate and track names that the raw
//! files themselves cannot carry. See [`recover`].

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::timeline::SampleSink;
use crate::{TARGET_SAMPLE_RATE, resample, writer};

/// File extension for in-progress raw tracks.
pub const RAW_EXTENSION: &str = "f32";
/// File name suffix for the session manifest.
pub const MANIFEST_SUFFIX: &str = ".session.json";

/// How much audio to buffer before pushing it at the operating system.
const FLUSH_INTERVAL_SECS: f32 = 2.0;
/// How often to force the data all the way down to the device. Less often than a flush
/// because it is far more expensive, but often enough that a hard power loss is cheap.
const SYNC_INTERVAL_SECS: f32 = 10.0;
/// Frames read at a time when converting a finished raw track.
const FINALIZE_CHUNK_FRAMES: usize = 65_536;

/// Streams timeline output to a raw file.
pub struct RawTrackWriter {
    writer: BufWriter<File>,
    path: PathBuf,
    frames_written: u64,
    frames_since_flush: usize,
    frames_since_sync: usize,
    flush_interval_frames: usize,
    sync_interval_frames: usize,
    silence: Vec<u8>,
}

impl RawTrackWriter {
    pub fn create(path: PathBuf, sample_rate: u32) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = File::create(&path)?;

        Ok(Self {
            writer: BufWriter::with_capacity(1 << 16, file),
            path,
            frames_written: 0,
            frames_since_flush: 0,
            frames_since_sync: 0,
            flush_interval_frames: (sample_rate as f32 * FLUSH_INTERVAL_SECS) as usize,
            sync_interval_frames: (sample_rate as f32 * SYNC_INTERVAL_SECS) as usize,
            // One reusable block of zeros, so filling a long silence does not allocate.
            silence: vec![0u8; 4 * 4_096],
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn frames_written(&self) -> u64 {
        self.frames_written
    }

    fn maybe_flush(&mut self, frames: usize) -> Result<()> {
        self.frames_written += frames as u64;
        self.frames_since_flush += frames;
        self.frames_since_sync += frames;

        if self.frames_since_flush >= self.flush_interval_frames {
            self.writer.flush()?;
            self.frames_since_flush = 0;

            if self.frames_since_sync >= self.sync_interval_frames {
                // Ask the operating system to actually commit it. Only the data, not the
                // metadata, since the file's length is not what recovery relies on.
                self.writer.get_ref().sync_data()?;
                self.frames_since_sync = 0;
            }
        }
        Ok(())
    }
}

impl SampleSink for RawTrackWriter {
    fn write_silence(&mut self, frames: usize) -> Result<()> {
        let mut remaining = frames * 4;
        while remaining > 0 {
            let take = remaining.min(self.silence.len());
            self.writer.write_all(&self.silence[..take])?;
            remaining -= take;
        }
        self.maybe_flush(frames)
    }

    fn write(&mut self, samples: &[f32]) -> Result<()> {
        for sample in samples {
            self.writer.write_all(&sample.to_le_bytes())?;
        }
        self.maybe_flush(samples.len())
    }

    fn finish(&mut self) -> Result<()> {
        self.writer.flush()?;
        self.writer.get_ref().sync_all()?;
        Ok(())
    }
}

/// Everything needed to rebuild a session from its raw files.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionManifest {
    pub stem: String,
    pub started_at: String,
    /// What the user called the session, if they renamed it. Kept here rather than in
    /// the app's config because it has to travel with the files: into an archive folder
    /// and back out again. Absent from every manifest written before it existed, and not
    /// written while unset, so those manifests parse unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub tracks: Vec<TrackManifest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackManifest {
    pub name: String,
    pub device_name: String,
    pub sample_rate: u32,
    /// Raw file name, relative to the manifest's own directory.
    pub raw_file: String,
    /// Always `f32le-mono` for now; present so a future format change is detectable.
    pub format: String,
}

impl SessionManifest {
    pub fn path_for(dir: &Path, stem: &str) -> PathBuf {
        dir.join(format!("{stem}{MANIFEST_SUFFIX}"))
    }

    /// Write the manifest durably, via a temporary file and a rename.
    ///
    /// This file is the only place a track's sample rate is recorded — the raw stream is
    /// headerless and cannot carry it — so a manifest that is missing or half-written
    /// leaves the `.f32` files beside it undecodable, which is the one failure this
    /// design is supposed to rule out. A plain `fs::write` can be interrupted partway
    /// and leaves exactly that. Writing to a sibling, syncing it, then renaming means a
    /// reader sees either the previous manifest or the complete new one.
    pub fn write(&self, dir: &Path) -> Result<PathBuf> {
        fs::create_dir_all(dir)?;
        let path = Self::path_for(dir, &self.stem);
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| Error::Capture(format!("failed to encode manifest: {e}")))?;

        let temp_path = path.with_extension("tmp");
        {
            let mut file = File::create(&temp_path)?;
            file.write_all(json.as_bytes())?;
            file.sync_all()?;
        }
        fs::rename(&temp_path, &path)?;
        Ok(path)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)?;
        serde_json::from_str(&text).map_err(|e| {
            Error::Capture(format!("failed to parse manifest {}: {e}", path.display()))
        })
    }
}

/// Convert one finished raw track into its final WAV, returning the samples.
///
/// Reading and resampling happen in chunks so a long recording never has to fit in
/// memory all at once on its way to the file. The returned samples are at
/// [`TARGET_SAMPLE_RATE`] and are what transcription consumes.
pub fn finalize_track(raw_path: &Path, source_rate: u32, wav_path: &Path) -> Result<Vec<f32>> {
    let file = File::open(raw_path)?;
    let mut reader = BufReader::with_capacity(1 << 16, file);

    let mut resampler = resample::StreamingResampler::new(source_rate, TARGET_SAMPLE_RATE)?;
    let mut bytes = vec![0u8; FINALIZE_CHUNK_FRAMES * 4];
    let mut native: Vec<f32> = Vec::with_capacity(FINALIZE_CHUNK_FRAMES);
    let mut converted: Vec<f32> = Vec::new();

    loop {
        let read = fill(&mut reader, &mut bytes)?;
        if read == 0 {
            break;
        }
        // A truncated tail from a crash is simply ignored, one sample at most.
        native.clear();
        native.extend(
            bytes[..read]
                .chunks_exact(4)
                .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]])),
        );
        // One resampler spans the whole file, so chunking leaves no seam.
        resampler.push(&native, &mut converted)?;
    }
    resampler.finish(&mut converted)?;

    writer::write_wav_mono(wav_path, &converted, TARGET_SAMPLE_RATE)?;
    Ok(converted)
}

/// Rebuild every track described by a manifest whose raw files are still on disk.
///
/// This is the crash path. Point it at the `.session.json` a lost run left behind and it
/// produces the WAV files that run never got to write.
pub fn recover(manifest_path: &Path) -> Result<Vec<PathBuf>> {
    let manifest = SessionManifest::read(manifest_path)?;
    let dir = manifest_path.parent().unwrap_or(Path::new("."));

    let mut produced = Vec::new();
    for track in &manifest.tracks {
        let raw_path = dir.join(&track.raw_file);
        if !raw_path.exists() {
            continue;
        }
        let wav_path = raw_path.with_extension("wav");
        finalize_track(&raw_path, track.sample_rate, &wav_path)?;
        produced.push(wav_path);
    }

    Ok(produced)
}

/// Read until the buffer is full or the file ends, since one `read` may return less.
fn fill(reader: &mut impl Read, buffer: &mut [u8]) -> Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match reader.read(&mut buffer[filled..])? {
            0 => break,
            n => filled += n,
        }
    }
    Ok(filled)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::{Packet, Timeline};

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hacky-recorder-{name}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_raw_track_is_readable_without_being_finished() {
        // The crash case: the writer is dropped without finish() ever being called.
        let dir = temp_dir("partial");
        let raw = dir.join("track.f32");
        {
            let mut sink = RawTrackWriter::create(raw.clone(), 16_000).unwrap();
            // Enough to cross the flush threshold, then simply abandon the writer.
            sink.write(&vec![0.5; 16_000 * 3]).unwrap();
        }

        let wav = dir.join("track.wav");
        let samples = finalize_track(&raw, 16_000, &wav).unwrap();

        assert!(wav.exists());
        assert!(
            !samples.is_empty(),
            "a crashed recording should still yield audio"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn silence_and_samples_land_in_the_right_order() {
        let dir = temp_dir("order");
        let raw = dir.join("track.f32");
        {
            let mut sink = RawTrackWriter::create(raw.clone(), 16_000).unwrap();
            sink.write(&[1.0, 1.0]).unwrap();
            sink.write_silence(3).unwrap();
            sink.write(&[-1.0]).unwrap();
            sink.finish().unwrap();
            assert_eq!(sink.frames_written(), 6);
        }

        let bytes = fs::read(&raw).unwrap();
        let decoded: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .collect();
        assert_eq!(decoded, vec![1.0, 1.0, 0.0, 0.0, 0.0, -1.0]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_timeline_streams_straight_through_to_a_file() {
        let dir = temp_dir("timeline");
        let raw = dir.join("track.f32");
        let sink = RawTrackWriter::create(raw.clone(), 16_000).unwrap();
        let mut timeline = Timeline::new(16_000, 0, Box::new(sink));

        let samples = vec![0.25; 160];
        timeline
            .push(Packet {
                qpc_100ns: Some(0),
                samples: &samples,
                silent: false,
                discontinuity: false,
            })
            .unwrap();
        // The second packet claims to start one second after the origin, so the file must
        // run to exactly that point and then hold the packet. Placement is absolute, so
        // the total is the packet's start plus its length, not the sum of both packets
        // plus a gap.
        timeline
            .push(Packet {
                qpc_100ns: Some(10_000_000),
                samples: &samples,
                silent: false,
                discontinuity: false,
            })
            .unwrap();
        timeline.finish().unwrap();

        let bytes = fs::read(&raw).unwrap();
        assert_eq!(bytes.len(), (16_000 + 160) * 4);
        assert_eq!(timeline.stats().silence_inserted_frames, 16_000 - 160);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_manifest_round_trips_and_drives_recovery() {
        let dir = temp_dir("recover");
        let raw_name = "session_TrackA.f32";
        {
            let mut sink = RawTrackWriter::create(dir.join(raw_name), 16_000).unwrap();
            sink.write(&vec![0.3; 8_000]).unwrap();
            sink.finish().unwrap();
        }

        let manifest = SessionManifest {
            stem: "session".into(),
            started_at: "2026-01-01T00:00:00".into(),
            name: None,
            tracks: vec![TrackManifest {
                name: "Track A".into(),
                device_name: "test".into(),
                sample_rate: 16_000,
                raw_file: raw_name.into(),
                format: "f32le-mono".into(),
            }],
        };
        let manifest_path = manifest.write(&dir).unwrap();

        let produced = recover(&manifest_path).unwrap();
        assert_eq!(produced.len(), 1);
        assert!(produced[0].exists());

        let _ = fs::remove_dir_all(&dir);
    }

    /// Every manifest written before sessions could be named lacks the field. They must
    /// keep loading, or every old session vanishes from the list at once.
    #[test]
    fn a_manifest_written_before_names_existed_still_parses() {
        let dir = temp_dir("unnamed-manifest");
        let path = dir.join("session_2026-01-01_000000.session.json");
        fs::write(
            &path,
            r#"{
  "stem": "session_2026-01-01_000000",
  "started_at": "2026-01-01T00:00:00",
  "tracks": [
    {
      "name": "A",
      "device_name": "test",
      "sample_rate": 16000,
      "raw_file": "session_2026-01-01_000000_A.f32",
      "format": "f32le-mono"
    }
  ]
}"#,
        )
        .unwrap();

        let manifest = SessionManifest::read(&path).unwrap();
        assert_eq!(manifest.name, None);
        assert_eq!(manifest.tracks.len(), 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_name_round_trips_and_an_absent_one_is_not_written() {
        let dir = temp_dir("named-manifest");
        let mut manifest = SessionManifest {
            stem: "session_2026-01-01_000000".into(),
            started_at: "2026-01-01T00:00:00".into(),
            name: Some("Alpha".into()),
            tracks: Vec::new(),
        };

        let path = manifest.write(&dir).unwrap();
        assert_eq!(
            SessionManifest::read(&path).unwrap().name.as_deref(),
            Some("Alpha")
        );

        manifest.name = None;
        let path = manifest.write(&dir).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("\"name\""));
        assert_eq!(SessionManifest::read(&path).unwrap().name, None);

        let _ = fs::remove_dir_all(&dir);
    }
}
