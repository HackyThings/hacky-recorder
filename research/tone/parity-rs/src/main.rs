// Numerical parity check between sherpa-onnx through Rust and the Python spike.
//
// Windows a mono WAV exactly like the research tag.py (2 s window, 1 s hop, zero-padded
// tail) and prints laugh_max per window. Diff the output against tag.py's CSV for the
// same file: identical numbers mean the Rust integration can inherit every threshold
// the research measured.
//
// Uses sherpa-rs-sys directly, not the sherpa-rs wrapper: the wrapper's compute()
// returns event names without probabilities, which makes thresholds impossible, and it
// never calls SherpaOnnxAudioTaggingFreeResults, which leaks per call.
//
// Usage: tone-parity <model-dir> <wav> [limit-secs]

use std::env;
use std::ffi::{CStr, CString};

const LAUGH: [&str; 5] = ["Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle"];
const TOP_K: i32 = 527;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: tone-parity <model-dir> <wav> [limit-secs]");
        std::process::exit(2);
    }
    let (model_dir, wav_path) = (&args[1], &args[2]);
    let limit: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(120.0);

    let mut reader = hound::WavReader::open(wav_path).expect("open wav");
    let spec = reader.spec();
    assert_eq!(spec.channels, 1, "expected mono");
    let rate = spec.sample_rate as usize;
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|s| s.unwrap() as f32 / 32768.0)
            .collect(),
        hound::SampleFormat::Float => reader.samples::<f32>().map(|s| s.unwrap()).collect(),
    };
    let n = ((limit * rate as f64) as usize).min(samples.len());
    let samples = &samples[..n];

    let model = CString::new(format!("{model_dir}/model.int8.onnx")).unwrap();
    let labels = CString::new(format!("{model_dir}/class_labels_indices.csv")).unwrap();
    let provider = CString::new("cpu").unwrap();
    let empty = CString::new("").unwrap();

    let config = sherpa_rs_sys::SherpaOnnxAudioTaggingConfig {
        model: sherpa_rs_sys::SherpaOnnxAudioTaggingModelConfig {
            zipformer: sherpa_rs_sys::SherpaOnnxOfflineZipformerAudioTaggingModelConfig {
                model: model.as_ptr(),
            },
            ced: empty.as_ptr(),
            num_threads: 4,
            debug: 0,
            provider: provider.as_ptr(),
        },
        labels: labels.as_ptr(),
        top_k: TOP_K,
    };

    unsafe {
        let tagger = sherpa_rs_sys::SherpaOnnxCreateAudioTagging(&config);
        assert!(!tagger.is_null(), "failed to create tagger");

        let win = 2 * rate;
        let hop = rate;
        let mut pos = 0usize;
        println!("start,end,laugh_max");
        while pos + hop <= samples.len() {
            let end = (pos + win).min(samples.len());
            let mut chunk = samples[pos..end].to_vec();
            chunk.resize(win, 0.0);

            let stream = sherpa_rs_sys::SherpaOnnxAudioTaggingCreateOfflineStream(tagger);
            sherpa_rs_sys::SherpaOnnxAcceptWaveformOffline(
                stream,
                rate as i32,
                chunk.as_ptr(),
                chunk.len() as i32,
            );
            let results = sherpa_rs_sys::SherpaOnnxAudioTaggingCompute(tagger, stream, TOP_K);

            let mut laugh = 0.0f32;
            for i in 0..TOP_K as usize {
                let ev = *results.add(i);
                let name = CStr::from_ptr((*ev).name).to_string_lossy();
                if LAUGH.contains(&name.as_ref()) && (*ev).prob > laugh {
                    laugh = (*ev).prob;
                }
            }
            sherpa_rs_sys::SherpaOnnxAudioTaggingFreeResults(results);
            sherpa_rs_sys::SherpaOnnxDestroyOfflineStream(stream);

            println!(
                "{:.2},{:.2},{:.4}",
                pos as f64 / rate as f64,
                (pos + win) as f64 / rate as f64,
                laugh
            );
            pos += hop;
        }
        sherpa_rs_sys::SherpaOnnxDestroyAudioTagging(tagger);
    }
}
