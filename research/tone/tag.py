"""Window each track of a hacky-recorder session and score every window for laughter.

Usage:
    python tag.py <stem-or-wav> [--model zipformer|ced] [--window 2.0] [--hop 1.0]

<stem-or-wav> is either a session stem (the directory + stem prefix, e.g.
<recordings>/<session-stem>) in which case every
<stem>_<Track>.wav is processed, or a single WAV path.

Output: out/<stem>.<model>.csv with one row per window per track:
    track,start,end,speech,laughter,giggle,snicker,belly_laugh,chuckle,laugh_max
where laugh_max is the max over the five adult-laughter classes.
"""

import argparse
import csv
import glob
import os
import sys
import time
import wave

import numpy as np
import sherpa_onnx

HERE = os.path.dirname(os.path.abspath(__file__))
# Data (models, corpus audio, outputs) lives outside the repo; point HACKY_TONE_DATA
# at it. Model weights, recordings and outputs must never be committed.
DATA = os.environ.get("HACKY_TONE_DATA", HERE)
MODELS = {
    "zipformer": os.path.join(DATA, "models", "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"),
    "ced": os.path.join(DATA, "models", "sherpa-onnx-ced-base-audio-tagging-2024-04-19"),
}
# AudioSet class names as they appear in class_labels_indices.csv
LAUGH_CLASSES = ["Laughter", "Giggle", "Snicker", "Belly laugh", "Chuckle, chortle"]
# other vocal events worth a column, csv column -> AudioSet display name
EVENT_CLASSES = {
    "cough": "Cough",
    "throat_clearing": "Throat clearing",
    "sniff": "Sniff",
    "sneeze": "Sneeze",
    "sigh": "Sigh",
    "gasp": "Gasp",
    "whistling": "Whistling",
}
COLS = ["speech", "laughter", "giggle", "snicker", "belly_laugh", "chuckle"]
NAMES = ["Speech"] + LAUGH_CLASSES + list(EVENT_CLASSES.values())


def load_tagger(kind: str, threads: int) -> sherpa_onnx.AudioTagging:
    d = MODELS[kind]
    model = os.path.join(d, "model.int8.onnx")
    labels = os.path.join(d, "class_labels_indices.csv")
    if kind == "zipformer":
        mc = sherpa_onnx.AudioTaggingModelConfig(
            zipformer=sherpa_onnx.OfflineZipformerAudioTaggingModelConfig(model=model),
            num_threads=threads,
            provider="cpu",
        )
    else:
        mc = sherpa_onnx.AudioTaggingModelConfig(ced=model, num_threads=threads, provider="cpu")
    return sherpa_onnx.AudioTagging(sherpa_onnx.AudioTaggingConfig(model=mc, labels=labels, top_k=527))


def read_wav(path: str):
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1, f"{path}: expected mono"
        rate = w.getframerate()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        # hacky-recorder writes 32-bit float WAVs
        samples = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    else:
        raise SystemExit(f"{path}: unsupported sample width {width}")
    return rate, samples


def score(tagger, rate, chunk) -> dict:
    s = tagger.create_stream()
    s.accept_waveform(rate, chunk)
    events = tagger.compute(s, 527)
    probs = {e.name: e.prob for e in events}
    return {n: probs.get(n, 0.0) for n in NAMES}


def tracks_for(arg: str):
    if arg.lower().endswith(".wav"):
        base = os.path.basename(arg)[:-4]
        name = base.rsplit("_", 1)[-1] if "_" in base else base
        return [(name, arg)]
    found = sorted(glob.glob(arg + "_*.wav"))
    if not found:
        raise SystemExit(f"no <stem>_<Track>.wav files match {arg}_*.wav")
    return [(os.path.basename(p)[len(os.path.basename(arg)) + 1 : -4], p) for p in found]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--model", choices=list(MODELS), default="zipformer")
    ap.add_argument("--window", type=float, default=2.0)
    ap.add_argument("--hop", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=float, default=0.0, help="only the first N seconds (0 = all)")
    ap.add_argument("--tag", default="", help="suffix for the output name, e.g. w5 -> <stem>.zipformer-w5.csv")
    a = ap.parse_args()

    tagger = load_tagger(a.model, a.threads)
    stem = os.path.basename(a.stem)[:-4] if a.stem.lower().endswith(".wav") else os.path.basename(a.stem)
    os.makedirs(os.path.join(DATA, "out"), exist_ok=True)
    model_name = f"{a.model}-{a.tag}" if a.tag else a.model
    out_path = os.path.join(DATA, "out", f"{stem}.{model_name}.csv")

    t0 = time.time()
    n = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["track", "start", "end"] + COLS + ["laugh_max"] + list(EVENT_CLASSES))
        for track, path in tracks_for(a.stem):
            rate, samples = read_wav(path)
            if a.limit:
                samples = samples[: int(a.limit * rate)]
            win = int(a.window * rate)
            hop = int(a.hop * rate)
            total = len(samples)
            print(f"{track}: {total / rate:.0f}s at {rate} Hz, {a.model}", file=sys.stderr)
            pos = 0
            while pos + hop <= total:
                chunk = samples[pos : pos + win]
                if len(chunk) < win:
                    chunk = np.pad(chunk, (0, win - len(chunk)))
                r = score(tagger, rate, chunk)
                laugh = max(r[c] for c in LAUGH_CLASSES)
                w.writerow(
                    [track, f"{pos / rate:.2f}", f"{(pos + win) / rate:.2f}"]
                    + [f"{r[nm]:.4f}" for nm in ["Speech"] + LAUGH_CLASSES]
                    + [f"{laugh:.4f}"]
                    + [f"{r[dn]:.4f}" for dn in EVENT_CLASSES.values()]
                )
                pos += hop
                n += 1
                if n % 500 == 0:
                    print(f"  {n} windows, {time.time() - t0:.0f}s", file=sys.stderr)
    print(f"wrote {out_path}: {n} windows in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
