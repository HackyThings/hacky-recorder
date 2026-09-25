"""Split a track WAV into anonymous voices and print what was found.

The counterpart to mix.py: that one scores against a corpus, this one runs over any
track so a result can be looked at. Prints one row per stretch of speech, and a summary
per voice — how much of the track it holds, and in how many turns.

That summary is worth reading. A track that really does carry two speakers splits into
two voices that both hold multi-second turns. A track carrying one speaker, forced to
find two, puts almost everything in one voice and leaves the other holding a scatter of
sub-second fragments. The shape of the split says more than the fact of it.

Usage:
    python diarize.py track.wav --speakers 2
    python diarize.py track.wav --speakers -1 --threshold 0.8    # guess the count
"""

import argparse
import csv
import sys
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

from mix import MODELS, SEGMENTATION


def read_wav(path):
    with wave.open(str(path)) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected one 16-bit channel, the shape a track has")
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, rate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--speakers", type=int, default=-1, help="-1 to choose the count")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--embedding", default="nemo_en_titanet_large.onnx")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", help="write the segments here as CSV")
    args = ap.parse_args()

    samples, rate = read_wav(args.wav)
    seconds = len(samples) / rate

    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(SEGMENTATION)
            ),
            num_threads=args.threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(MODELS / args.embedding), num_threads=args.threads
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=args.speakers, threshold=args.threshold
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise SystemExit("the diarization config was rejected; check the model paths")

    print(
        f"{Path(args.wav).name}: {seconds:.0f}s at {rate} Hz, "
        f"{Path(args.embedding).stem}, "
        f"{'count given as ' + str(args.speakers) if args.speakers > 0 else 'count chosen'}",
        file=sys.stderr,
    )

    started = time.time()
    result = sherpa_onnx.OfflineSpeakerDiarization(config).process(
        samples, callback=lambda done, total: 0
    )
    segments = result.sort_by_start_time()
    elapsed = time.time() - started

    voices = sorted({s.speaker for s in segments})
    print(
        f"  {len(segments)} segments, {len(voices)} voice(s), "
        f"{elapsed:.0f}s ({seconds / max(elapsed, 1e-9):.0f}x real time)",
        file=sys.stderr,
    )
    spoken = sum(s.duration for s in segments) or 1.0
    for voice in voices:
        held = [s for s in segments if s.speaker == voice]
        total = sum(s.duration for s in held)
        print(
            f"    voice {voice}: {total:7.1f}s {total / spoken:6.1%}  "
            f"{len(held):4d} turns, {total / len(held):5.1f}s each",
            file=sys.stderr,
        )

    print("start,end,duration,voice")
    rows = [
        {
            "start": round(s.start, 2),
            "end": round(s.end, 2),
            "duration": round(s.duration, 2),
            "voice": s.speaker,
        }
        for s in segments
    ]
    for row in rows:
        print(f"{row['start']},{row['end']},{row['duration']},{row['voice']}")

    if args.out:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["start", "end", "duration", "voice"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"  wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
