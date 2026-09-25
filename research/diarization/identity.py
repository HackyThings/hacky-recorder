"""Can a speaker be recognised from a voice sample, rather than clustered out of a track?

Clustering has to discover the speakers on a track with nothing to go on. This recorder
usually has something to go on: a track captured from an input endpoint carries one
speaker cleanly for the whole session, which is a voice sample nobody had to collect.
Matching against a stored sample skips the clustering step that `mix.py` measures as the
weak one, so it is worth knowing separately whether the embeddings themselves separate
speakers.

The test: split each speaker's own audio in half by time, embed each half on its own, and
compare every half to every other. A speaker's two halves are the same voice recorded at
different moments — what enrolling once and matching later actually looks like. Two
different speakers are the case that has to score lower.

Usage:
    python identity.py --recordings Bmr009 Btr001 --speakers 3 --window 600 1800
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import sherpa_onnx

from mix import AUDIO, MODELS, read_window, speakers_of, turns_of

# TitaNet has a fixed maximum input length and a long turn exceeds it outright, so audio
# is embedded in slices this long and averaged. Short slices are the usual practice.
SLICE_SECS = 15.0
BUDGET_SECS = 90.0


def embed_slices(extractor, samples, rate, turns):
    vectors = []
    taken = 0.0
    for start, end in turns:
        at = start
        while at < end and taken < BUDGET_SECS:
            stop = min(at + SLICE_SECS, end)
            chunk = samples[int(at * rate) : int(stop * rate)]
            at = stop
            if len(chunk) < rate:  # under a second is not worth embedding
                continue
            stream = extractor.create_stream()
            stream.accept_waveform(sample_rate=rate, waveform=chunk)
            stream.input_finished()
            vectors.append(np.array(extractor.compute(stream)))
            taken += len(chunk) / rate
    if not vectors:
        return None
    mean = np.mean(vectors, axis=0)
    return mean / np.linalg.norm(mean)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", nargs="+", default=["Bmr009", "Btr001"])
    ap.add_argument("--speakers", type=int, default=3)
    ap.add_argument("--window", nargs=2, type=float, default=[600.0, 1800.0])
    ap.add_argument("--embedding", default="nemo_en_titanet_large.onnx")
    args = ap.parse_args()

    lo, hi = args.window
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(MODELS / args.embedding), num_threads=8
        )
    )

    for recording in args.recordings:
        available = speakers_of(recording)
        ranked = sorted(
            available,
            key=lambda c: sum(e - s for s, e in turns_of(recording, c[0], lo, hi)),
            reverse=True,
        )[: args.speakers]

        halves = {}
        for who, chan in ranked:
            samples, rate = read_window(AUDIO / f"{recording}_{chan}.wav", lo, hi)
            turns = turns_of(recording, who, lo, hi)
            if not turns:
                continue
            # Split by time, not at random: the two halves must come from different parts
            # of the recording or they share whatever the microphone was doing at the time.
            middle = len(turns) // 2
            for tag, part in (("a", turns[:middle]), ("b", turns[middle:])):
                vector = embed_slices(extractor, samples, rate, part)
                if vector is not None:
                    halves[f"{who}.{tag}"] = vector

        names = list(halves)
        print(f"\n# {recording}, {len(names) // 2} speakers, "
              f"window {lo:.0f}-{hi:.0f}s, {Path(args.embedding).stem}")
        print("  " + " " * 12 + "".join(f"{n:>12}" for n in names))
        for a in names:
            row = "".join(f"{float(halves[a] @ halves[b]):12.3f}" for b in names)
            print(f"  {a:12}{row}")

        same = [
            float(halves[f"{a}"] @ halves[f"{b}"])
            for a, b in itertools.combinations(names, 2)
            if a.split(".")[0] == b.split(".")[0]
        ]
        different = [
            float(halves[f"{a}"] @ halves[f"{b}"])
            for a, b in itertools.combinations(names, 2)
            if a.split(".")[0] != b.split(".")[0]
        ]
        if same and different:
            print(
                f"  same speaker, different halves: {min(same):.3f} to {max(same):.3f}\n"
                f"  different speakers:             {min(different):.3f} to "
                f"{max(different):.3f}\n"
                f"  margin (worst same - best different): "
                f"{min(same) - max(different):+.3f}"
            )


if __name__ == "__main__":
    main()
