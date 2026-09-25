"""Score speaker diarization against the ICSI corpus annotations.

The corpus gives one close-talk headset channel per speaker plus a transcript saying who
spoke when. Summing several of those channels makes a single track carrying several
speakers whose ground truth is known exactly, which is the thing a real track of several
speakers never has.

Each channel is gated to its own speaker's annotated turns before summing. Without that
the mixture is not what it claims to be: a headset hears the whole room, so a subset of
channels smuggles in speakers the reference does not label, and the false alarm rate
measures the spill rather than the system (measured: 820% before gating, 12% after).
Gated, what is left is one clean stream per speaker summed into one channel, which is the
shape a loopback endpoint carries when several speakers are rendered to it.

Usage:
    python mix.py --recordings Bmr009 Bed013 --speakers 2 3 4 --window 600 1800
    python mix.py --recordings Bmr009 --speakers 2 --auto      # let it guess the count
    python mix.py --recordings Bmr009 --speakers 2 --embedding wespeaker_en_voxceleb_resnet34_LM.onnx

Reports the diarization error rate: miss + false alarm + confusion over the reference
speaker time, under the label mapping most favourable to the system. No forgiveness
collar, overlapping speech included — the strictest convention, and the one the pyannote
pipeline publishes its own numbers against.
"""

import argparse
import itertools
import os
import time
import wave
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import sherpa_onnx

HERE = Path(__file__).parent
# Data (models, corpus audio, transcripts) lives outside the repo; point HACKY_TONE_DATA
# at it. Shared with research/tone, which fetches the same corpus.
DATA = Path(os.environ.get("HACKY_TONE_DATA", HERE))
AUDIO = DATA / "icsi" / "audio"
TRANSCRIPTS = DATA / "icsi" / "transcripts"
MODELS = DATA / "models"
SEGMENTATION = MODELS / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"

STEP = 0.01  # seconds per scoring frame


def speakers_of(recording):
    """Speaker id -> channel, for the channels present on disk.

    `Participant` and `Channel` are the corpus schema's own element and attribute names.
    Not every speaker has a channel; some are listed without a headset on them.
    """
    root = ET.parse(TRANSCRIPTS / f"{recording}.mrt").getroot()
    return [
        (s.attrib["Name"], s.attrib["Channel"])
        for s in root.findall(".//Participant")
        if "Channel" in s.attrib
        and (AUDIO / f"{recording}_{s.attrib['Channel']}.wav").exists()
    ]


def turns_of(recording, who, lo, hi):
    """Every annotated turn for one speaker, clipped to the window and rebased on it."""
    root = ET.parse(TRANSCRIPTS / f"{recording}.mrt").getroot()
    out = []
    for segment in root.findall(".//Segment"):
        if segment.attrib.get("Participant") != who:
            continue
        start = float(segment.attrib["StartTime"])
        end = float(segment.attrib["EndTime"])
        if end > lo and start < hi:
            out.append((max(start, lo) - lo, min(end, hi) - lo))
    return out


def reference(recording, people, lo, hi):
    """Per frame, the set of speakers the corpus says were talking."""
    frames = int((hi - lo) / STEP)
    grid = [set() for _ in range(frames)]
    for index, who in enumerate(people):
        for start, end in turns_of(recording, who, lo, hi):
            for f in range(int(start / STEP), min(frames, int(end / STEP))):
                grid[f].add(index)
    return grid


def read_window(path, lo, hi):
    with wave.open(str(path)) as w:
        rate = w.getframerate()
        w.setpos(int(lo * rate))
        raw = w.readframes(int((hi - lo) * rate))
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0, rate


def gate(samples, rate, turns, ramp=0.02):
    """Silence everything a channel picked up outside its own speaker's turns."""
    mask = np.zeros(len(samples), dtype=np.float32)
    edge = max(1, int(ramp * rate))
    for start, end in turns:
        a, b = int(start * rate), min(int(end * rate), len(samples))
        if b <= a:
            continue
        mask[a:b] = 1.0
        # Ramped edges: a hard gate clicks, and a click is a transient the segmentation
        # model is entitled to call speech.
        head = min(edge, b - a)
        mask[a : a + head] = np.linspace(0, 1, head, dtype=np.float32)
        tail = max(a, b - head)
        mask[tail:b] = np.minimum(mask[tail:b], np.linspace(1, 0, b - tail, dtype=np.float32))
    return samples * mask


def mixture(recording, chosen, lo, hi, gated=True):
    tracks, rate = [], None
    for who, chan in chosen:
        samples, rate = read_window(AUDIO / f"{recording}_{chan}.wav", lo, hi)
        if gated:
            samples = gate(samples, rate, turns_of(recording, who, lo, hi))
        tracks.append(samples)
    width = min(len(t) for t in tracks)
    mixed = np.sum([t[:width] for t in tracks], axis=0)
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = mixed / peak  # sum first, scale once: the relative levels are the point
    return mixed, rate


def diarize(samples, rate, embedding, num_clusters, threshold, threads=8):
    config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(SEGMENTATION)
            ),
            num_threads=threads,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(MODELS / embedding), num_threads=threads
        ),
        clustering=sherpa_onnx.FastClusteringConfig(
            num_clusters=num_clusters, threshold=threshold
        ),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not config.validate():
        raise SystemExit("the diarization config was rejected; check the model paths")
    started = time.time()
    result = sherpa_onnx.OfflineSpeakerDiarization(config).process(samples)
    return result.sort_by_start_time(), time.time() - started


def hypothesis(segments, frames):
    grid = [set() for _ in range(frames)]
    for s in segments:
        for f in range(max(0, int(s.start / STEP)), min(frames, int(s.end / STEP))):
            grid[f].add(s.speaker)
    return grid


def score(ref, hyp, speakers, found):
    """Diarization error rate under the best mapping of found voices onto speakers.

    Per frame the error is max(|reference|, |hypothesis|) - matched, which splits into
    missed speaker time, invented speaker time, and time given to the wrong one.
    """
    # Cluster ids are whatever the clusterer returned, not 0..n-1, so they are looked up
    # rather than used as offsets.
    column = {name: i for i, name in enumerate(found)}
    counts = np.zeros((speakers, len(found)))
    for r, h in zip(ref, hyp):
        for a in r:
            for b in h:
                counts[a][column[b]] += 1

    def matched_under(mapping):
        return sum(
            len({mapping[a] for a in r if a in mapping} & h) for r, h in zip(ref, hyp)
        )

    if speakers <= 6 and len(found) <= 7:
        best = max(
            (
                matched_under({i: found[perm[i]] for i in range(speakers)})
                for perm in itertools.permutations(range(len(found)), speakers)
            ),
            default=0,
        )
    else:
        # Too many clusters to enumerate; greedy on the co-occurrence counts instead.
        taken, mapping = set(), {}
        for i in np.argsort(-counts.max(axis=1)):
            for j in np.argsort(-counts[i]):
                if found[j] not in taken:
                    mapping[int(i)] = found[j]
                    taken.add(found[j])
                    break
        best = matched_under(mapping)

    total = sum(len(r) for r in ref) or 1
    miss = sum(max(0, len(r) - len(h)) for r, h in zip(ref, hyp))
    invented = sum(max(0, len(h) - len(r)) for r, h in zip(ref, hyp))
    confusion = sum(min(len(r), len(h)) for r, h in zip(ref, hyp)) - best
    return {
        "der": (miss + invented + confusion) / total,
        "miss": miss / total,
        "false_alarm": invented / total,
        "confusion": confusion / total,
        "overlap": sum(len(r) - 1 for r in ref if len(r) > 1) / total,
        "reference_secs": total * STEP,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", nargs="+", default=["Bmr009", "Bed013", "Btr001"])
    ap.add_argument("--speakers", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--window", nargs=2, type=float, default=[600.0, 1800.0])
    ap.add_argument("--embedding", default="nemo_en_titanet_large.onnx")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--auto", action="store_true", help="also let it choose the count")
    ap.add_argument(
        "--room",
        action="store_true",
        help="skip gating and sum the raw headsets. Only meaningful with every speaker "
        "of the recording included; see the note at the top of this file.",
    )
    args = ap.parse_args()

    lo, hi = args.window
    print(
        f"# window {lo:.0f}-{hi:.0f}s ({(hi - lo) / 60:.0f} min), "
        f"embedding {Path(args.embedding).stem}, "
        f"{'raw headsets' if args.room else 'one gated stream per speaker'}"
    )
    print()
    print(
        f"{'recording':10} {'spk':>4} {'told':>5} {'found':>5} {'DER':>7} {'miss':>7} "
        f"{'FA':>7} {'conf':>7} {'ovlp':>6} {'ref s':>7} {'xRT':>5}"
    )

    for recording in args.recordings:
        available = speakers_of(recording)
        for n in args.speakers:
            if n > len(available):
                continue
            # The busiest speakers, not the first listed: a subset that barely speaks
            # measures how sparse the reference is rather than how good the system is.
            ranked = sorted(
                available,
                key=lambda c: sum(e - s for s, e in turns_of(recording, c[0], lo, hi)),
                reverse=True,
            )
            chosen = ranked[:n]
            mixed, rate = mixture(recording, chosen, lo, hi, gated=not args.room)
            frames = int((hi - lo) / STEP)
            ref = reference(recording, [who for who, _ in chosen], lo, hi)

            runs = [("=n", n, args.threshold)]
            if args.auto:
                runs.append(("auto", -1, 0.8))
            for label, clusters, threshold in runs:
                segments, elapsed = diarize(
                    mixed, rate, args.embedding, clusters, threshold
                )
                found = sorted({s.speaker for s in segments})
                result = score(ref, hypothesis(segments, frames), n, found)
                print(
                    f"{recording:10} {n:4d} {label:>5} {len(found):5d} "
                    f"{result['der']:6.1%} {result['miss']:6.1%} "
                    f"{result['false_alarm']:6.1%} {result['confusion']:6.1%} "
                    f"{result['overlap']:5.1%} {result['reference_secs']:7.0f} "
                    f"{(hi - lo) / elapsed:4.0f}x",
                    flush=True,
                )


if __name__ == "__main__":
    main()
