"""Can voices marked by hand on a shared track label the rest of it?

A shared track cannot be clustered into voices (mix.py measured why), but whoever owns the
recording can read the transcript and mark a stretch as a named voice. This measures what
that buys: enrol each speaker from a few marked turns, embed every other turn on the mixed
track whole, and give it the nearest enrolled voice when the similarity clears a
threshold. A speaker who was never marked has to come back as nobody, so one is held out
in turn and every label given to them is a false accept.

Marks and matches are both cut from the mixed track, not from the clean channel: that is
the audio the owner would be marking, overlap and all. A turn is the corpus annotator's
segments for one speaker joined across short pauses, which is about what a transcript
segment on a shared track looks like.

Cells:
    same     enrol from the first turns of the window, match the rest, every speaker marked
    holdout  the same, with one speaker left unmarked (each in turn)
    dirty    a 60 s enrolment with a fifth of it belonging to another speaker
    cross    enrol in one recording, match in another made on a different day

Usage:
    python marks.py                                            # every cell, TitaNet
    python marks.py --embedding wespeaker_en_voxceleb_resnet34_LM.onnx
    python marks.py --cells same holdout --recordings Bmr009 --speakers 2
"""

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
import sherpa_onnx

from mix import AUDIO, MODELS, mixture, speakers_of, turns_of

HERE = Path(__file__).parent
OUT = HERE / "out"

# A turn shorter than this is not attempted: the design says so, and there is too little
# voice in it to say anything.
MIN_MATCH_SECS = 1.0
# The owner marks a turn worth marking, not a backchannel.
MIN_MARK_SECS = 2.0
# TitaNet has a fixed maximum input length; long turns are embedded in slices and the
# slices averaged, weighted by length. The same is done for every model so they compare.
SLICE_SECS = 15.0
THRESHOLDS = [round(t, 2) for t in np.arange(0.20, 0.851, 0.05)]
BUDGETS = [10, 30, 60]
DIRTY_FRACTION = 0.2
# The corpus annotator cuts at every pause, so most of its segments run one to two
# seconds. A transcript segment on a shared track runs longer, so same-speaker segments
# separated by less than this are joined into one turn before anything is embedded.
MERGE_GAP_SECS = 0.5

# The speakers who appear in both of these recordings, made on different days.
CROSS = {
    ("Bmr009", "Bmr031"): ["fe008", "fe016", "me011", "me013"],
}


class Turn(NamedTuple):
    who: str
    start: float
    end: float
    vec: np.ndarray

    @property
    def secs(self):
        return self.end - self.start


def merged_turns(recording, who, lo, hi, gap=MERGE_GAP_SECS):
    """The annotator's segments for one speaker, joined across gaps shorter than `gap`."""
    out = []
    for start, end in sorted(turns_of(recording, who, lo, hi)):
        if out and start - out[-1][1] < gap:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def embed_span(extractor, samples, rate, start, end):
    vectors, weights = [], []
    at = start
    while at < end:
        stop = min(at + SLICE_SECS, end)
        chunk = samples[int(at * rate) : int(stop * rate)]
        at = stop
        if len(chunk) < rate:
            continue
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate=rate, waveform=chunk)
        stream.input_finished()
        vectors.append(np.array(extractor.compute(stream)))
        weights.append(len(chunk) / rate)
    if not vectors:
        return None
    mean = np.average(vectors, axis=0, weights=weights)
    return mean / np.linalg.norm(mean)


def embed_turns(extractor, model_stem, recording, chosen, lo, hi):
    """Every turn of every chosen speaker, embedded from the mixed track. Cached."""
    OUT.mkdir(exist_ok=True)
    key = f"{recording}_{lo:.0f}-{hi:.0f}_{'+'.join(who for who, _ in chosen)}_g{MERGE_GAP_SECS}_{model_stem}"
    cache = OUT / f"turns_{key}.npz"
    if cache.exists():
        data = np.load(cache)
        return [
            Turn(str(who), float(start), float(end), vec)
            for who, start, end, vec in zip(data["who"], data["start"], data["end"], data["vec"])
        ]

    mixed, rate = mixture(recording, chosen, lo, hi)
    turns = []
    started = time.time()
    for who, _ in chosen:
        for start, end in merged_turns(recording, who, lo, hi):
            if end - start < MIN_MATCH_SECS:
                continue
            vec = embed_span(extractor, mixed, rate, start, end)
            if vec is not None:
                turns.append(Turn(who, start, end, vec))
    turns.sort(key=lambda t: t.start)
    print(
        f"  embedded {len(turns)} turns of {recording} "
        f"({sum(t.secs for t in turns):.0f} s) in {time.time() - started:.0f} s",
        flush=True,
    )
    np.savez(
        cache,
        who=np.array([t.who for t in turns]),
        start=np.array([t.start for t in turns]),
        end=np.array([t.end for t in turns]),
        vec=np.stack([t.vec for t in turns]),
    )
    return turns


def enrol(turns, who, budget, skip=()):
    """The first turns of `who` worth marking, until the budget is met.

    Returns the enrolment vector, the indices of the turns it used, and the seconds of
    audio behind it. Whole turns, as an owner would mark them, so the budget is met or
    exceeded rather than cut exactly.
    """
    used, vecs, weights = [], [], []
    for i, t in enumerate(turns):
        if t.who != who or i in skip or t.secs < MIN_MARK_SECS:
            continue
        used.append(i)
        vecs.append(t.vec)
        weights.append(t.secs)
        if sum(weights) >= budget:
            break
    if not vecs:
        return None, [], 0.0
    mean = np.average(vecs, axis=0, weights=weights)
    return mean / np.linalg.norm(mean), used, sum(weights)


def combine(parts):
    """Several enrolments into one, weighted by how much audio each had."""
    vecs = [vec for vec, _, secs in parts if vec is not None]
    weights = [secs for vec, _, secs in parts if vec is not None]
    if not vecs:
        return None
    mean = np.average(vecs, axis=0, weights=weights)
    return mean / np.linalg.norm(mean)


def match(turns, enrolled, skip):
    """Every turn not in `skip` against every enrolled voice: (who, nearest, score, secs)."""
    names = list(enrolled)
    matrix = np.stack([enrolled[name] for name in names])
    rows = []
    for i, t in enumerate(turns):
        if i in skip:
            continue
        scores = matrix @ t.vec
        j = int(np.argmax(scores))
        rows.append((t.who, names[j], float(scores[j]), t.secs))
    return rows


def tally(rows, enrolled_names, threshold):
    """Counts and seconds by outcome at one threshold.

    Enrolled speakers' turns: correct, wrong (another enrolled name), rejected.
    Strangers' turns: accepted (a false accept), rejected.
    """
    n = defaultdict(float)
    for who, nearest, score, secs in rows:
        accepted = score >= threshold
        if who in enrolled_names:
            outcome = "correct" if accepted and nearest == who else "wrong" if accepted else "rejected"
        else:
            outcome = "fa" if accepted else "ok"
        n[outcome] += 1
        n[outcome + "_s"] += secs
    return n


def bucket(secs):
    return "1-2s" if secs < 2 else "2-5s" if secs < 5 else "5s+"


class Results:
    def __init__(self, model_stem):
        self.model = model_stem
        self.records = []

    def add(self, cell, recording, n, budget, holdout, rows, enrolled_names, tag=""):
        for threshold in THRESHOLDS:
            t = tally(rows, enrolled_names, threshold)
            self.records.append(
                {
                    "model": self.model,
                    "cell": cell,
                    "recording": recording,
                    "speakers": n,
                    "enrolled": len(enrolled_names),
                    "budget": budget,
                    "holdout": holdout or "",
                    "tag": tag,
                    "threshold": threshold,
                    **{k: t[k] for k in ("correct", "wrong", "rejected", "fa", "ok")},
                    **{k + "_s": t[k + "_s"] for k in ("correct", "wrong", "rejected", "fa", "ok")},
                }
            )
        # Per-length detail, at every threshold, for the pooled length table.
        for threshold in THRESHOLDS:
            by = defaultdict(lambda: defaultdict(float))
            for who, nearest, score, secs in rows:
                by[bucket(secs)][
                    ("correct" if nearest == who else "wrong") if who in enrolled_names else "fa"
                ] += 1 if score >= threshold else 0
                by[bucket(secs)]["n_enrolled" if who in enrolled_names else "n_stranger"] += 1
            for b, counts in by.items():
                self.records.append(
                    {
                        "model": self.model,
                        "cell": cell + ":len",
                        "recording": recording,
                        "speakers": n,
                        "enrolled": len(enrolled_names),
                        "budget": budget,
                        "holdout": holdout or "",
                        "tag": b,
                        "threshold": threshold,
                        "correct": counts["correct"],
                        "wrong": counts["wrong"],
                        "rejected": counts["n_enrolled"] - counts["correct"] - counts["wrong"],
                        "fa": counts["fa"],
                        "ok": counts["n_stranger"] - counts["fa"],
                        "correct_s": 0, "wrong_s": 0, "rejected_s": 0, "fa_s": 0, "ok_s": 0,
                    }
                )

    def pooled(self, where, threshold):
        acc = defaultdict(float)
        for r in self.records:
            if r["threshold"] == threshold and where(r):
                for k in ("correct", "wrong", "rejected", "fa", "ok"):
                    acc[k] += r[k]
                    acc[k + "_s"] += r[k + "_s"]
        return acc

    def write(self, path):
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.records[0]))
            writer.writeheader()
            writer.writerows(self.records)


def pct(part, whole):
    return f"{part / whole:6.1%}" if whole else "     -"


def line(acc):
    e = acc["correct"] + acc["wrong"] + acc["rejected"]
    s = acc["fa"] + acc["ok"]
    es = acc["correct_s"] + acc["wrong_s"] + acc["rejected_s"]
    ss = acc["fa_s"] + acc["ok_s"]
    return (
        f"{int(e):5d} {pct(acc['correct'], e)} {pct(acc['wrong'], e)} {pct(acc['rejected'], e)} "
        f"{int(s):5d} {pct(acc['fa'], s)}   {pct(acc['correct_s'], es)} {pct(acc['fa_s'], ss)}"
    )


HEADER = (
    f"{'':34} {'turns':>5} {'right':>6} {'wrong':>6} {'unsure':>6} "
    f"{'strgr':>5} {'FA':>6}   {'right s':>6} {'FA s':>6}"
)


def busiest(recording, lo, hi, n, among=None):
    available = among if among is not None else speakers_of(recording)
    return sorted(
        available,
        key=lambda c: sum(e - s for s, e in turns_of(recording, c[0], lo, hi)),
        reverse=True,
    )[:n]


def run_same_and_holdout(results, extractor, model_stem, recording, n, lo, hi, cells):
    chosen = busiest(recording, lo, hi, n)
    names = [who for who, _ in chosen]
    turns = embed_turns(extractor, model_stem, recording, chosen, lo, hi)

    if "same" in cells:
        for budget in BUDGETS:
            enrolled, skip = {}, set()
            for who in names:
                vec, used, _ = enrol(turns, who, budget)
                if vec is not None:
                    enrolled[who] = vec
                    skip.update(used)
            results.add("same", recording, n, budget, None, match(turns, enrolled, skip), list(enrolled))

    if "holdout" in cells and n >= 2:
        for stranger in names:
            enrolled, skip = {}, set()
            for who in names:
                if who == stranger:
                    continue
                vec, used, _ = enrol(turns, who, 60)
                if vec is not None:
                    enrolled[who] = vec
                    skip.update(used)
            results.add("holdout", recording, n, 60, stranger, match(turns, enrolled, skip), list(enrolled))

    if "dirty" in cells and n >= 2:
        enrolled, skip = {}, set()
        for who in names:
            other = next(o for o in names if o != who)
            own = enrol(turns, who, 60 * (1 - DIRTY_FRACTION))
            spill = enrol(turns, other, 60 * DIRTY_FRACTION, skip=set(own[1]))
            vec = combine([own, spill])
            if vec is not None:
                enrolled[who] = vec
                skip.update(own[1])
                skip.update(spill[1])
        results.add("dirty", recording, n, 60, None, match(turns, enrolled, skip), list(enrolled))


def run_cross(results, extractor, model_stem, lo, hi):
    for (a, b), shared in CROSS.items():
        for source, target in ((a, b), (b, a)):
            channels = {rec: dict(speakers_of(rec)) for rec in (source, target)}
            source_chosen = [(who, channels[source][who]) for who in shared]
            # The target track carries the shared speakers and one stranger: the busiest
            # speaker of the target recording who was not in the source one.
            others = [(who, chan) for who, chan in channels[target].items() if who not in shared]
            stranger = busiest(target, lo, hi, 1, among=others)
            target_chosen = [(who, channels[target][who]) for who in shared] + stranger

            source_turns = embed_turns(extractor, model_stem, source, source_chosen, lo, hi)
            target_turns = embed_turns(extractor, model_stem, target, target_chosen, lo, hi)

            enrolled = {}
            for who in shared:
                vec, _, secs = enrol(source_turns, who, 60)
                if vec is not None:
                    enrolled[who] = vec
            rows = match(target_turns, enrolled, set())
            results.add("cross", f"{source}>{target}", len(target_chosen), 60, stranger[0][0], rows, list(enrolled))
            # Per speaker, so a speaker with little to match on is visible.
            for who in shared:
                results.add(
                    "cross:who", f"{source}>{target}", len(target_chosen), 60, stranger[0][0],
                    [r for r in rows if r[0] == who], list(enrolled), tag=who,
                )

            # The same target turns, enrolled from the target itself, for a same-day
            # comparison on identical material.
            enrolled, skip = {}, set()
            for who in shared:
                vec, used, _ = enrol(target_turns, who, 60)
                if vec is not None:
                    enrolled[who] = vec
                    skip.update(used)
            results.add("cross:sameday", f"{source}>{target}", len(target_chosen), 60, stranger[0][0],
                        match(target_turns, enrolled, skip), list(enrolled))


def report(results, recordings, speakers, cells):
    R = results

    # Choose the operating threshold from the holdout cells: the one that labels the most
    # enrolled turns correctly net of every wrong label, whether a confusion or a stranger.
    def net(threshold):
        acc = R.pooled(lambda r: r["cell"] == "holdout", threshold)
        e = acc["correct"] + acc["wrong"] + acc["rejected"]
        s = acc["fa"] + acc["ok"]
        if not e or not s:
            return -1
        return acc["correct"] / e - acc["wrong"] / e - acc["fa"] / s

    print("\n## Threshold sweep, one speaker held out, 60 s enrolment, pooled")
    print("   (right/wrong/unsure are the marked speakers' turns; FA is the unmarked one's)")
    print(HEADER)
    chosen = THRESHOLDS[0]
    for threshold in THRESHOLDS:
        acc = R.pooled(lambda r: r["cell"] == "holdout", threshold)
        mark = " <" if net(threshold) > net(chosen) else ""
        if net(threshold) > net(chosen):
            chosen = threshold
        print(f"  threshold {threshold:.2f}{'':21} {line(acc)}{mark}")
    lenient = chosen

    def rates(threshold):
        acc = R.pooled(lambda r: r["cell"] == "holdout", threshold)
        e = acc["correct"] + acc["wrong"] + acc["rejected"]
        st = acc["fa"] + acc["ok"]
        return (acc["wrong"] / e if e else 0), (acc["fa"] / st if st else 0)

    strict = next((t for t in THRESHOLDS if all(x <= 0.01 for x in rates(t))), THRESHOLDS[-1])
    print(
        f"\n  lenient operating point {lenient:.2f} (most right labels net of wrong ones); "
        f"strict {strict:.2f} (first with wrong and FA both at or under 1%)"
    )
    points = [lenient, strict] if strict != lenient else [lenient]

    if "holdout" in cells:
        print(f"\n## False accepts on the unmarked speaker, by how many voices were marked")
        print(HEADER)
        for enrolled_count in sorted({r["enrolled"] for r in R.records if r["cell"] == "holdout"}):
            for t in points:
                acc = R.pooled(lambda r: r["cell"] == "holdout" and r["enrolled"] == enrolled_count, t)
                print(f"  {enrolled_count} marked, threshold {t:.2f}{'':13} {line(acc)}")

    if "same" in cells:
        for thr in points:
            print(f"\n## Every speaker marked, by enrolment length, threshold {thr:.2f}")
            print(HEADER)
            for recording in recordings:
                for n in speakers:
                    for budget in BUDGETS:
                        acc = R.pooled(
                            lambda r: r["cell"] == "same" and r["recording"] == recording
                            and r["speakers"] == n and r["budget"] == budget, thr)
                        if acc["correct"] + acc["wrong"] + acc["rejected"]:
                            print(f"  {recording:8} {n} speakers, {budget:2d} s marked{'':7} {line(acc)}")
            print()
            for budget in BUDGETS:
                acc = R.pooled(lambda r: r["cell"] == "same" and r["budget"] == budget, thr)
                print(f"  pooled, {budget:2d} s marked{'':20} {line(acc)}")

    if "dirty" in cells:
        for thr in points:
            print(f"\n## A fifth of the 60 s enrolment belongs to someone else, threshold {thr:.2f}")
            print(HEADER)
            for recording in recordings:
                for n in speakers:
                    clean = R.pooled(lambda r: r["cell"] == "same" and r["recording"] == recording
                                     and r["speakers"] == n and r["budget"] == 60, thr)
                    dirty = R.pooled(lambda r: r["cell"] == "dirty" and r["recording"] == recording
                                     and r["speakers"] == n, thr)
                    if dirty["correct"] + dirty["wrong"] + dirty["rejected"]:
                        print(f"  {recording:8} {n} speakers, clean{'':13} {line(clean)}")
                        print(f"  {recording:8} {n} speakers, dirty{'':13} {line(dirty)}")
            clean = R.pooled(lambda r: r["cell"] == "same" and r["budget"] == 60, thr)
            dirty = R.pooled(lambda r: r["cell"] == "dirty", thr)
            print(f"  pooled, clean{'':21} {line(clean)}")
            print(f"  pooled, dirty{'':21} {line(dirty)}")

    if "cross" in cells:
        for thr in points:
            print(f"\n## Marked in one recording, matched in another day's, threshold {thr:.2f}")
            print(HEADER)
            for key in sorted({r["recording"] for r in R.records if r["cell"] == "cross"}):
                stranger = next(r["holdout"] for r in R.records if r["cell"] == "cross" and r["recording"] == key)
                acc = R.pooled(lambda r: r["cell"] == "cross" and r["recording"] == key, thr)
                print(f"  {key:14} different day, stranger {stranger:6} {line(acc)}")
                acc = R.pooled(lambda r: r["cell"] == "cross:sameday" and r["recording"] == key, thr)
                print(f"  {key:14} same day, for comparison       {line(acc)}")
                for who in sorted({r["tag"] for r in R.records if r["cell"] == "cross:who" and r["recording"] == key}):
                    acc = R.pooled(lambda r: r["cell"] == "cross:who" and r["recording"] == key and r["tag"] == who, thr)
                    print(f"    {who:12} different day{'':17} {line(acc)}")

    for thr in points:
        print(f"\n## By turn length, every speaker marked with 60 s, threshold {thr:.2f} (turn counts)")
        print(f"{'':34} {'turns':>5} {'right':>6} {'wrong':>6} {'unsure':>6} {'strgr':>5} {'FA':>6}")
        for b in ("1-2s", "2-5s", "5s+"):
            acc = R.pooled(lambda r: r["cell"] == "same:len" and r["budget"] == 60 and r["tag"] == b, thr)
            fa = R.pooled(lambda r: r["cell"] == "holdout:len" and r["tag"] == b, thr)
            e = acc["correct"] + acc["wrong"] + acc["rejected"]
            st = fa["fa"] + fa["ok"]
            print(f"  turns of {b:5}{'':22} {int(e):5d} {pct(acc['correct'], e)} {pct(acc['wrong'], e)} "
                  f"{pct(acc['rejected'], e)} {int(st):5d} {pct(fa['fa'], st)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recordings", nargs="+", default=["Bmr009", "Bed013", "Btr001"])
    ap.add_argument("--speakers", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--window", nargs=2, type=float, default=[600.0, 1800.0])
    ap.add_argument("--embedding", default="nemo_en_titanet_large.onnx")
    ap.add_argument("--cells", nargs="+", default=["same", "holdout", "dirty", "cross"])
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    lo, hi = args.window
    model_stem = Path(args.embedding).stem
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(
        sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(MODELS / args.embedding), num_threads=args.threads
        )
    )
    print(f"# marks.py: window {lo:.0f}-{hi:.0f}s, embedding {model_stem}, cells {' '.join(args.cells)}")

    results = Results(model_stem)
    for recording in args.recordings:
        for n in args.speakers:
            if n > len(speakers_of(recording)):
                continue
            run_same_and_holdout(results, extractor, model_stem, recording, n, lo, hi, args.cells)
    if "cross" in args.cells:
        run_cross(results, extractor, model_stem, lo, hi)

    OUT.mkdir(exist_ok=True)
    results.write(OUT / f"marks_{model_stem}.csv")
    report(results, args.recordings, args.speakers, args.cells)


if __name__ == "__main__":
    main()
