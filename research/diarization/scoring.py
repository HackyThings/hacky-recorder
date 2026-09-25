"""Does a better scoring rule help marked-voice matching, with the same embeddings?

marks.py scores a turn against an enrolled voice by plain cosine to the enrolment mean.
This tries the alternatives the literature offers for open-set matching, on the turn
embeddings marks.py already cached, so nothing is re-embedded:

    cosine    the baseline: cosine to the mean of the marked turns
    max       cosine to the nearest single marked turn instead of their mean
    snorm     symmetric score normalisation against a cohort of other people's turns
              (the turns of every speaker in the other recordings), so a score says how
              far above this voice's usual impostor scores a turn sits
    asnorm    the adaptive form: each side's cohort statistics come from its top tenth
    margin    cosine, but a turn is also rejected when the runner-up voice is within
              0.05 of the best (only when two or more voices are marked)

Every variant is evaluated on the same holdout cells as marks.py (one speaker of the mix
unmarked, 60 s marks for the others) and reported at two
operating points chosen the same way, plus at the thresholds where the unmarked speaker
is accepted about 3% and about 5% of the time, so the variants compare at equal risk.

Usage:
    python scoring.py                                   # TitaNet
    python scoring.py --embedding wespeaker_en_voxceleb_resnet293_LM.onnx
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from marks import bucket, busiest, embed_turns, enrol

RECORDINGS = ["Bmr009", "Bed013", "Btr001"]
SPEAKERS = [2, 3, 4]
MARGIN = 0.05
TOP_FRACTION = 0.1


def load(model_stem, recording, n, lo, hi):
    chosen = busiest(recording, lo, hi, n)
    # The cache must exist: marks.py wrote it. Passing no extractor makes that explicit.
    return [who for who, _ in chosen], embed_turns(None, model_stem, recording, chosen, lo, hi)


class Scorer:
    """Scores every (turn, voice) pair under one rule. Enrolment is a list of marked
    turn vectors per voice; `cohort` is a matrix of other people's turn vectors."""

    def __init__(self, rule, enrolled, cohort):
        self.rule = rule
        self.names = list(enrolled)
        self.marked = {name: np.stack(vecs) for name, vecs in enrolled.items()}
        self.means = np.stack([self._mean(vecs) for vecs in self.marked.values()])
        self.cohort = cohort
        if rule in ("snorm", "asnorm"):
            # Each voice against the cohort, once.
            scores = self.means @ cohort.T
            self.enrol_stats = [self._stats(row) for row in scores]

    @staticmethod
    def _mean(vecs):
        mean = vecs.mean(axis=0)
        return mean / np.linalg.norm(mean)

    def _stats(self, scores):
        if self.rule == "asnorm":
            k = max(5, int(len(scores) * TOP_FRACTION))
            scores = np.sort(scores)[-k:]
        return float(scores.mean()), float(scores.std() + 1e-6)

    def score(self, vec):
        """Returns (best name, best score, accept-veto) for one turn."""
        raw = self.means @ vec
        if self.rule == "max":
            raw = np.array([float((m @ vec).max()) for m in self.marked.values()])
        if self.rule in ("snorm", "asnorm"):
            mu_t, sd_t = self._stats(self.cohort @ vec)
            raw = np.array([
                0.5 * ((s - mu_e) / sd_e + (s - mu_t) / sd_t)
                for s, (mu_e, sd_e) in zip(raw, self.enrol_stats)
            ])
        order = np.argsort(-raw)
        best = int(order[0])
        veto = False
        if self.rule == "margin" and len(raw) > 1:
            veto = raw[best] - raw[int(order[1])] < MARGIN
        return self.names[best], float(raw[best]), veto


def enrol_vectors(turns, who, budget, skip=()):
    """The marked turns themselves (not their mean), so a scorer can choose."""
    vec, used, secs = enrol(turns, who, budget, skip)
    return [turns[i].vec for i in used], used


def run_cells(rule, model_stem, lo, hi):
    """Every (who, nearest, score, veto, secs, cell) row across the holdout and all-marked cells."""
    data = {(r, n): load(model_stem, r, n, lo, hi) for r in RECORDINGS for n in SPEAKERS}
    rows = []
    for (recording, n), (names, turns) in data.items():
        # Cohort: every turn of every speaker in the other recordings who is not one of
        # this mix's speakers. Two recordings share a speaker, and a cohort that contains
        # the voice being enrolled would make it look ordinary.
        cohort = np.stack([
            t.vec
            for (other, m), (_, other_turns) in data.items()
            if other != recording and m == 4
            for t in other_turns
            if t.who not in names
        ])

        def cell(enrolled_names, tag):
            enrolled, skip = {}, set()
            for who in enrolled_names:
                vecs, used = enrol_vectors(turns, who, 60)
                if vecs:
                    enrolled[who] = vecs
                    skip.update(used)
            scorer = Scorer(rule, enrolled, cohort)
            for i, t in enumerate(turns):
                if i in skip:
                    continue
                nearest, score, veto = scorer.score(t.vec)
                rows.append((t.who, nearest, score, veto, t.secs, tag, t.who in enrolled, n))

        cell(names, "same")
        for stranger in names:
            cell([w for w in names if w != stranger], "holdout")
    return rows


def tally(rows, threshold, tag):
    acc = defaultdict(float)
    for who, nearest, score, veto, secs, cell, enrolled, n in rows:
        if cell != tag:
            continue
        accepted = score >= threshold and not veto
        if enrolled:
            k = "correct" if accepted and nearest == who else "wrong" if accepted else "rejected"
        else:
            k = "fa" if accepted else "ok"
        acc[k] += 1
        acc[k + "_s"] += secs
        acc[k + "_" + bucket(secs)] += 1
    return acc


def pct(a, b):
    return f"{a / b:6.1%}" if b else "     -"


def describe(acc):
    e = acc["correct"] + acc["wrong"] + acc["rejected"]
    s = acc["fa"] + acc["ok"]
    es = acc["correct_s"] + acc["wrong_s"] + acc["rejected_s"]
    ss = acc["fa_s"] + acc["ok_s"]
    by_len = []
    for b in ("1-2s", "2-5s", "5s+"):
        eb = sum(acc[k + "_" + b] for k in ("correct", "wrong", "rejected"))
        by_len.append(f"{pct(acc['correct_' + b], eb)}/{pct(acc['wrong_' + b], eb).strip():>5}")
    return (
        f"{pct(acc['correct'], e)} {pct(acc['wrong'], e)} {pct(acc['rejected'], e)} "
        f"{pct(acc['fa'], s)}   {pct(acc['correct_s'], es)} {pct(acc['fa_s'], ss)}   "
        + "  ".join(by_len)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding", default="nemo_en_titanet_large.onnx")
    ap.add_argument("--window", nargs=2, type=float, default=[600.0, 1800.0])
    ap.add_argument("--rules", nargs="+", default=["cosine", "max", "margin", "snorm", "asnorm"])
    args = ap.parse_args()
    lo, hi = args.window
    model_stem = Path(args.embedding).stem
    print(f"# scoring.py: {model_stem}, holdout cells pooled over {RECORDINGS} x {SPEAKERS} speakers")
    print(
        f"{'rule':7} {'point':14} {'thr':>6} {'right':>6} {'wrong':>6} {'unsure':>6} {'FA':>6}"
        f"   {'right s':>6} {'FA s':>6}   {'1-2s right/wrong':16}  {'2-5s':13}  {'5s+':13}"
    )

    for rule in args.rules:
        rows = run_cells(rule, model_stem, lo, hi)
        scores = np.array([r[2] for r in rows])
        thresholds = np.quantile(scores, np.linspace(0.02, 0.995, 80))

        def rates(thr):
            acc = tally(rows, thr, "holdout")
            e = acc["correct"] + acc["wrong"] + acc["rejected"]
            s = acc["fa"] + acc["ok"]
            return acc["correct"] / e, acc["wrong"] / e, acc["fa"] / s

        table = [(thr, *rates(thr)) for thr in thresholds]
        lenient = max(table, key=lambda t: t[1] - t[2] - t[3])
        strict = next((t for t in table if t[2] <= 0.01 and t[3] <= 0.01), table[-1])
        at3 = min(table, key=lambda t: abs(t[3] - 0.03))
        at5 = min(table, key=lambda t: abs(t[3] - 0.05))
        for label, (thr, *_) in (("lenient", lenient), ("FA about 5%", at5), ("FA about 3%", at3), ("strict", strict)):
            print(f"{rule:7} {label:14} {thr:6.2f} {describe(tally(rows, thr, 'holdout'))}")
        print()


if __name__ == "__main__":
    main()
