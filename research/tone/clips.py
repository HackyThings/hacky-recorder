"""Cut a short WAV around every candidate laugh so labelling is listening, not scrubbing.

Usage:
    python clips.py <stem> [--threshold 0.1] [--pad 2.0]

Takes the union of every model's CSV for the session (out/<stem>.<model>.csv), keeps
each window whose laugh_max reaches the threshold in ANY model, merges neighbours,
and writes out/clips/<stem>/<track>_<mm-ss>_<peak>.wav plus an index
out/<stem>.clips.md with the transcript context and an empty label column.
"""

import argparse
import csv
import glob
import os
import wave
from collections import defaultdict

import numpy as np

import report

HERE = os.path.dirname(os.path.abspath(__file__))
# Data (models, corpus audio, outputs) lives outside the repo; point HACKY_TONE_DATA
# at it. Model weights, recordings and outputs must never be committed.
DATA = os.environ.get("HACKY_TONE_DATA", HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--pad", type=float, default=2.0, help="seconds of context either side")
    a = ap.parse_args()

    name = os.path.basename(a.stem)
    csvs = sorted(glob.glob(os.path.join(DATA, "out", f"{name}.*.csv")))
    if not csvs:
        raise SystemExit("no CSVs for this session; run tag.py first")
    # zipformer (2 s windows) first, then its variants, then other models
    order = lambda p: (not os.path.basename(p).endswith(".zipformer.csv"), os.path.basename(p))
    csvs = sorted(csvs, key=order)
    models = [os.path.basename(p).split(".")[-2] for p in csvs]

    # per track: list of (start, end, {model: score})
    cand = defaultdict(lambda: defaultdict(dict))  # track -> start -> model -> score
    ends = {}
    for p, m in zip(csvs, models):
        for r in csv.DictReader(open(p, newline="")):
            s = float(r["laugh_max"])
            key = (r["track"], float(r["start"]))
            ends[key] = float(r["end"])
            cand[r["track"]][float(r["start"])][m] = s

    segs = report.load_transcript(a.stem)
    outdir = os.path.join(DATA, "out", "clips", name)
    os.makedirs(outdir, exist_ok=True)

    rows = []
    for track, per_start in cand.items():
        starts = sorted(st for st, ms in per_start.items() if max(ms.values()) >= a.threshold)
        # merge windows within 1.5 s of each other into one episode
        groups = []
        for st in starts:
            if groups and st - groups[-1][-1] <= 1.5:
                groups[-1].append(st)
            else:
                groups.append([st])
        wav_path = f"{a.stem}_{track}.wav"
        with wave.open(wav_path, "rb") as w:
            rate = w.getframerate()
            width = w.getsampwidth()
            raw = w.readframes(w.getnframes())
        assert width == 2
        pcm = np.frombuffer(raw, dtype="<i2")
        for g in groups:
            ep_start, ep_end = g[0], ends[(track, g[-1])]
            scores = {m: max(per_start[st].get(m, 0.0) for st in g) for m in models}
            peak = max(scores.values())
            c0 = max(0.0, ep_start - a.pad)
            c1 = min(len(pcm) / rate, ep_end + a.pad)
            fn = f"{track}_{report.hms(ep_start).replace(':', '-')}_{peak:.2f}.wav"
            with wave.open(os.path.join(outdir, fn), "wb") as o:
                o.setnchannels(1)
                o.setsampwidth(2)
                o.setframerate(rate)
                o.writeframes(pcm[int(c0 * rate) : int(c1 * rate)].tobytes())
            own = report.clip(report.own_text(segs, track, ep_start, ep_end)) if segs else ""
            r = report.reaction_to(segs, track, ep_start, 3.0) if segs else None
            rx = f"**{r['speaker']}** {report.hms(r['start'])}: {report.clip(r['text'])}" if r else ""
            rows.append((ep_start, track, fn, scores, own, rx))

    rows.sort()
    hdr = " | ".join(models)
    md = [
        f"# Candidate laughs · {name} · any model ≥ {a.threshold}",
        "",
        f"Clips are in `out/clips/{name}/`, each {a.pad:.0f} s of context either side of the window.",
        "Label: `joke` · `social` · `no` · `?`. Then add anything missed at the bottom.",
        "",
        f"| # | time | track | clip | {hdr} | same track was saying | reaction to (other track) | label |",
        "|--:|-----:|:------|:-----|" + "---:|" * len(models) + ":---|:---|:---|",
    ]
    for i, (st, track, fn, scores, own, rx) in enumerate(rows, 1):
        sc = " | ".join(f"{scores[m]:.2f}" for m in models)
        md.append(f"| {i} | {report.hms(st)} | {track} | `{fn}` | {sc} | {own} | {rx} |  |")
    md += ["", "## Missed", "", "| time | track | note |", "|-----:|:------|:-----|", "|  |  |  |", ""]
    idx = os.path.join(DATA, "out", f"{name}.clips.md")
    with open(idx, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"{len(rows)} clips -> {outdir}\nindex -> {idx}")


if __name__ == "__main__":
    main()
