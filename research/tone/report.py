"""Turn per-window laughter scores into episodes, line them up with the transcript,
and write a sheet to label by hand.

Usage:
    python report.py <stem> [--model zipformer|ced] [--threshold 0.3] [--lookback 3.0]

<stem> is the session stem including its directory, e.g.
    <recordings>/<session-stem>

Reads  out/<stem>.<model>.csv            (from tag.py)
       <stem>.json or <stem>.md          (the transcript, JSON preferred)
Writes out/<stem>.<model>.episodes.md    the labelling sheet
       out/<stem>.<model>.summary.txt    episode counts at several thresholds

An episode is a run of consecutive windows on one track whose laugh_max is at or
above the threshold. For each one the sheet shows what that track was saying at the
time (the speaker laughing at their own line) and the most recent line on any OTHER
track that ended within --lookback seconds before the laugh (a reaction). The label
column is yours to fill in.
"""

import argparse
import csv
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
# Data (models, corpus audio, outputs) lives outside the repo; point HACKY_TONE_DATA
# at it. Model weights, recordings and outputs must never be committed.
DATA = os.environ.get("HACKY_TONE_DATA", HERE)
CLASS_COLS = ["laughter", "giggle", "snicker", "belly_laugh", "chuckle"]


def hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def load_windows(path):
    by_track = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_track[row["track"]].append(
                {
                    "start": float(row["start"]),
                    "end": float(row["end"]),
                    "speech": float(row["speech"]),
                    "laugh": float(row["laugh_max"]),
                    "cls": max(CLASS_COLS, key=lambda c: float(row[c])),
                }
            )
    for t in by_track:
        by_track[t].sort(key=lambda w: w["start"])
    return by_track


def episodes(windows, thr):
    out = []
    cur = None
    for w in windows:
        if w["laugh"] >= thr:
            if cur and w["start"] <= cur["end"]:
                cur["end"] = w["end"]
                if w["laugh"] > cur["peak"]:
                    cur["peak"], cur["cls"], cur["peak_at"] = w["laugh"], w["cls"], w["start"]
                cur["speech"] = max(cur["speech"], w["speech"])
            else:
                if cur:
                    out.append(cur)
                cur = dict(start=w["start"], end=w["end"], peak=w["laugh"], cls=w["cls"], peak_at=w["start"], speech=w["speech"])
        elif cur:
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    return out


def load_transcript(stem):
    """Returns a list of {speaker, start, end, text}. JSON if present, else the markdown."""
    jp, mp = stem + ".json", stem + ".md"
    if os.path.exists(jp):
        with open(jp, encoding="utf-8") as f:
            doc = json.load(f)
        # A recorder build with the tone pass writes an object with a legend and a
        # \"segments\" list; every older build wrote the bare list. Entries that carry an
        # \"event\" rather than \"text\" are things heard, not said, and are not transcript
        # lines for these scripts.
        segs = doc["segments"] if isinstance(doc, dict) else doc
        segs = [s for s in segs if "text" in s]
        return [
            {"speaker": s["speaker"], "start": float(s["start_secs"]), "end": float(s["end_secs"]), "text": s["text"].strip()}
            for s in segs
        ]
    if not os.path.exists(mp):
        return []
    # **Name** [hh:mm:ss] or [mm:ss], then the text on following lines until a blank line
    head = re.compile(r"^\*\*(.+?)\*\*\s+\[(\d+):(\d+)(?::(\d+))?\]\s*$")
    segs, cur = [], None
    with open(mp, encoding="utf-8") as f:
        for line in f:
            m = head.match(line.strip())
            if m:
                if cur:
                    segs.append(cur)
                h, mi, s = m.group(2), m.group(3), m.group(4)
                t = (int(h) * 3600 + int(mi) * 60 + int(s)) if s is not None else (int(h) * 60 + int(mi))
                cur = {"speaker": m.group(1), "start": float(t), "end": None, "text": ""}
            # \"*Track A laughs [00:00:13] (0.73)*\" is an event the tone pass wrote,
            # not a line anyone said. Without this it would be appended to whichever
            # speaker came before it.
            elif line.strip().startswith("*") and line.strip().endswith("*") and not line.strip().startswith("**"):
                continue
            elif cur is not None and line.strip():
                cur["text"] = (cur["text"] + " " + line.strip()).strip()
    if cur:
        segs.append(cur)
    # markdown carries no end times: estimate from word count, capped at the next segment
    segs.sort(key=lambda s: s["start"])
    for i, s in enumerate(segs):
        est = s["start"] + max(1.0, 0.4 * len(s["text"].split()))
        nxt = segs[i + 1]["start"] if i + 1 < len(segs) else est
        s["end"] = min(est, max(nxt, s["start"] + 1.0))
    return segs


def own_text(segs, track, a, b):
    hits = [s for s in segs if s["speaker"] == track and s["start"] < b and s["end"] > a]
    return " / ".join(s["text"] for s in hits)


def reaction_to(segs, track, start, lookback):
    """Most recent line on another track that ended within lookback s before the laugh (or overlaps it)."""
    cands = [s for s in segs if s["speaker"] != track and s["end"] >= start - lookback and s["start"] <= start + 0.5]
    if not cands:
        return None
    return max(cands, key=lambda s: s["end"])


def clip(text, n=110):
    return text if len(text) <= n else text[: n - 1] + "…"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem")
    ap.add_argument("--model", choices=["zipformer", "ced"], default="zipformer")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--lookback", type=float, default=3.0)
    a = ap.parse_args()

    name = os.path.basename(a.stem)
    csv_path = os.path.join(DATA, "out", f"{name}.{a.model}.csv")
    windows = load_windows(csv_path)
    segs = load_transcript(a.stem)
    minutes = max(w[-1]["end"] for w in windows.values()) / 60.0

    # summary at several thresholds
    lines = [f"{name} - {a.model} - {minutes:.1f} min per track", ""]
    lines.append("threshold  " + "  ".join(f"{t:>14}" for t in windows))
    for thr in (0.2, 0.3, 0.5, 0.7, 0.9):
        cells = []
        for t, ws in windows.items():
            eps = episodes(ws, thr)
            cells.append(f"{len(eps):>4} ep {len(eps) / minutes:5.2f}/min")
        lines.append(f"{thr:<9}  " + "  ".join(f"{c:>14}" for c in cells))
    summary = "\n".join(lines)
    with open(os.path.join(DATA, "out", f"{name}.{a.model}.summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(summary)

    # labelling sheet at the chosen threshold, all tracks interleaved by time
    rows = []
    for track, ws in windows.items():
        for e in episodes(ws, a.threshold):
            rows.append((track, e))
    rows.sort(key=lambda r: r[1]["start"])

    md = [
        f"# Laughter episodes · {name} · {a.model} · threshold {a.threshold}",
        "",
        "Fill the **label** column: `joke` (a laugh at something funny), `social` (a laugh that was not",
        "about humour — agreement, politeness, nerves), `no` (not a laugh at all), or `?`.",
        "Add anything the tagger missed under *Missed* at the bottom with its time and track.",
        "",
        "| # | time | track | dur | peak | class | same track was saying | reaction to (other track) | label |",
        "|--:|-----:|:------|----:|-----:|:------|:----------------------|:--------------------------|:------|",
    ]
    for i, (track, e) in enumerate(rows, 1):
        own = clip(own_text(segs, track, e["start"], e["end"])) if segs else ""
        r = reaction_to(segs, track, e["start"], a.lookback) if segs else None
        rx = f"**{r['speaker']}** {hms(r['start'])}: {clip(r['text'])}" if r else ""
        md.append(
            f"| {i} | {hms(e['start'])} | {track} | {e['end'] - e['start']:.0f}s | {e['peak']:.2f} | {e['cls']} | {own} | {rx} |  |"
        )
    md += ["", "## Missed", "", "| time | track | note |", "|-----:|:------|:-----|", "|  |  |  |", ""]
    sheet = os.path.join(DATA, "out", f"{name}.{a.model}.episodes.md")
    with open(sheet, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"\n{len(rows)} episodes at threshold {a.threshold} -> {sheet}")


if __name__ == "__main__":
    main()
