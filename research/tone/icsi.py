"""Score the taggers against the ICSI corpus vocal-sound annotations.

The ICSI corpus (CC BY 4.0, https://groups.inf.ed.ac.uk/ami/icsi/) is a public set of
long multi-speaker recordings with one close-talk headset channel per speaker -
structurally the same as hacky-recorder's per-track capture - and transcripts that
annotate laughter and other vocal sounds per segment per speaker. That gives ground
truth for the taggers with no listening pass.

Usage:
    python icsi.py pick                           rank recordings by usable laughs
    python icsi.py fetch Bmr021 Bed017 ...        download + decode headset channels
    python icsi.py score Bmr021 Bed017 ... --model zipformer
    python icsi.py events Bmr021 ... --model zipformer-ev

fetch writes icsi/audio/<Recording>_<chan>.wav, which tag.py consumes as a stem:
    python tag.py icsi/audio/Bmr021 --model zipformer
score reads tag.py's out/<Recording>.<model>.csv and writes out/icsi.<model>.md.

Ground truth, from the transcript segment timing (segment-level, so boundaries are
loose):
  positive    a segment whose only content is the scored event, from a close-mic'd
              speaker, on that speaker's own channel
  don't-care  any other segment that mentions the event (the event during speech,
              annotator comments about it), on that channel - timing too loose to score
  spill       every event interval is don't-care on every OTHER channel too; a
              headset hears the whole room, which hacky-recorder's digitally separate
              tracks never do, so room spill must not count as a false positive
Anything else a detection lands on is a false positive.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import urllib.request
import wave
import xml.etree.ElementTree as ET
from collections import defaultdict

from report import episodes, load_windows

HERE = os.path.dirname(os.path.abspath(__file__))
# Data (models, corpus audio, outputs) lives outside the repo; point HACKY_TONE_DATA
# at it. Model weights, recordings and outputs must never be committed.
DATA = os.environ.get("HACKY_TONE_DATA", HERE)
TRANSCRIPTS = os.path.join(DATA, "icsi", "transcripts")
AUDIO = os.path.join(DATA, "icsi", "audio")
SPH = os.path.join(DATA, "icsi", "sph")
SPH2PIPE = os.path.join(DATA, "tools", "sph2pipe", "sph2pipe.exe")
MIRROR = "https://groups.inf.ed.ac.uk/ami/ICSIsignals/SPH"

THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7]

# csv column -> MRT VocalSound description substrings, for `events`. The laugh row
# doubles as a sanity cross-check against `score`.
EVENTS = {
    "laugh": ("laugh",),
    "cough": ("cough",),
    "throat_clearing": ("throat",),
    "sniff": ("sniff",),
    "sneeze": ("sneeze",),
    "sigh": ("sigh",),
    "gasp": ("gasp",),
    "whistling": ("whistl",),
}
MAX_POSITIVE_S = 12.0  # a "laugh-only" segment longer than this is too loose to trust
POS_PAD_S = 0.5        # slop allowed when a detection meets a positive
SPILL_PAD_S = 1.0      # slop around spill / don't-care intervals


def hms(t: float) -> str:
    t = int(round(t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def load_recording(name: str, patterns=("laugh",)):
    """Parse icsi/transcripts/<name>.mrt into ground truth intervals.

    patterns: substrings that make a VocalSound description count as the event
    being scored. The default scores laughter; cmd_events passes other kinds.
    """
    path = os.path.join(TRANSCRIPTS, name + ".mrt")
    root = ET.parse(path).getroot()

    spk2chan = {}
    # "Participant" and "Channel" are the corpus schema's element names.
    for p in root.iter("Participant"):
        chan = p.get("Channel")
        if chan:
            spk2chan[p.get("Name")] = chan

    transcript = root.find("Transcript")
    duration = float(transcript.get("EndTime"))

    positives = defaultdict(list)   # chan -> [(start, end)]
    dontcare = defaultdict(list)    # chan -> [(start, end)]  loose laughter on own channel
    all_laughs = []                 # [(start, end)] every laughter interval, any speaker
    speech = defaultdict(list)      # chan -> [(start, end, text)] for FP context

    for seg in transcript.iter("Segment"):
        start, end = float(seg.get("StartTime")), float(seg.get("EndTime"))
        part = seg.get("Participant")
        chan = spk2chan.get(part)

        text = " ".join("".join(seg.itertext()).split())
        has_words = bool(re.search(r"[A-Za-z0-9]", text))

        vs = [(v.get("Description") or "").lower() for v in seg.iter("VocalSound")]
        laugh_vs = [d for d in vs if any(p in d for p in patterns)]
        laugh_comment = any(
            any(p in (c.get("Description") or "").lower() for p in patterns)
            for c in seg.iter("Comment")
        )

        if chan and has_words:
            speech[chan].append((start, end, text))

        if not laugh_vs and not laugh_comment:
            continue

        all_laughs.append((start, end))
        tight = (
            laugh_vs
            and not has_words
            and len(laugh_vs) == len(vs)
            and seg.get("CloseMic") != "false"
            and chan
            and 0.0 < end - start <= MAX_POSITIVE_S
        )
        if tight:
            positives[chan].append((start, end))
        elif chan:
            dontcare[chan].append((start, end))

    return {
        "name": name,
        "duration": duration,
        "spk2chan": spk2chan,
        "positives": dict(positives),
        "dontcare": dict(dontcare),
        "all_laughs": all_laughs,
        "speech": dict(speech),
    }


def overlaps(s, e, ivs, pad):
    return any(s < b + pad and e > a - pad for a, b in ivs)


# ---------------------------------------------------------------- pick

def cmd_pick(_a):
    rows = []
    for f in sorted(os.listdir(TRANSCRIPTS)):
        if not f.endswith(".mrt") or f == "preambles.mrt":
            continue  # preambles.mrt is corpus metadata, not a recording
        try:
            m = load_recording(f[:-4])
        except ET.ParseError as e:
            print(f"{f}: parse error, skipped ({e})", file=sys.stderr)
            continue
        npos = sum(len(v) for v in m["positives"].values())
        nloose = sum(len(v) for v in m["dontcare"].values())
        mins = m["duration"] / 60
        rows.append((npos, m["name"], mins, len(m["spk2chan"]), nloose))
    rows.sort(reverse=True)
    print(f"{'recording':<10} {'min':>5} {'chans':>5} {'laugh-only':>10} {'loose':>6} {'per min':>8}")
    for npos, name, mins, nchan, nloose in rows[:20]:
        print(f"{name:<10} {mins:5.0f} {nchan:5d} {npos:10d} {nloose:6d} {npos / mins:8.2f}")


# ---------------------------------------------------------------- fetch

def cmd_fetch(a):
    os.makedirs(AUDIO, exist_ok=True)
    for name in a.recordings:
        m = load_recording(name)
        chans = sorted(set(m["spk2chan"].values()))
        print(f"{name}: {len(chans)} headset channels, {m['duration'] / 60:.0f} min")
        for chan in chans:
            wav = os.path.join(AUDIO, f"{name}_{chan}.wav")
            if os.path.exists(wav):
                print(f"  {chan}: already decoded")
                continue
            sph_dir = os.path.join(SPH, name)
            os.makedirs(sph_dir, exist_ok=True)
            sph = os.path.join(sph_dir, f"{chan}.sph")
            if not os.path.exists(sph):
                url = f"{MIRROR}/{name}/{chan}.sph"
                print(f"  {chan}: downloading", flush=True)
                urllib.request.urlretrieve(url, sph)
            subprocess.run([SPH2PIPE, "-f", "wav", sph, wav], check=True)
            with wave.open(wav) as w:
                secs = w.getnframes() / w.getframerate()
            print(f"  {chan}: {secs:.0f}s decoded")
            os.remove(sph)


# ---------------------------------------------------------------- score

def score_recording(m, windows, thr):
    """Classify detection episodes for one recording at one threshold."""
    tp = fp = dc = 0
    covered = set()
    fps = []
    for chan, ws in windows.items():
        pos = m["positives"].get(chan, [])
        loose = m["dontcare"].get(chan, [])
        for e in episodes(ws, thr):
            s, t = e["start"], e["end"]
            hit = [i for i, (a, b) in enumerate(pos) if s < b + POS_PAD_S and t > a - POS_PAD_S]
            if hit:
                tp += 1
                covered.update((chan, i) for i in hit)
            elif overlaps(s, t, loose, SPILL_PAD_S) or overlaps(s, t, m["all_laughs"], SPILL_PAD_S):
                dc += 1
            else:
                fp += 1
                fps.append((chan, e))
    npos = sum(len(v) for v in m["positives"].values())
    return tp, fp, dc, len(covered), npos, fps


def said_around(m, chan, s, t):
    for a, b, text in m["speech"].get(chan, []):
        if s < b + 2.0 and t > a - 2.0:
            return text[:90] + ("…" if len(text) > 90 else "")
    return ""


def cmd_score(a):
    recs, windows = [], []
    for name in a.recordings:
        csv_path = os.path.join(DATA, "out", f"{name}.{a.model}.csv")
        if not os.path.exists(csv_path):
            raise SystemExit(f"{csv_path} missing - run tag.py icsi/audio/{name} --model {a.model} first")
        recs.append(load_recording(name))
        windows.append(load_windows(csv_path))

    lines = [
        f"# ICSI laughter ground truth · {a.model} · {', '.join(a.recordings)}",
        "",
        "A **positive** is a transcript segment that is only laughter, on the laugher's own",
        "headset channel. Detections on segments where laughter overlaps that channel's own",
        "speech, or while laughter is live on any other channel (room spill), are **don't-care**:",
        "the segment timing is too loose to score, and hacky-recorder's digitally separate",
        "tracks have no spill.",
        "Everything else a detection lands on is a **false positive**.",
        "",
        f"Positives per recording: "
        + ", ".join(
            f"{m['name']} {sum(len(v) for v in m['positives'].values())}" for m in recs
        ),
        "",
        "## All recordings together",
        "",
        "| threshold | detections | TP | FP | don't-care | precision | recall | FP/h |",
        "|----------:|-----------:|---:|---:|-----------:|----------:|-------:|-----:|",
    ]

    chan_hours = sum(m["duration"] * len(set(m["spk2chan"].values())) for m in recs) / 3600

    per_recording = defaultdict(list)
    for thr in THRESHOLDS:
        T = F = D = C = N = 0
        for m, w in zip(recs, windows):
            tp, fp, dc, cov, npos, fps = score_recording(m, w, thr)
            T, F, D, C, N = T + tp, F + fp, D + dc, C + cov, N + npos
            per_recording[m["name"]].append((thr, tp, fp, dc, cov, npos))
        det = T + F + D
        prec = T / (T + F) if T + F else 0.0
        rec = C / N if N else 0.0
        lines.append(
            f"| {thr} | {det} | {T} | {F} | {D} | {prec:.2f} | {rec:.2f} | {F / chan_hours:.1f} |"
        )

    lines += ["", "## Per recording (TP / FP / recall)", ""]
    header = "| threshold | " + " | ".join(a.recordings) + " |"
    lines += [header, "|" + "---:|" * (len(a.recordings) + 1)]
    for i, thr in enumerate(THRESHOLDS):
        cells = []
        for name in a.recordings:
            thr_, tp, fp, dc, cov, npos = per_recording[name][i]
            cells.append(f"{tp}/{fp} r={cov}/{npos}")
        lines.append(f"| {thr} | " + " | ".join(cells) + " |")

    # what each annotated laugh's best window scored - is a miss a near-miss,
    # or does the model simply not hear it?
    edges = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.01]
    buckets = [0] * len(edges)
    for m, w in zip(recs, windows):
        for chan, ivs in m["positives"].items():
            ws = w.get(chan, [])
            for s, e in ivs:
                best = max(
                    (x["laugh"] for x in ws if x["start"] < e + POS_PAD_S and x["end"] > s - POS_PAD_S),
                    default=0.0,
                )
                for i, edge in enumerate(edges):
                    if best < edge:
                        buckets[i] += 1
                        break
    total = sum(buckets)
    labels = ["< 0.01", "0.01–0.05", "0.05–0.1", "0.1–0.2", "0.2–0.3", "0.3–0.5", "≥ 0.5"]
    lines += [
        "",
        "## What the annotated laughs scored",
        "",
        "Best window score over each ground-truth laugh. `< 0.01` means the model does not",
        "hear it at all; a pile-up just under a threshold would mean the threshold is wrong.",
        "",
        "| best score | laughs | share |",
        "|:-----------|-------:|------:|",
    ] + [
        f"| {lab} | {n} | {n / total:.0%} |" for lab, n in zip(labels, buckets)
    ]

    lines += [
        "",
        f"## False positives at threshold {a.list_threshold}",
        "",
        "What the channel's own transcript has near each one - the tagger fired on this.",
        "",
        "| recording | time | chan | peak | class | that channel was saying |",
        "|:--------|-----:|:-----|-----:|:------|:------------------------|",
    ]
    n = 0
    for m, w in zip(recs, windows):
        _, _, _, _, _, fps = score_recording(m, w, a.list_threshold)
        for chan, e in fps:
            n += 1
            if n > a.max_listed:
                break
            lines.append(
                f"| {m['name']} | {hms(e['start'])} | {chan} | {e['peak']:.2f} | {e['cls']} "
                f"| {said_around(m, chan, e['start'], e['end'])} |"
            )
    if n > a.max_listed:
        lines.append(f"| … | | | | | {n - a.max_listed} more not listed |")
    if n == 0:
        lines.append("| — | | | | | none |")
    lines.append("")

    out = os.path.join(DATA, "out", f"icsi.{a.model}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:40]))
    print(f"\nwrote {out}")


def load_windows_col(path, col):
    """Like report.load_windows, but thresholding an arbitrary event column."""
    by_track = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            by_track[row["track"]].append(
                {
                    "start": float(row["start"]),
                    "end": float(row["end"]),
                    "speech": float(row["speech"]),
                    "laugh": float(row[col]),
                    "cls": col,
                }
            )
    for t in by_track:
        by_track[t].sort(key=lambda w: w["start"])
    return dict(by_track)


def cmd_events(a):
    lines = [
        f"# ICSI vocal events · {a.model} · {', '.join(a.recordings)}",
        "",
        "Same scoring as the laughter run (tight segments as positives, loose and",
        "spill as don't-care), applied to every event column tag.py writes.",
        "",
    ]
    for kind, patterns in EVENTS.items():
        col = "laugh_max" if kind == "laugh" else kind
        recs, windows = [], []
        for name in a.recordings:
            csv_path = os.path.join(DATA, "out", f"{name}.{a.model}.csv")
            recs.append(load_recording(name, patterns))
            windows.append(load_windows_col(csv_path, col))
        npos = sum(sum(len(v) for v in m["positives"].values()) for m in recs)
        lines += [
            f"## {kind} · {npos} ground-truth events",
            "",
            "| threshold | TP | FP | don't-care | precision | recall |",
            "|----------:|---:|---:|-----------:|----------:|-------:|",
        ]
        for thr in THRESHOLDS:
            T = F = D = C = N = 0
            for m, w in zip(recs, windows):
                tp, fp, dc, cov, n, _ = score_recording(m, w, thr)
                T, F, D, C, N = T + tp, F + fp, D + dc, C + cov, N + n
            prec = T / (T + F) if T + F else 0.0
            rec = C / N if N else 0.0
            lines.append(f"| {thr} | {T} | {F} | {D} | {prec:.2f} | {rec:.2f} |")
        lines.append("")
    out = os.path.join(DATA, "out", f"icsi-events.{a.model}.md")
    body = "\n".join(lines)
    with open(out, "w", encoding="utf-8") as f:
        f.write(body + "\n")
    print(body)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pick")
    fp = sub.add_parser("fetch")
    fp.add_argument("recordings", nargs="+")
    ep = sub.add_parser("events")
    ep.add_argument("recordings", nargs="+")
    ep.add_argument("--model", default="zipformer-ev", help="csv name with event columns, from tag.py --tag ev")
    sp = sub.add_parser("score")
    sp.add_argument("recordings", nargs="+")
    sp.add_argument("--model", default="zipformer", help="model name as it appears in the csv filename, e.g. zipformer or zipformer-opus64")
    sp.add_argument("--list-threshold", type=float, default=0.2)
    sp.add_argument("--max-listed", type=int, default=40)
    a = ap.parse_args()
    {"pick": cmd_pick, "fetch": cmd_fetch, "score": cmd_score, "events": cmd_events}[a.cmd](a)


if __name__ == "__main__":
    main()
