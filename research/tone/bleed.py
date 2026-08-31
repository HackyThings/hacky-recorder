"""Does the microphone track pick up the other track's audio acoustically?

The capture design guarantees a segment's label digitally: each track is its own
endpoint. It cannot guarantee it acoustically. If the output endpoint plays through
speakers, the microphone hears it, and a laugh the output endpoint played can be
detected on the microphone track and attributed to the wrong track. Headphones make
this impossible; this script measures whether it happened.

For every laugh candidate on the chosen track it reports, over the candidate window
plus a pad on both sides:

  rms(track), rms(other)   how loud each track was right there
  corr, lag                peak normalized cross-correlation between the tracks over
                           +-250 ms of lag, and where the peak sits. Bleed shows up as
                           a clear correlation peak; two independent sounds that merely
                           overlap in time do not correlate.

A candidate with a strong peak and a louder other track is bleed. The script flags
those, but the flag is a heuristic - the numbers are the finding.

Usage:
    python bleed.py <recordings>/<session-stem> --track Me --other Them
                    [--model zipformer] [--threshold 0.05] [--pad 1.0] [--max-lag 0.25]

Reads out/<stem>.<model>.csv (from tag.py) and <session-stem>_<Track>.wav for both
tracks. Prints one row per candidate; writes nothing.
"""

import argparse
import os
import wave

import numpy as np

from report import episodes, load_windows

HERE = os.path.dirname(os.path.abspath(__file__))
# Data (models, corpus audio, outputs) lives outside the repo; point HACKY_TONE_DATA
# at it. Model weights, recordings and outputs must never be committed.
DATA = os.environ.get("HACKY_TONE_DATA", HERE)


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getnchannels() == 1, f"{path}: expected mono"
        rate = w.getframerate()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width == 2:
        return rate, np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if width == 4:
        return rate, np.frombuffer(raw, dtype="<f4").astype(np.float32)
    raise SystemExit(f"{path}: unsupported sample width {width}")


def xcorr_peak(a: np.ndarray, b: np.ndarray, max_lag: int):
    """Peak normalized cross-correlation of a against b for lags in [-max_lag, max_lag].

    Positive lag means b leads a - b's sound shows up in a a moment later, which is
    the direction acoustic bleed travels (other track -> speakers -> microphone).
    """
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denom == 0.0:
        return 0.0, 0
    n = len(a) + max_lag * 2
    size = 1 << (n - 1).bit_length()
    fa = np.fft.rfft(a, size)
    fb = np.fft.rfft(np.concatenate([b, np.zeros(max_lag * 2, dtype=b.dtype)]), size)
    # correlate a with b shifted by -max_lag..max_lag
    cc = np.fft.irfft(fa * np.conj(fb), size)
    lags = np.concatenate([cc[size - max_lag :], cc[: max_lag + 1]])
    i = int(np.argmax(np.abs(lags)))
    return float(lags[i] / denom), i - max_lag


def rms(x: np.ndarray) -> float:
    return float(np.sqrt((x.astype(np.float64) ** 2).mean())) if len(x) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem", help="session stem including its directory")
    ap.add_argument("--track", default="Me", help="track whose candidates to test")
    ap.add_argument("--other", default="Them", help="track the audio might bleed from")
    ap.add_argument("--model", default="zipformer")
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--pad", type=float, default=1.0)
    ap.add_argument("--max-lag", type=float, default=0.25)
    a = ap.parse_args()

    name = os.path.basename(a.stem)
    csv_path = os.path.join(DATA, "out", f"{name}.{a.model}.csv")
    windows = load_windows(csv_path)
    if a.track not in windows:
        raise SystemExit(f"track {a.track} not in {csv_path}")

    rate, me = read_wav(f"{a.stem}_{a.track}.wav")
    rate2, other = read_wav(f"{a.stem}_{a.other}.wav")
    assert rate == rate2, "tracks disagree on sample rate"
    max_lag = int(a.max_lag * rate)

    print(f"{name}: {a.track} candidates at laugh_max >= {a.threshold}, "
          f"correlated against {a.other} over +-{a.max_lag * 1000:.0f} ms")
    print(f"{'time':>8} {'dur':>4} {'peak':>5} | {'rms ' + a.track:>9} {'rms ' + a.other:>9} "
          f"| {'corr':>6} {'lag ms':>7}  verdict")
    for e in episodes(windows[a.track], a.threshold):
        s = max(0, int((e["start"] - a.pad) * rate))
        t = min(len(me), int((e["end"] + a.pad) * rate))
        seg_me, seg_ot = me[s:t], other[s:t]
        corr, lag = xcorr_peak(seg_me, seg_ot, max_lag)
        r_me, r_ot = rms(seg_me), rms(seg_ot)
        suspect = abs(corr) >= 0.25 and r_ot > r_me * 0.5
        mm, ss = divmod(int(e["start"]), 60)
        print(f"{mm:5d}:{ss:02d} {e['end'] - e['start']:3.0f}s {e['peak']:5.2f} "
              f"| {r_me:9.4f} {r_ot:9.4f} | {corr:6.2f} {lag / rate * 1000:7.1f}  "
              f"{'BLEED-SUSPECT' if suspect else 'independent'}")


if __name__ == "__main__":
    main()
