# Tone research

The measurements behind the "Tone and emotion from the voice" section of `FUTURE.md`:
can vocal events — laughter first — be detected per track reliably enough to put in
the transcript JSON? The scripts are the experiment; this file is the record of what
they measured. Everything here runs on CPU, outside the recorder, and changes nothing
in the product until the verdicts below are acted on.

## Layout

```
tag.py            window each track WAV, score every window with an AudioSet tagger
                  (sherpa-onnx zipformer-small or ced-base) -> out/<stem>.<model>.csv
report.py         merge windows into episodes, write a hand-labelling sheet + summary
clips.py          cut a short WAV around every candidate for listening
icsi.py           the ICSI corpus harness: pick recordings, fetch + decode the
                  per-speaker headset channels, score the tagger against the corpus's
                  laughter (and other vocal event) annotations
bleed.py          measure whether one track's audio leaks acoustically into another
                  (cross-correlation around each detection)
get-sph2pipe.ps1  build the NIST SPHERE decoder that the corpus audio format needs
parity-rs/        Rust spike: sherpa-onnx through sherpa-rs-sys must produce the same
                  scores as the Python used for all measurements below
```

Data — models, corpus audio, tagger output — lives outside the repo. Point
`HACKY_TONE_DATA` at a directory with `models/`, `out/`, `icsi/`, `tools/` in it (it
defaults to this directory, where `.gitignore` keeps all four out of git). Setup:
a Python venv with `sherpa-onnx==1.13.6` and `numpy`, the two tagger models from the
sherpa-onnx releases under `models/`, and `get-sph2pipe.ps1` for the corpus decoder.

## Method

The ICSI corpus (CC BY 4.0, https://groups.inf.ed.ac.uk/ami/icsi/) is a public set of
long multi-speaker recordings with one close-talk headset channel per speaker —
structurally the same as this recorder's per-track capture — and its transcripts
annotate laughter and other vocal sounds per segment per speaker. That is ground truth
with no listening pass.

A **positive** is a transcript segment whose only content is the event being scored,
on that speaker's own channel. Segments that mix the event with speech are
**don't-care** (their timing is segment-loose), and every event interval is don't-care
on every *other* channel too, because a headset hears the whole room — spill that this
recorder's digitally separate tracks never see. Anything else a detection lands on is
a **false positive**.

Four recordings (Btr001, Bmr031, Bed013, Bmr009): 25 channels, ~24 channel-hours,
1,132 laugh-only segments.

## Measured: laughter (2026-08-30)

Window 2 s, hop 1 s (5 s windows dilute a one-second laugh below threshold — measured
earlier on real tracks; keep 2 s).

| zipformer-small | precision | recall | FP per channel-hour |
|---|---|---|---|
| threshold 0.1 | 0.98 | 0.45 | 0.4 |
| threshold 0.15 | 0.99 | 0.39 | 0.2 |
| threshold 0.2 | 0.99 | 0.34 | 0.1 |

- **Precision is a non-issue** — 2 false positives in 24 channel-hours at 0.2, both on
  transcribed "Huh."/"Yeah." lines that may simply be unannotated laughs.
- **Recall splits by laugh size.** 29% of annotated laughs score under 0.01: the corpus
  annotators mark breath-laughs the model does not hear at all (missed laughs average
  1.2 s, found ones 2.2 s). For laughs of 3 s or longer, recall at 0.1 is **0.86**.
- **zipformer-small beats ced-base** at matched precision on every threshold, despite
  being the smaller model. An earlier eyeball comparison on five candidates said
  they were equal; 1,132 ground-truth laughs said otherwise.
- Recall varies by speaker and recording: 0.67 down to 0.28 at threshold 0.1.

**Verdict: build it.** zipformer-small at threshold ~0.15, described honestly in the
JSON legend: laughter events with near-zero false alarms, most laughs a person would
recognise as one, quiet chuckles missed. The literature puts laughs that follow humour
at under a fifth of the total — the rest are affinity and atmosphere — so a laugh is
acoustic evidence for the reader, never a joke verdict.

## Measured: Opus torture test

Loopback tracks often carry audio that has been through a low-bitrate real-time speech
codec. All 25 channels were re-encoded with libopus in its real-time speech mode
(`-application voip`), decoded back, and re-scored identically. At threshold 0.15:

| condition | precision | recall | FP per channel-hour |
|---|---|---|---|
| clean 16 kHz | 0.99 | 0.39 | 0.2 |
| Opus 64 kbps | 0.99 | 0.40 | 0.3 |
| Opus 24 kbps | 0.98 | 0.40 | 0.3 |

Codec loss costs nothing measurable even at the harsh end; the laughs it misses were
already missed clean. Untested and untestable this way: **noise suppression** upstream
of a loopback endpoint (built to delete non-speech and capable of eating a laugh
whole) and AGC. A loopback track needs no special threshold, but a near-silent one
should be read as "suppression may have run upstream", not "no laughter happened".

## Measured: acoustic bleed

If the output endpoint plays through speakers, the microphone hears it, and a laugh
the output endpoint played could land on the microphone track. `bleed.py`
cross-correlates the tracks over ±250 ms around every microphone-track laugh
candidate. On two real two-track recordings, every candidate was independent
(|corr| ≤ 0.04, noise level, random lags): with headphones in play the per-track
labels hold acoustically, not just digitally. Re-run per setup; speakers would need
the check again.

## Measured: Rust parity (`parity-rs/`)

The integration path is `sherpa-rs-sys` 0.6.8 (bundled sherpa-onnx C API). Same WAV,
same windowing, Rust vs the Python that produced every number above: mean |Δ| 0.00016,
worst 0.0085, and **zero window decisions flip at any operating threshold** — the
measured thresholds transfer to the recorder unchanged. Build notes:

- Use `sherpa-rs-sys`, not the `sherpa-rs` wrapper: the wrapper's `compute()` returns
  event names without probabilities (no thresholds possible) and never frees the
  result array (a leak on every invocation). `parity-rs/src/main.rs` shows the correct
  sys-level sequence including `SherpaOnnxAudioTaggingFreeResults`.
- `download-binaries` (default feature) fetches prebuilt libs; bindgen needs libclang,
  which the whisper build already requires. No cmake involved.
- Linking is dynamic: the exe needs `sherpa-onnx-c-api.dll`, `onnxruntime.dll` and
  friends (~15 MB) beside it — a bundling detail for the desktop app.
- `parity-rs` is deliberately **not** a member of the workspace: sherpa-rs-sys must not
  enter the product's dependency tree until the feature is actually built.

## Measured: the Rust pass against this Python (2026-08-31)

The integration was built and checked against these scripts window for window, on a
full corpus channel (2,997 windows). `hacky-recorder tone <wav>` prints the same score
dump `tag.py` does, so the check is one diff:

| | result |
|---|---|
| windowing | identical — 2,997 windows, no misaligned start |
| scores | mean abs difference 0.0001, worst 0.026 |
| episodes at the shipping threshold | identical |
| episodes at 0.05 / 0.1 | differ by one, always a window sitting within 0.003 of the threshold |

Two builds of onnxruntime scoring the same int8 model do not agree bit for bit, so
"identical at every threshold" is not a property any implementation can have. What is
verifiable — and what holds — is that the windowing and merge rules are identical and
that every disagreement is a window already on the threshold line.

**Sample rate is not free.** Feeding the tagger 48 kHz audio and letting it resample
internally scored the same content *systematically higher* — every borderline window
moved up, enough to invent an episode at the shipping threshold. The pass now converts
to 16 kHz itself before windowing, which removes the bias (the remaining difference on
a resampled round trip is symmetric, affects 0.4% of windows by more than 0.01, and is
the resampler's, not the tagger's). Every number on this page was measured at 16 kHz;
16 kHz is what the tagger gets.

## Measured: other vocal events (2026-08-30)

The tagger scores 527 AudioSet classes per window; `tag.py` writes columns for cough,
throat clearing, sniff, sneeze, sigh, gasp and whistling alongside the laugh classes,
and `icsi.py events` scores each identically to laughter. The laugh column through
this path reproduces the laughter tables above exactly, which validates the harness.
Same four recordings, same 24 channel-hours:

| class | ground truth | best showing | verdict |
|---|---|---|---|
| cough | 37 | recall 0.89, precision 0.31 (thr 0.2); precision 0.56 at 0.7 | hears coughs, fires on much else — no |
| throat clearing | 60 | precision ≤ 0.06 everywhere | dead on this audio |
| sniff | 45 | zero detections fire at any threshold | dead |
| sneeze / sigh / gasp / whistling | 1 / 0 / 0 / 2 | — | unvalidatable here |

- Merging cough, throat clearing and sniff into one airway-noise ground truth
  (150 positives) lifts the cough column only to precision 0.64 / recall 0.28 at
  threshold 0.7 — class confusion does not explain the false positives.
- The sigh/gasp false-positive counts (hundreds at low thresholds) are uninterpretable
  rather than damning: the corpus annotates 22 sighs in ~70 hours, so unannotated real
  sighs are indistinguishable from model noise. Validating those classes needs a
  corpus that annotates them, not a lower threshold.

**Verdict: laughter ships alone.** Nothing else approaches the laughter bar
(0.99 precision at useful recall) on this evidence. Any future event class earns its
JSON column by passing through this same harness first.

## What is settled

- zipformer-small, 2 s windows at 1 s hop, threshold ~0.15, fresh scores per window
- laughter events go in the transcript JSON as observations with peak and class;
  the legend carries the measured miss profile and the humour base rate
- thresholds transfer to the Rust integration as measured
- no cross-track discounting needed on a headphone setup

## What is not

- behavior under real noise suppression upstream of a loopback endpoint (only
  answerable by ear on real tracks)
- per-speaker recall variance on the endpoints this recorder actually captures
- emotion/prosody of speech itself — out of scope here; see `FUTURE.md` for why the
  honest ceiling is low
