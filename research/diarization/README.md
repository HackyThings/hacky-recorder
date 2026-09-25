# Diarization research

Every label this recorder writes today is known from where the audio was captured. A
track is an endpoint, so the speech on it is labelled by capture, not by inference. That
holds until one track carries more than one speaker — a room microphone with several
people in front of it, or an output endpoint several remote speakers are rendered to.
This is the measurement of whether those speakers can be told apart well enough to label
them, and the answer is in **Verdict** at the bottom.

The scripts are the experiment; this file is the record of what they measured. Everything
here runs on CPU, outside the recorder, and changes nothing in the product.

## Layout

```
mix.py        build a track with a known answer — gate each corpus channel to its own
              speaker's turns, sum them, diarize the result, score it
diarize.py    run the same pass over any track WAV and print the voices it found
identity.py   compare speakers by embedding instead of clustering them: split each
              speaker's audio in half, embed each half, compare every half to every other
marks.py      mark a few turns per speaker by hand, match every other turn on the mixed
              track against them, hold one speaker out unmarked; enrolment length, dirty
              marks, and marks from another day's recording
scoring.py    the same matches under other scoring rules (nearest mark, runner-up margin,
              cohort score normalisation), on the embeddings marks.py cached
survey.md     what the field has measured for the same problem, filtered to what runs
              locally through ONNX on CPU, with licences and sizes
```

Data — models, corpus audio, transcripts — lives outside the repo. Point
`HACKY_TONE_DATA` at a directory with `models/` and `icsi/` in it; the corpus is shared
with `research/tone`, which has the harness that fetches and decodes it. Setup is a
Python venv with `sherpa-onnx==1.13.6` and `numpy`, plus three models under `models/`:

| model | size | licence |
|---|---|---|
| `sherpa-onnx-pyannote-segmentation-3-0` | 5.7 MB | MIT |
| `nemo_en_titanet_large.onnx` | 96.7 MB | CC-BY-4.0 (attribution required) |
| `wespeaker_en_voxceleb_resnet34_LM.onnx` | 25.3 MB | CC BY 4.0 (see survey.md) |
| `wespeaker_en_voxceleb_resnet293_LM.onnx` | 109 MB | CC BY 4.0 (see survey.md) |

All come from the sherpa-onnx releases, which need no account. The speaker models are
under the release tag `speaker-recongition-models`, misspelled upstream; the correctly
spelled tag does not exist. The upstream
pyannote weights are the same MIT weights but gated behind a sign-in; the converted ONNX
copies are not. `sherpa-onnx-reverb-diarization-v1` also exists and is **non-commercial
only** — it is not used here and must not be shipped.

## Method

The ICSI corpus (CC BY 4.0, https://groups.inf.ed.ac.uk/ami/icsi/) is a public set of
long multi-speaker recordings with one close-talk headset channel per speaker, and its
transcripts say who spoke when. Summing several channels makes a single track carrying
several speakers whose ground truth is known exactly — which is the one thing a real
track of several speakers never has.

Each channel is **gated to its own speaker's annotated turns before summing**. Without
that the mixture is not what it claims to be: a headset hears the whole room, so a subset
of channels carries speakers the reference does not label. Measured, that alone produced
a false alarm rate of 820%. Gated, it drops to 12%, and what is left is one clean stream
per speaker summed onto one channel — the shape an output endpoint carries when several
remote speakers are rendered to it.

Scoring is the standard diarization error rate: **miss + false alarm + confusion**, over
the reference speaker time, under whichever mapping of found voices onto real speakers is
most favourable to the system. No forgiveness collar, overlapping speech included. That is
the strictest convention and the one the pyannote pipeline publishes its own numbers
against, so the figures below can be read beside its 18.8% on a comparable four-speaker
condition.

Read the three components separately, because they answer different questions:

- **confusion** is the one this feature lives or dies on: speech given to the wrong
  speaker.
- **miss** is dominated by overlapping speech. The reference marks two speakers at once
  for 9–26% of its speaker time; the pass mostly commits to one at a time, and every such
  frame is a miss. Corpus turn boundaries are also segment-level and include pauses inside
  a turn, which inflates it further.
- **false alarm** is mostly the opposite: more simultaneous voices claimed than the
  reference marks.

## Measured: telling speakers apart (2026-08-31)

20-minute windows, the busiest speakers of each recording, `nemo_en_titanet_large`, and
the count supplied — the most favourable setting available.

| recording | speakers | DER | miss | FA | confusion | overlap in reference |
|---|---|---|---|---|---|---|
| Bmr009 | 2 | 23.0% | 8.4% | 12.5% | **2.0%** | 9.2% |
| Bmr009 | 3 | 44.2% | 9.3% | 11.8% | 23.1% | 13.8% |
| Bmr009 | 4 | 40.9% | 11.1% | 9.9% | 19.9% | 18.2% |
| Bed013 | 2 | 40.7% | 17.0% | 4.9% | **18.8%** | 12.2% |
| Bed013 | 3 | 44.5% | 24.0% | 4.2% | 16.2% | 20.3% |
| Bed013 | 4 | 46.8% | 27.1% | 3.2% | 16.5% | 24.3% |
| Btr001 | 2 | 49.3% | 8.5% | 11.3% | **29.5%** | 10.5% |
| Btr001 | 3 | 38.9% | 13.3% | 8.2% | 17.4% | 18.8% |
| Btr001 | 4 | 38.8% | 17.7% | 5.5% | 15.7% | 25.6% |

Two speakers gives 2.0%, 18.8% and 29.5% confusion on three recordings, with identical
settings. **Three or more is never usable**: confusion sits at 16–23% whatever the
recording, and no amount of knowing the count helps.

Speed is 9–17x real time on CPU throughout, so an hour-long track costs a few minutes.
That was never the constraint.

## Measured: what makes two speakers hard

The corpus encodes speaker sex in its speaker ids. Lining that up against the two-speaker
results, with the second embedding model run over the same windows:

| recording | the two speakers | confusion, titanet | confusion, wespeaker |
|---|---|---|---|
| Bmr009 | female + male | 2.0% | 3.8% |
| Bed013 | male + female | 18.8% | 6.1% |
| Btr001 | **female + female** | 29.5% | 29.4% |

The one same-sex pair is the one **both models failed on, to within 0.1 points**.
Changing the embedding model rescued Bed013 (18.8% → 6.1%) and did nothing at all for
Btr001. One instance is a hypothesis rather than a rule, but it is the known weak spot of
speaker embeddings and it is what the data shows.

Nothing in the output distinguishes the 2% case from the 29% case. Whoever reads it cannot
tell which one it is in.

## Measured: the count cannot be inferred

Same windows, count left to the clusterer, threshold 0.8 (0.5 through 0.9 were all tried;
none found the right answer).

| recording | speakers present | voices found | DER | confusion |
|---|---|---|---|---|
| Bmr009 | 2 | **56** | 60.9% | 39.2% |
| Bed013 | 2 | **40** | 57.4% | 34.5% |

The clustering is the weak component, which is consistent with what its authors' own
issue tracker reports against the pyannote pipeline it reimplements.

## Measured: recognition instead of clustering (`identity.py`)

Clustering has to discover the speakers on a track with nothing to go on. Matching
against a stored voice sample does not. Each speaker's audio is split in half by time,
each half embedded on its own, and every half compared to every other — the same voice at
two different moments, which is what enrolling once and matching later looks like.

| recording | speakers | same voice, different halves | different voices | margin |
|---|---|---|---|---|
| Bmr009 | female + 2 male | 0.889 – 0.952 | 0.070 – 0.309 | **+0.580** |
| Btr001 | **three female** | 0.936 – 0.945 | 0.210 – 0.359 | **+0.578** |

**Btr001 is the recording clustering failed on, and its speakers separate by the same
margin as the easy one.** The embeddings were never the problem. Any threshold between
about 0.4 and 0.85 splits same from different cleanly in both.


## Measured: voices marked by hand (`marks.py`, `scoring.py`, 2026-09-01)

The identity test above enrolled from a clean channel. The recorder does not have one for
the speakers that matter: the clean track is the microphone, whose speaker is already
labelled by capture, and everyone who needs recognising is on a shared output track. So
the sample has to come from inside the recording — the owner reads the transcript, marks a
stretch as a named voice, and the pass labels what it can of the rest. This is the
measurement of that.

**Method.** The same gated mixtures as before. A *turn* is one speaker's annotated
segments joined across pauses under 0.5 s, cut from the **mixed** track (overlap included),
which is roughly what a transcript segment on a shared track is. Turns under 1 s are not
attempted. A *mark* is a whole turn of at least 2 s, taken in order from the start of the
window until a budget of seconds is met; the marks of a voice are embedded and averaged.
Every other turn is embedded whole and scored by cosine against each marked voice; the
best is accepted if it clears a threshold, else the turn is left unlabelled. In the
**holdout** cells one speaker of the mix is never marked, and every label their turns
receive is a false accept. Everything below pools the three recordings at two, three and
four speakers: 3,493 turns of marked speakers and 1,843 of unmarked ones.

**The threshold is a dial between unlabelled speech and wrong names.** TitaNet, 60 s of
marks per voice, one speaker unmarked:

| threshold | right | wrong name | left unlabelled | stranger accepted | right, by time | stranger, by time |
|---|---|---|---|---|---|---|
| 0.50 | 57.1% | 8.4% | 34.4% | 19.3% | 79.7% | 16.8% |
| 0.60 | 49.4% | 4.7% | 45.8% | 8.3% | 74.9% | 6.9% |
| 0.65 | 43.7% | 3.1% | 53.2% | 5.0% | 71.1% | 4.0% |
| **0.70** | 38.0% | 1.7% | 60.3% | 3.0% | 67.3% | 2.4% |
| 0.75 | 31.3% | 0.8% | 67.8% | 1.4% | 61.4% | 1.3% |
| 0.80 | 22.8% | 0.4% | 76.8% | 0.7% | 51.8% | 0.8% |

Counted by turns, half of them go unlabelled at any threshold that keeps wrong names
under 5%. Counted by time it is far better, because the turns that fail are the short
ones:

| turn length | turns | right @0.60 | wrong @0.60 | stranger @0.60 | right @0.70 | wrong @0.70 | stranger @0.70 |
|---|---|---|---|---|---|---|---|
| under 2 s | 586 | 14.5% | 8.7% | 8.7% | 2.7% | 2.6% | 2.6% |
| 2 to 5 s | 539 | 58.6% | 7.6% | 8.4% | 40.6% | 4.1% | 3.9% |
| **over 5 s** | 478 | **86.0%** | 4.6% | 7.8% | **81.0%** | **1.5%** | **2.4%** |

A turn under two seconds cannot be labelled by its voice at any threshold; a turn over
five can be, four times in five, with wrong names held near 1.5%. Those short turns are
the "yeah" and "right" between longer turns, so leaving them unlabelled costs the transcript
little. The operating rule this suggests: attempt nothing under 2 s, and use a stricter
threshold on 2–5 s than on longer turns.

**The model.** At a matched risk — the threshold where the unmarked speaker is accepted
about 3% of the time — the three embedding models shipped in sherpa-onnx compare as:

| model | threshold | right | wrong | right, by time | right on turns over 5 s | speed on CPU |
|---|---|---|---|---|---|---|
| **TitaNet-large** | 0.70 | **37.7%** | 1.6% | **66.8%** | **80.0%** | ~65x real time |
| WeSpeaker ResNet34-LM | 0.79 | 24.5% | 1.5% | 51.1% | 59.1% | ~65x |
| WeSpeaker ResNet293-LM | 0.90 | 18.2% | 1.2% | 40.3% | 48.1% | ~10x |
| ResNet293-LM + AS-norm | — | 26.4% | 1.0% | 52.0% | 58.5% | ~10x |

The survey's recommendation of ResNet293-LM from its VoxCeleb figures does not carry over
to short turns cut from a mixed track: its scores bunch near the top, so a stranger clears
0.85 one time in seven, and it is five times slower. TitaNet wins at every risk level.

**The scoring rule.** With TitaNet, nothing beat plain cosine to the mean of the marks.
Scoring against the nearest single mark was worse (30.4% right at 5% stranger acceptance
against 43.8%); a runner-up margin changed nothing; symmetric and adaptive score
normalisation against a cohort of other people's turns were both worse (36.6% and 33.4%
at the same risk). Normalisation helped only ResNet293, and not enough to matter.

**How many voices are marked.** Stranger acceptance grows with the number of marked
voices, as the open-set literature says it must: at 0.60, 3.8% with one voice marked, 8.1%
with two, 11.0% with three. At 0.80 it is under 1% throughout.

**How much is marked.** Ten seconds of marks per voice gets 47.5% of turns right at 0.60;
thirty gets 49.7%; sixty gets 50.7%. One good turn per voice is enough to start, and more
marks do not fix short turns.

**Dirty marks.** With a fifth of each voice's 60 s belonging to someone else, right labels
fall from 50.7% to 47.7% at 0.60, and from 23.3% to 17.7% at 0.80. Real but small at the
lenient end; a mark that covers exactly the words is worth the gesture that lets it.

**Marks from another day.** Four speakers appear in both Bmr009 and Bmr031, recorded on
different days. Marking them in one and matching them in the other, with one speaker who
was only in the second recording left unmarked, at 0.60:

| marked in → matched in | right | wrong | unlabelled | stranger accepted | same-day marks, for comparison |
|---|---|---|---|---|---|
| Bmr009 → Bmr031 | 46.4% | 10.3% | 43.3% | 5.9% | 52.2% right, 11.5% wrong |
| Bmr031 → Bmr009 | 38.6% | 4.5% | 56.8% | 10.4% | 55.4% right, 8.1% wrong |

Per speaker the different-day result ranges from 71.8% right (me011, as good as same day)
to 7.3% (fe016, with 24.4% wrong). fe016's own clean channel compared across the two
recordings scores 0.61 on a whole minute of speech, where the other three score 0.74 to
0.91; every channel in the second recording sits three to four times hotter, and
fe016's spectral tilt shifted the most. A different microphone or placement is the likely
cause. On a minute they are still unmistakably themselves; on single turns they fall
below the threshold. **Marks from the current session should be preferred, and marks from
other sessions used to suggest rather than to assert.**

## What is settled

- The runtime is already present. `sherpa-rs-sys` carries the full offline diarization C
  API, and the DLLs it needs are the ones the tone pass already puts beside the binary. No
  new dependency, no new build prerequisite; the cost is model files.
- Clustering a track into anonymous voices is not dependable. Two speakers ranged from
  2.0% to 29.5% confusion across three recordings, three or more never worked, the count
  must be supplied and cannot be, and the output carries no signal of which case it is in.
- `3dspeaker_speech_campplus_sv_en_voxceleb_16k` is the wrong model: on a two-voice track
  it agreed with the other two models only 61% of the time, against their 99.5% with each
  other. Not measured against the corpus; it was dropped before that.
- Speaker embeddings separate speakers cleanly, including in the case clustering failed,
  with a margin of about +0.58 between same-voice and different-voice similarity — on a
  minute of speech per side. On single turns the margin shrinks with the turn.
- Matching against marked turns works on turns over five seconds (about 80% right at
  1.5% wrong, 2.4% of an unmarked speaker's turns accepted, TitaNet at 0.70) and does not
  work on turns under two seconds at any threshold. Plain cosine to the mean of the marks
  is the best scoring rule of those tried, and TitaNet the best of three models.
- Speed is not a constraint at 9–17x real time for diarization and about 65x for
  embedding alone, on CPU.

## What is not

- Whether a transcript's segments behave like the corpus turns used here. Whisper cuts on
  pauses, not on speaker changes, so a real segment on a shared track will sometimes hold
  two voices; that case is measured only as the dirty-mark cell, on the enrolment side.
- What a real session's marks give. Everything above is corpus; a real session is the
  sanity check, not the evidence.
- Whether the same-sex finding generalises. One same-sex pair, in one recording.
- Overlapping speech, which the pass mostly does not attempt and which accounts for most
  of the miss column.
- Anything about a track captured through a microphone with several speakers in the room.
  Every measurement here is one clean stream per speaker summed digitally, which is the
  output-endpoint case; a room microphone adds reverberation and spill that were removed
  here on purpose.
- How a voice label would be presented without contradicting the rule that a label comes
  from capture. An inferred voice cannot be written into the field that today means
  "captured here". It would need its own field, its own legend, and its own measured
  error rate quoted beside it.

## Verdict

**No** to clustering a track into `Speaker 1` / `Speaker 2`, as measured. The failure is
not the accuracy on a good day — 2.0% confusion is excellent — it is that a good day and a
bad day are indistinguishable from the output. Writing a label that is silently 30% wrong,
into a transcript whose entire premise is that its labels are known rather than guessed,
would cost more than the feature is worth.

**Yes, within limits** to recognition against voices marked by hand. It removes the
component every clustering measurement indicts, and the marks come from the one thing
this recorder has that a general diarizer does not: an owner who can read the transcript
and say who was talking. The gate — what happens to a speaker nobody marked — is now
measured: at a threshold of 0.70 with TitaNet, about 3% of an unmarked speaker's turns
are given a name, and it is the turn's length, not the model or the amount marked, that
decides whether a label is safe. A pass built on this labels long turns, leaves short
ones alone, says so in its legend, and never writes into the field that means "captured
here".
