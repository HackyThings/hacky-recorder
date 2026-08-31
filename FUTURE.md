# Future work

Things that were considered, understood well enough to write down, and deliberately not
built yet. Each entry says what it is, why it waited, what it would take, and what is
still open. Nothing here is promised.

## Markers during recording

**What.** A hotkey during a recording drops a timestamped note ("follow up on this")
that appears inline in the transcript at the moment it was pressed, and is written into
the transcript files beside the speech.

**Why it waited.** It needs a global hotkey to be useful (see below) and a place in the
data model, and neither existed.

**What it would take.** A marker is a segment-like entry: same `start_secs`, a `kind`
field (`speech` | `marker`) on `merge::LabeledSegment`, text supplied by the user rather
than the model. `merge::merge` already orders by start time, so markers interleave for
free; `to_markdown`/`to_srt`/`to_json` need one branch each to render them distinctly.
The app needs a command that records "now" against the session's elapsed clock, and the
transcript pane needs a style for the entry. The live transcript log in the CLI would
take them through `TranscriptLog::append`.

**Open.** Whether a marker is typed at the moment (interrupting) or is a bare timestamp
filled in afterwards. Whether markers belong in the SRT at all.

## Global hotkey and tray icon

**What.** Start, stop and pause without switching windows; a tray icon that
shows recording state.

**Why it waited.** Both need a capabilities file, and adding the first one changes how
the app is permissioned.

**What it would take.** `tauri-plugin-global-shortcut` for the hotkey and Tauri's
built-in `tray-icon` feature. Both are gated by Tauri 2's capability system, which means
creating `src-tauri/capabilities/default.json`. The app has no capabilities file today —
that is why every application command works and no plugin permission is granted (the
resolved set is `{}`). Adding one is where the hotkey and tray permissions go, and it is
the moment to declare `core:default` explicitly rather than rely on the empty set. A
hotkey also needs a settings field so it can be changed, since anything global collides
with something.

**Open.** Whether the hotkey should be press-to-toggle or hold-to-pause. What the tray
icon shows while paused.

## Silero VAD through whisper.cpp

**What.** Replace the energy gate that finds speech with a real voice activity model.

**Why it waited.** The energy gate works on the sessions recorded so far, and swapping
it changes what reaches the model, which cannot be evaluated without the WER harness
below.

**What it would take.** whisper.cpp ships a Silero VAD integration; whisper-rs 0.16
exposes it as `set_vad_model_path` and `set_vad_params`, and the model is a ~1 MB
`ggml-silero` file that `scripts/models.ps1` would download. It would replace the RMS
threshold in `crates/hacky-core/src/live.rs` (`speech_regions`, `SILENCE_RMS = 0.003`).
The caveat is that this project uses its own regions to *anchor* timestamps — Whisper's
timestamps do not locate speech reliably within a track — so the sensible shape is
Silero for finding regions and the existing offsets for anchoring them, not whisper.cpp's
built-in VAD-then-transcribe path, which would take the anchoring away.

**Risk today.** Quiet speech below the RMS gate is never sent to the model at all. That
is an accuracy loss no decoder setting recovers, and it is the strongest argument for
doing this.

**Open.** Whether the live pass uses it too (it runs every few seconds; Silero is cheap
enough) and what the join gap becomes once the regions are trustworthy.

## A word-error-rate harness

**What.** A way to measure transcription accuracy instead of guessing at it.

**Why it waited.** It needs a hand-corrected reference transcript, which is an hour of
someone's time, and it was not on the critical path.

**What it would take.** One short session (a few minutes is enough) transcribed and then
corrected by hand into a reference file kept outside the repository. A script that runs
the CLI `transcribe` subcommand over the same WAVs with variants — beam size, region join
gap, VAD on or off, an initial prompt — and scores each against the reference by word
error rate. The timing side of that harness already exists in spirit: on a twenty minute
two-track session the batch pass took 94 s sequentially and 68 s with two decode
workers, with identical words out. The accuracy side does not exist, so every accuracy
claim in this project is an opinion until it does.

**Open.** Where the reference lives (it is a real recording, so it stays outside the
repository). Whether to normalise casing and punctuation before scoring.

## Tone and emotion from the voice

**What.** Was this said seriously, lightly, with a laugh, angrily? Attached to each
segment in the JSON, so that whatever reads the transcript next — a person or a model —
has the acoustic evidence the words alone do not carry. The consumer makes the call
about what a line *meant*; this project only reports what it *heard*.

**Why it waited.** Whisper cannot do it. Its decoder emits text; the handful of
audio-event tokens it knows are suppressed on purpose, and it carries no prosody or
emotion output. Measured against spontaneous English speech it also deletes most laughter
outright (59–74% on Switchboard and Buckeye) and substitutes words for the rest, so a
whisper transcript carries no usable laughter signal either. This needs a second model,
and the research below says it needs two.

**What was researched (August 2026).** A verified survey of the local options, with every
claim adversarially checked against its source. The findings that survived:

- *SenseVoice-Small* was the obvious single-model candidate — one pass gives text, an
  emotion label and an audio event. It is not the right choice. Its emotion and event
  heads are pseudo-label distillations of emotion2vec+ large and PANNs, with no
  human-annotated data behind them; it emits one event per utterance with no position
  and no adjustable threshold; its authors report precision far above recall and concede
  that BEATs and PANNs beat it on laughter F1. Its English word accuracy is about half
  of whisper large-v3's. An independent replication of its emotion benchmark landed at
  half the reported score.
- *Laughter* is the strong signal, and dedicated AudioSet taggers are the way to get it:
  sherpa-onnx ships `zipformer-small-audio-tagging` and CED models whose classes include
  Laughter, Chuckle, Giggle and Snicker, and which return probabilities so the threshold
  can be tuned. Run over short windows for localisation. Published figures come from
  telephone speech (F1 ~0.75) and YouTube (~0.60); clean per-endpoint tracks are nearer
  the first condition, which is unproven but plausible.
- *Emotion* is weak everywhere. The best backbones reach roughly 22–31% unweighted
  accuracy on natural spontaneous speech (MSP-Podcast, MELD), and human annotators agree with
  each other at κ 0.41 on the same data. If it is done at all, emotion2vec+ large or a
  linear head on the whisper large-v3 encoder — which ranks top on most speech-emotion
  benchmarks and is already loaded — are the honest options. Expect "neutral" to
  dominate.
- *Listener laughter is not a joke detector.* Fewer than a fifth of laughs in
  spontaneous speech follow anything resembling humour; affinity and a relaxed atmosphere produce
  laughter almost as often. A laugh on the other track right after a line is still worth
  recording, because it is real and cheap and the reader can weigh it — but it is an
  observation with a low base rate, and the JSON must say so.
- *No evidence* was found that giving a language model emotion labels or laughter
  events improves its judgement of joke-versus-serious over the text alone.

**What it would take.** Two stages, gated.

1. A spike outside the repository, before any code changes: hand-label a few dozen lines
   of one existing session (joke / serious / angry / sad, plus every audible laugh on
   each track — the per-track 16 kHz WAVs are already the right input), run the sherpa-onnx
   audio tagger over each track in short windows from the prebuilt binaries, and score
   the laughter against the labels at a few thresholds. Optionally run emotion2vec+ over
   the labelled lines and see whether it agrees with a human at all. The label file is a
   real recording and stays outside the repository, like the WER reference above.
2. Only if the laughter signal is clean on this project's audio: the official
   `sherpa-onnx` Rust crate beside the whisper.cpp Vulkan build, in the CLI first, CPU
   execution provider (the tagger is 22M parameters, so a second GPU context is not worth
   its conflicts). Output lands as `kind: event` entries interleaved by `merge::merge`,
   sharing the `kind` field proposed for markers above, with a `legend` block in the JSON
   naming the label set, the score, and the laughter base rate. Emotion, if it survives
   the spike, goes on each segment as a label plus score beside the confidence fields.

**What it would not do.** Sarcasm and deadpan humour are properties of the words and the
situation, not the acoustics; no model here detects them, and the reader must not be
told otherwise.

**Open.** Whether raw prosody features (pitch, energy, rate) fed straight to the consumer beat a
classifier's label. Whether the 2025–26 local audio-language models change the picture.
Whether any of it is shown in the transcript view, or stays in the JSON.

**Status (2026-08-30).** Stage 1 ran, against a public annotated corpus instead of
hand labels — `research/tone/` holds the scripts and the measured verdicts: laughter
is buildable (zipformer-small, 2 s windows, threshold ~0.15, 0.99 precision with a
known miss profile), every other candidate event class failed or could not be
validated there, low-bitrate speech codecs cost nothing, and score parity through
`sherpa-rs-sys` answers the build question — the thresholds transfer to a Rust
integration unchanged. Stage 2 is approved for laughter only.

## An initial-prompt vocabulary

**What.** A text field for names, companies, products and jargon, fed to the decoder as
its initial prompt so it favours those spellings.

**Why it waited.** Declined for now while the other features landed. It is the cheapest
accuracy lever available: whisper.cpp's `initial_prompt` (whisper-rs `set_initial_prompt`)
biases exactly the proper nouns a transcript gets wrong.

**What it would take.** One field in the settings file and the window, passed through
`TranscribeOptions` to the batch pass only. It cannot make things worse when left empty.

**Open.** Whether the live pass should use it too — a short window with a long prompt
invites the prompt being echoed back.
