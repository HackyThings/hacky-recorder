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

**What.** Was this said seriously, lightly, with a laugh? Attached to each segment in
the JSON.

**Why it waited.** Whisper cannot do it. Its decoder emits text; the handful of
audio-event tokens it knows are suppressed on purpose, and it carries no prosody or
emotion output. This needs a second model.

**What it would take.** A speech-emotion model run over the same speech regions the
batch pass already finds. Two realistic routes: SenseVoice-Small through sherpa-onnx,
which emits an emotion label and audio events such as laughter per utterance; or an
emotion2vec / wav2vec2 speech-emotion classifier. Either way the output is a categorical
label plus a score per segment, landing in `<stem>.json` beside the confidence fields.
Either way it is a second inference stack — ONNX Runtime — beside whisper.cpp, with its
own build, model download and GPU story.

**What it would not do.** Sarcasm is not something any of these detect reliably; it is
mostly a property of the words and the situation, not the acoustics. "Amused / neutral /
serious" plus laughter events is the honest target.

**Open.** Whether the label goes on the transcript display at all, or stays in the JSON
for whatever reads it next.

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
