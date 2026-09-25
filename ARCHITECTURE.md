# Architecture

Most of this program is plumbing. Three problems in it are not, and they are the reason it
exists as a project rather than a script.

## 1. A loopback endpoint stops producing packets

WASAPI can capture a playback device by opening it in the capture direction, which taps
the audio digitally on its way to the output device. The catch is that a loopback stream
delivers packets only while something is rendering. When nothing is rendering to the
endpoint, the packets stop.

The obvious implementation appends each captured buffer to the end of the track. Under
that rule, silence does not exist: every pause is deleted, and the track slides earlier
and earlier relative to a microphone track that kept running. Twenty minutes into a
recording with normal pauses, the two tracks describe different points in time.

A common workaround is to keep a silent render stream open on the same endpoint purely so
the clock keeps ticking. This project does not do that. Instead the capture loop **polls**,
asking the endpoint whether a packet is waiting and sleeping when one is not. Silence
becomes an ordinary state rather than a special one, and it is reconstructed later from
timestamps. That also makes the microphone path and the loopback path the same code.

## 2. Every device runs on its own clock

A microphone and a playback endpoint are driven by separate hardware oscillators. Neither
runs at exactly the rate it advertises. Counting samples therefore measures each device's
own idea of time, not time. Two tracks aligned at the start will not be aligned at the end,
and the error grows with the length of the recording, which is precisely backwards from
what you want.

Every packet WASAPI hands over carries a QPC timestamp on the system-wide performance
counter, in 100 ns units. `timeline.rs` uses it to **place** each packet at the position
that timestamp implies, relative to one origin shared by every track in the session:

- packet lands beyond the end of the track: the gap becomes silence
- packet lands before the end of the track: its overlapping head is trimmed
- packet lands within a couple of milliseconds either way: written as is, since ordinary
  jitter is not worth chopping audio over

The track's length is then a function of elapsed wall-clock time rather than of how many
frames a device chose to emit. A clock running 0.1% fast does not produce a track 0.1%
long; it produces a track of the right length with occasional trimmed frames. There is a
test for exactly that.

One honest note: how large this error gets on real hardware is not something this project
has measured, and the anecdotal reports are not solid enough to quote. The design removes
the failure mode structurally rather than correcting it by a known constant, which is the
right response to a risk whose size you do not know.

## 3. A crash must not cost the recording

Holding audio in memory until the user presses stop makes every crash maximally expensive,
and the recordings worth making are the long ones.

Placement is **append-only**: it extends the track or trims the incoming packet, and never
revises anything already emitted. That property is what allows the timeline's output to go
somewhere other than a buffer. `SampleSink` is the seam; `RawTrackWriter` is the
implementation that writes straight to disk, flushing every couple of seconds and syncing
every ten.

The on-disk format during recording is deliberately headerless: little-endian `f32`, mono,
at the endpoint's native rate. A WAV carries its length in a header written on close,
which is the one field a crash is guaranteed to get wrong. A raw file has nothing to
corrupt, so whatever reached the disk is usable. Beside the raw files sits a small JSON
manifest with the track names and sample rates the raw files cannot carry themselves, and
`recover` turns that pair back into WAVs.

Conversion to 16 kHz mono happens once, when the session stops, streaming through a single
resampler that spans the whole file so chunking leaves no audible seam.

## Track attribution

There is no diarization step, because there is nothing to infer. Each track came from a
different endpoint, so its label is fixed by where it was captured. Merging is a sort by
start time across tracks, which is exact because every track was placed on the same clock.

The limitation this cannot escape: an application that mixes several sources down to one
output stream does so before the operating system sees it. Everything on that endpoint
arrives as a single track and would need diarization to separate. That is a property of
where the audio comes from, not a shortcut taken here.

## Transcription, in two passes

Whisper conditions on the text it has already produced, so context improves accuracy. A
whole track transcribed in one pass is better than the same audio in thirty second slices.

That argues for one pass at the end, but it makes for a poor experience: nothing to read
while the recording is still running. So both exist. The **live pass** runs over short windows
during recording and is labelled as provisional. The **batch pass** runs over each complete
track once recording stops and replaces it. The live pass exists for feedback; the batch
pass is the transcript.

The batch pass reports progress in seconds of speech decoded, which is what its time is
proportional to, and decodes tracks two at a time. Every track gets a decode state of its
own, created from the one loaded model and dropped afterwards. That is the one form of
parallelism that costs nothing: whisper.cpp's own `whisper_full_parallel` splits a single
track into chunks and is documented to lose accuracy at the seams, whereas a whole track
per state keeps every track's context intact. The gain comes from the decoder being
latency-bound on a GPU — one token at a time through a small graph — so a second track's
tokens fill the gaps the first leaves. whisper.cpp does offer a progress callback, but it
only fires once per thirty second chunk inside a single call; counting our own regions
is finer.

A state per track rather than per worker is deliberate. Reusing one state for the next
track changed that track's words — by a hundred-odd over twenty minutes, in whichever
order the tracks were given — even with the carried prompt cleared and the thread count
held equal. A fresh state gave the same words in every order and at every worker count.
So the sequential pass had an order dependence all along, and the parallel one removed
it rather than adding one.

### Cancelling a pass

whisper.cpp takes an abort callback and polls it after every encoder pass and every
decoded token, so a cancel lands within a token or, at worst, one encoder pass. The
flag is ours: an aborted call comes back with the same negative codes whisper uses for a
genuine encode or decode failure, so the return code cannot say which it was, and the
pass reports `Cancelled` only when the flag is set. whisper-rs 0.16's "safe" wrapper for
this callback registers a trampoline over the wrong pointer type and reads the wrong
memory the first time it fires, so the raw callback pair is used with a plain pointer to
the flag, which the pass keeps alive for the whole call.

## Confidence

Every token Whisper emits comes with the probability it gave it under the final softmax,
at the temperature that succeeded. That is the raw material. The timestamp and other
special tokens sit in the same list, near probability one, and are skipped. Tokens are
grouped into words by whisper.cpp's own rule — a word starts at a token whose text begins
with a space, and punctuation attaches to the word before it. A word's score is the lowest
of its tokens, because a word is wrong if any piece of it is; a segment's score is the
geometric mean of its words. The window's `no_speech` probability rides along too, since
it is the better signal that the model was decoding nothing at all.

These are confidences, not accuracies. They say how sure the model was, which correlates
with being right but is not the same thing, and nothing in this project has yet been
scored against a reference transcript. FUTURE.md describes the harness that would.

## Pausing

A paused session keeps recording — silence. The capture loop already zeroes buffers the
driver flags as silent before they reach the timeline; while paused it does the same to
every packet, at the same spot. Nothing else changes: the endpoint keeps being read, so
nothing queues up in the driver or drifts, the timeline sees an unbroken stream, every
track pauses on the same instant, the live tap sees quiet windows and skips them, and the
elapsed clock keeps counting because the file does.

The alternative — cutting the pause out, so audio after resume follows directly after
audio before it — was rejected. It needs an offset threaded through every track's
placement, careful handling of packets that straddle the boundary, and produces a file
that no longer matches the wall clock it was recorded against, which is the one invariant
the timeline exists to keep.

## Session files

Every session leaves a manifest, `<stem>.session.json`, written before any audio exists
and never removed except by deleting the session from the archive. It is the index: it
carries the track names, the devices that were opened, their native rates, and the raw
file names. Beside it are `<stem>_<track>.wav` per track once the session has stopped
cleanly, `<stem>.md`, and `<stem>.json`, which the desktop app always writes because the
session list opens it. A leftover `.f32` raw stream means the session did not stop cleanly
and `recover` is needed — or `--keep-raw` was passed, which looks the same from the outside.

A session is that flat set of siblings, nothing more: a file belongs to a stem when its
name starts with the stem and the next character is `.` or `_`. That boundary is what
keeps one stem from sweeping up another that merely begins the same way, and it is what
the desktop app moves or deletes when it moves or deletes a session.

Renaming a speaker rewrites the transcript files from the JSON and updates the name in
the manifest. The audio files keep their names: the raw file name in the manifest is what
recovery keys on, and a player may have the WAV open.

Renaming a session writes an optional `name` into the manifest and nothing else. It lives
there rather than in the app's config because it has to travel with the files. A transcript
already on disk keeps its old heading until the next batch pass rewrites it; the format
viewer, Save… and every file written from then on use the name. Manifests written before
the field existed have no `name` and load unchanged.

Deleting a session from the desktop app moves its file set into `archive/` under the
output folder, with the same flat layout, so the same scan lists the archive and recovery
still works after a session is put back. The session list does not descend into
subfolders, which is all that keeps archived sessions out of it. The manifest moves last:
a failure partway — a WAV held open by a player, a crash — leaves the session listed where
it was, with files missing, and running the same operation again moves what is left.
Nothing is ever overwritten, because `rename` on Windows replaces an existing destination
silently, so every destination is checked before the first file moves. Deleting for good is
only offered from the archive and only touches the archive folder.

## Two more things the live pass has to get right

**Windows are cut at quiet points, not on a timer.** Slicing every N seconds regardless of
content cuts words in half, and Whisper does not recover either half. `live.rs` searches
the last third of a window for its quietest stretch and cuts there.

**Silence never reaches the model.** Whisper hallucinates on silence, confidently emitting
things like "Thank you." or a subtitle credit over a track with nothing on it. A loopback
track is silent most of the time by nature, so a window below the noise gate is skipped
outright rather than transcribed and filtered afterwards.

One worker serves every track in turn rather than one per track. A single GPU running
several models concurrently is slower overall than running them in sequence, and a ten
track session would otherwise try to load ten copies of the model.

## Making the live pass keep up

The first working version was slow enough to be useless, roughly seven seconds behind the
incoming audio. Five things were wrong, and the largest was not obvious.

**Whisper always encodes 30 seconds.** The encoder runs over a fixed 1500 frame mel
context no matter how much audio you hand it, so a three second window cost exactly as
much as a full one. `set_audio_ctx` scales that context to the window, which is the same
trick whisper.cpp's own streaming example uses. This was most of the problem.

**A fresh decode state per window.** Every call allocated KV caches and compute buffers,
hundreds of megabytes, several times a minute. The state is now created once and reused.

**Temperature fallback.** Whisper retries at a higher temperature when it dislikes its own
output, which can double or triple the time for a preview nobody keeps. Disabled for live
windows only.

**A six second minimum window,** which is a floor on how far behind the preview can
possibly run. Now three.

**Flash attention** was off. It is on.

Measured after: 80 to 160 ms per 2.5 second window, a real-time factor around 0.04. The
first window costs about 1.7 seconds to warm up the GPU. Inference is no longer the
bottleneck; the remaining latency is the three second window itself, which is a floor
imposed by needing audio to exist before it can be transcribed.

### What that broke

Short windows make Whisper repeat itself. Two distinct artefacts appeared, and they need
different fixes because they happen at different levels:

- the model looping *inside* one line, emitting "consecutive windows consecutive windows"
  as a single segment
- one line restating the end of the previous line, across two separate segments

Both are handled as text, in `merge.rs`, and applied to the live preview only. The batch
pass has full context, rarely loops, and is the transcript that is kept, so it is left
exactly as the model wrote it. Single word repeats are deliberately not collapsed, because
"that that" occurs in ordinary speech.

Two other cosmetic effects remain, and are not worth fixing: a window boundary lands
mid-sentence and Whisper punctuates it as if it were the end, and text arrives a clause at
a time. Consecutive lines from one track are joined into a paragraph so this reads as
continuous speech rather than a column of fragments.

## Building the transcription feature

Four prerequisites, each of which fails in a way that does not name itself: libclang for
bindgen, the Vulkan SDK, Ninja (the Visual Studio generator cannot build ggml's
`vulkan-shaders-gen`), and the MSVC environment that Ninja does not supply for itself.

There is a fifth, subtler one. ggml's shader generator nests build directories deep, and
CMake's compiler probe adds roughly 75 characters on top. From a repository under
`Desktop`, the result lands at 259 characters against a 260 character limit, and cl.exe
reports "cannot open program database" rather than anything about path length.
`scripts/build-transcribe.ps1` builds into a short target directory to buy back the
difference.

## Module map

| Module | Platform | Role |
|---|---|---|
| `timeline.rs` | any | placement, gap filling, drift correction, `SampleSink` |
| `stream.rs` | any | raw disk streaming, session manifest, finalize, recovery |
| `resample.rs` | any | downmix, streaming rate conversion |
| `merge.rs` | any | interleaving per-track transcripts |
| `live.rs` | any | live-pass windowing, quiet-point cuts, noise gate, speech regions |
| `logging.rs` | any | file and console logging setup |
| `error.rs` | any | the crate's error type |
| `monitor.rs` | any | live waveform buckets for the UI |
| `writer.rs` | any | WAV output |
| `transcribe.rs` | any | whisper.cpp, behind a feature |
| `tone.rs` | any | laughter events from an audio tagger, the tagger behind a feature |
| `capture.rs` | Windows | one WASAPI thread per track |
| `devices.rs` | Windows | endpoint enumeration |
| `session.rs` | Windows | N tracks as one recording |

Everything in the first group is free of platform dependencies on purpose, so the parts
worth testing can be tested with synthetic data on any machine, with no sound card and no
GPU.
