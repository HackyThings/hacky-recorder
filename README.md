# hacky-recorder

Record as many audio endpoints as you like at once, each on its own named track, then
transcribe the speech on each track locally. Nothing is uploaded anywhere.

Built for Windows, where you want your microphone endpoint and whatever is rendering to
your output endpoint captured as separate tracks rather than mixed into one file you can
never pull apart again.

## Why separate tracks

Most transcription tools take a single mixed recording and try to split it back into
labelled sources afterwards, a process called diarization. It infers those labels from the
signal, and it infers them worst exactly where it matters most: when two sources overlap in
time, or when two voices sit in a similar range.

This captures each source on its own endpoint, so a track's label is a fact about where the
audio came from rather than a conclusion drawn from how it sounds. Overlapping audio
survives, because each track is transcribed independently and the results are merged by
timestamp.

## What it does

- **Any number of tracks.** One, or ten. Each gets a name, and that name becomes both the
  file name and the track label in the transcript.
- **Any endpoint per track.** A microphone, or a playback device captured through loopback.
- **Live waveforms** while recording.
- **Streams to disk continuously.** Losing power forty minutes in costs a couple of
  seconds, not the session. A `recover` command rebuilds anything an interrupted run left
  behind.
- **Local transcription** through whisper.cpp on your own GPU.
- **Laughter events, optionally.** A second local model listens to each finished track
  and notes where it heard laughing, as timed events beside the words. Off by default;
  see [research/tone](research/tone) for what it detects and what it misses.
- **A shared clock across tracks**, maintained against wall time rather than by counting
  samples, so tracks that line up at the start still line up an hour later.

## Requirements

Recording needs only:

- Windows 10 or 11 (capture is built on WASAPI)
- Rust 1.85 or newer with the MSVC toolchain (the workspace is edition 2024)
- Node.js, to build the desktop app's window. Not needed for the command line tool

Transcription compiles whisper.cpp, which additionally needs:

- **cmake** (`winget install Kitware.CMake`)
- **Ninja** (`winget install Ninja-build.Ninja`), because ggml's Vulkan shader generator
  does not build under the Visual Studio generator
- **LLVM** (`winget install LLVM.LLVM`), for the libclang that generates the bindings
- a GPU SDK: **Vulkan** (`winget install KhronosGroup.VulkanSDK`) or the CUDA Toolkit
- a whisper.cpp GGML model, see below

`scripts\build-transcribe.ps1` checks for all of these, imports the MSVC environment that
Ninja needs, and tells you exactly what is missing if anything is.

You do not have to install any of it by hand. See the next section.

## Quick start

On a machine that has just cloned this repository, run:

```
run.bat
```

The first run sets the machine up before it launches anything: it checks for Rust and
Node and offers to install whatever is missing through winget, installs the frontend
dependencies, downloads the transcription models, and builds the app. Later runs find
everything already in place and go straight to the window.

Nothing large is committed to this repository — no model weights, no `node_modules`, no
compiled output — so this step is what turns a fresh clone into a working install. It is
safe to run again at any time; every step checks before it acts. `run.bat setup` re-runs
it on its own, and `run.bat menu` opens the maintenance menu.

If the transcription prerequisites are missing and you would rather not install several
gigabytes of SDK, setup builds a recorder without transcription and says so. Install them
later and run `run.bat setup` again.

To build the app yourself instead:

```powershell
.\scripts\setup.ps1                      # prerequisites, dependencies, models, build
.\scripts\build-app.ps1                  # just the build; -NoTranscribe skips whisper.cpp
```

Track rows on the left, transcript on the right. Add as many tracks as you like, name
them, and point each at any input or output endpoint. **Pause** keeps the recording
running but writes silence until **Resume**, so the file stays on the wall clock and the
timestamps stay true. **Copy** puts the transcript on the clipboard as plain text, live
preview included. **Re-transcribe in full** runs the batch pass over every track and shows
its progress as it goes, with a **Cancel** beside the bar; the batch model starts loading
in the background the moment a recording stops, so by the time it is clicked the wait is
mostly the transcription itself. Words the model was unsure of get a dotted underline,
with the score on hover.

**View as…** shows the same transcript as Markdown, SRT or JSON without writing anything.
The search box filters the transcript to matching lines. Clicking a speaker's name renames
it, in the transcript files and the session manifest; the audio files keep their names.

Under the track rows, **Sessions** lists every past session in the output folder. Click
one to open its transcript; a session that was interrupted shows **Recover**, which
rebuilds its WAVs, and a session with audio but no transcript just needs Re-transcribe.

Right-click a session for **Rename** and **Delete**. A name replaces the start time on
the row, becomes the transcript's title, and is the file name **Save…** suggests. Delete
moves the session's files into `archive/` under the output folder rather than removing
them; **Archive…** lists what is there, with **Unarchive** to put a session back and
**Delete permanently** to remove its files from disk.

Or the command line:

```bash
cargo run -p hacky-cli -- devices        # see what endpoints exist
cargo run -p hacky-cli -- record         # record, press Enter to stop
```

Name the tracks and choose endpoints:

```bash
cargo run -p hacky-cli -- record \
  --mic-name "Track 1"      --mic-device "Microphone" \
  --loopback-name "Track 2" --loopback-device "Headphones"
```

Rebuild a session that was interrupted:

```bash
cargo run -p hacky-cli -- recover recordings/session_2026-01-01_120000.session.json
```

## Configuration

The desktop app remembers its setup in `config.toml` in the working directory: the
tracks (name, endpoint, device), the output folder, and the live-transcript checkbox. It
writes the file itself whenever something changes and once more when Record is pressed,
and reads it back on the next launch, so there is nothing to retype. A saved device that
is no longer plugged in falls back to the system default and says so in the status line.

`config.example.toml` shows the shape, with placeholder device names. The real file is
gitignored, since endpoint names and output paths carry machine-specific detail. The
command line tool does not read it; it takes flags.

## Wear headphones

This is the one thing that matters. Loopback taps the output stream digitally, before it
reaches a transducer, so with headphones the separation between tracks is perfect. Through
loudspeakers the microphone endpoint picks up the output stream as well, both tracks carry
the same audio, and the advantage over diarization disappears.

## Limitations

- **Windows only.** Loopback capture is built directly on WASAPI.
- **One endpoint is one track.** An application that mixes several sources down to a
  single output stream does so before the operating system sees it, so everything on that
  endpoint lands on one track. Splitting a mixed track back apart needs diarization, which
  is out of scope.

## Transcription

Two models, doing two different jobs:

```powershell
.\scripts\models.ps1                        # download large-v3 and base.en
.\scripts\build-transcribe.ps1              # or -Backend cuda
```

`models.ps1` also maintains them. It records the size and ETag of each download in a
manifest beside the files, which is what makes update checking possible, since the models
carry no version of their own:

```powershell
.\scripts\models.ps1 -Check     # is anything outdated?
.\scripts\models.ps1 -Update    # fetch what changed upstream
.\scripts\models.ps1 -Verify    # is anything on disk truncated?
.\scripts\models.ps1 -Force     # re-download regardless
```

Downloads resume rather than restart, which matters for a 3 GB file.

Then:

```bash
hacky-recorder record --live --transcribe
```

`--live` runs `base.en` over short windows while you record, printing provisional lines
prefixed by track name and appending them to a `.live.md` file as they arrive, so an
interrupted run still leaves a transcript.

`--transcribe` runs `large-v3` over each complete track once recording stops, and that
result is the transcript worth keeping. Whisper conditions on the text it has already
produced, so a whole track in one pass beats the same audio in windows. Pass
`--formats markdown,srt,json` to write more than one.

The batch pass decodes two tracks at once by default, each on a decode state of its own
sharing one copy of the model. On a GPU the decoder is what takes the time, and it leaves
the device mostly idle between tokens, so a second track fills the gaps rather than
competing: on a twenty minute two track session that took the pass from 94 s to 68 s.
`--parallel 1` restores the sequential pass. Each track is decoded whole on a fresh state
either way, so the words are the same whichever way it runs.

Windows are cut at quiet points rather than on a fixed timer, and windows below a noise
gate are never sent to the model, because Whisper reliably invents speech when handed
silence and a loopback track is silent most of the time.

### Confidence in the JSON

The JSON transcript carries a score for every segment and every word. The desktop app
always writes `<stem>.json` beside the Markdown, because the session list opens it.

```json
{
  "speaker": "Track 1",
  "start_secs": 12.4,
  "end_secs": 15.1,
  "text": "example words here",
  "confidence": 0.93,
  "no_speech": 0.02,
  "words": [
    { "text": "example", "start_secs": 12.4, "end_secs": 12.9, "confidence": 0.99 },
    { "text": "words", "start_secs": 12.9, "end_secs": 13.3, "confidence": 0.81 },
    { "text": "here", "start_secs": 13.3, "end_secs": 15.1, "confidence": 0.98 }
  ]
}
```

A word's `confidence` is the lowest probability among the tokens that make it up; a
segment's is the geometric mean of its words; `no_speech` is the model's estimate that
the window held no speech at all. These are Whisper's own token probabilities at the
temperature that succeeded, which is a confidence, not a measured accuracy — nothing here
has been scored against a reference transcript yet. See [FUTURE.md](FUTURE.md) for the
harness that would.

## Future work

[FUTURE.md](FUTURE.md) lists the deferred features with enough research behind each to
decide on later.

## Architecture

The interesting parts are documented in [ARCHITECTURE.md](ARCHITECTURE.md): keeping tracks
aligned when every device runs on its own clock, and staying correct when a loopback
endpoint simply stops producing audio.

## License

MIT
