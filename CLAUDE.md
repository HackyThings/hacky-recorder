# hacky-recorder

Record several audio endpoints at once on Windows, each as its own named track, then
transcribe the speech on each track locally.

**This repository is PUBLIC.** Read the hygiene rules before writing anything to it.

## What it is

Windows has two kinds of audio endpoint, and this records any number of either, at the
same time, on one shared clock:

- an **input** endpoint (a microphone) is recorded directly
- an **output** endpoint (speakers or headphones) is recorded through WASAPI loopback,
  which taps the audio digitally on its way out

Because each track comes from its own endpoint, the label on every segment is known from
where it was captured rather than inferred from how it sounds. Transcripts are labeled
without diarization, and audio that overlaps in time stays legible because each source
lands on a different track.

## Layout

```
crates/hacky-core/     the library. no UI, no Tauri
  timeline.rs          placing packets on a wall clock. the heart of the project
  stream.rs            streaming tracks to disk + crash recovery
  capture.rs           one WASAPI thread per track
  devices.rs           endpoint enumeration
  monitor.rs           live waveform data for the UI
  resample.rs          downmix + rate conversion
  merge.rs             interleaving per-track transcripts
  live.rs              live-pass windowing, quiet-point cuts, speech regions
  transcribe.rs        whisper.cpp, feature-gated
  tone.rs              laughter events from an audio tagger, feature-gated
  writer.rs            WAV output
  session.rs           running N tracks as one recording
crates/hacky-cli/      thin command line front end
src-tauri/             the desktop app
  src/lib.rs           the commands the window calls
  src/config.rs        config.toml load/save
  src/sessions.rs      the session list, session names, and the archive
src/                   the window itself, TypeScript
  main.ts              all of the UI logic
  highlight.ts         syntax colouring for the format viewer
  styles.css
```

`timeline.rs`, `merge.rs`, `monitor.rs`, `resample.rs`, `live.rs` and `writer.rs` carry no
platform dependencies, so their tests run anywhere. `tone.rs` is split: the tagger is
behind its feature, the windowing and episode logic are not, so they are tested with
synthetic scores and no model. `capture.rs`, `devices.rs` and `session.rs` are
`#[cfg(windows)]`.

## Commands

```bash
cargo test                              # unit tests, no audio hardware needed
cargo clippy --all-targets -- -D warnings
cargo fmt
cargo run -p hacky-cli -- devices       # list endpoints
cargo run -p hacky-cli -- record        # record until Enter
cargo run -p hacky-cli -- recover <manifest.session.json>
```

Transcription is behind a feature because it compiles whisper.cpp. Do not invoke cargo
directly for it; use the script, which imports the MSVC environment and checks the
prerequisites:

```powershell
.\scripts\setup.ps1                          # first-time setup: prerequisites, deps, models, build
.\scripts\build-transcribe.ps1               # the CLI, vulkan (default)
.\scripts\build-transcribe.ps1 -Backend cuda
.\scripts\build-transcribe.ps1 -Clean        # after changing generator or backend
.\scripts\build-transcribe.ps1 -Tone         # add laughter detection to the CLI
.\scripts\build-app.ps1                      # the desktop app (NOT plain cargo, see below)
.\scripts\build-app.ps1 -Tone                # add laughter detection to the app
.\scripts\tone-model.ps1                     # the audio tagger, for laughter events
.\scripts\models.ps1                          # download what is missing
.\scripts\models.ps1 -Check                   # is anything outdated?
.\scripts\models.ps1 -Update                  # fetch what changed upstream
.\scripts\models.ps1 -Verify                  # is anything truncated?
```

Four things have to be present, and each fails in a way that does not name itself:

- **libclang** (LLVM), or bindgen panics with "Unable to find libclang"
- **VULKAN_SDK**, or the build script panics asking for the Vulkan SDK
- **cmake and Ninja on PATH**. The Visual Studio generator cannot build ggml's
  `vulkan-shaders-gen`, so Ninja is required
- **the MSVC environment**, which Ninja does not supply for itself. The script imports it
  from `VsDevCmd.bat` and then clears `CMAKE_GENERATOR_INSTANCE`, which that import sets
  and which Ninja rejects outright

There is a fifth, subtler prerequisite. ggml's shader generator nests build directories
deep, and CMake's compiler probe adds roughly 75 characters on top. From a repository under
`Desktop` that lands at 259 characters against a 260 limit, and cl.exe reports "cannot open
program database" rather than anything about path length. The scripts build into a short
target directory (`%USERPROFILE%\.hb`) to buy back the difference, so **the binaries are not
under `target\`**.

A CMake cache remembers its generator, so switching generators against an existing build
directory fails with an error that looks unrelated. That is what `-Clean` is for.

**Never build the desktop app with plain `cargo build`.** A bare cargo build leaves Tauri in
development mode, so the window opens on a dev server that is not running and shows
"localhost refused to connect". Only the Tauri CLI sets the flags that embed the built
frontend, which is what `build-app.ps1` runs.

## Design rules

**The timeline is append-only.** Placement extends the track or trims the *incoming*
packet. Nothing already emitted is ever revised. That is what allows the sink to be a file
rather than a buffer, which is what makes a crash cheap. Do not add anything that rewrites
history.

**Nothing waits in memory for the stop button.** Audio streams to disk continuously as
headerless `f32` mono at the endpoint's native rate, with a JSON manifest beside it. A WAV
would need its length written on close, which is exactly what a crash gets wrong.

**Capture polls, it does not wait on events.** An event-driven loopback stream stops
signalling while the endpoint is idle, which is precisely when nothing is rendering to it.
Polling makes silence indistinguishable from any other state, and the timeline
reconstructs the gap from timestamps.

**Laughter is an observation, never a verdict.** The tone pass reports that laughing was
heard on a track, when, and how strongly. It never says anything was funny. The transcript
carries a legend with the two things that would otherwise be misread: most laughter does
not follow humour, and quiet laughter is missed entirely, so absence is weak evidence.
Every threshold comes from `research/tone/`; do not retune one without repeating that work.

**Two transcription passes.** A live pass over short windows for immediate feedback, then
an authoritative batch pass over each complete track once recording stops. Whisper
conditions on text it has already produced, so a whole track in one pass beats the same
audio in slices. The batch result replaces the live text.

**A pause is recorded as silence.** The capture loop zeroes every packet while paused,
at the same spot it zeroes the driver's silent buffers, so the timeline stays continuous
and the file stays on the wall clock. Do not cut paused time out; that needs an offset in
every track's placement and breaks the one invariant the timeline exists to keep.

**Every track decodes on a fresh state.** Reusing a whisper state for the next track
changed that track's words, measured, even with the carried prompt cleared. A state per
track makes the transcript independent of track order and worker count.

**Tests must not need a sound card or a GPU.** Anything worth testing belongs in the
platform-free modules and gets exercised with synthetic data.

**Log to disk.** Debug level goes to `logs/`, info to the console. The failures that matter
here are timing and device problems that only appear in a real session and cannot be
reproduced on demand, so the log is often the only evidence.

## Public repo hygiene

Check every one of these before committing, and again before any push:

- No absolute paths containing a home directory or account name
- No machine names, account handles, or email addresses
- No audio endpoint names that identify specific hardware or its owner
- No API keys, tokens, or anything resembling a credential
- No real `config.toml`. Only `config.example.toml` is committed
- No recordings, transcripts, model weights, or log files

`config.toml` holds anything machine-specific — the desktop app writes it itself, with
the endpoint names it was pointed at. The committed template is `config.example.toml`,
with placeholder names only.

## Pushing

`/origin` commits and pushes; `/origin local` holds the commit back. It runs the scrub
gate in `.claude/skills/origin/SKILL.md` first, and that gate is what protects this repo,
because publishing is irreversible in practice: anything pushed can be cloned and cached
before it is deleted. Never skip it, and never push work you have not verified builds.

`.claude/` and `Launch-Claude.bat` are gitignored and deliberately never published: they
are how this machine is set up to work on the project, not part of the project. They are
present locally, so the scrub gate above still runs; a fresh clone simply will not have
them, and nothing in the build or the tests depends on them.
