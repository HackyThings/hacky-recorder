import { Channel, invoke } from "@tauri-apps/api/core";

/** How often to ask the backend for new waveform and transcript data. */
const POLL_INTERVAL_MS = 100;
/** Waveform points kept per track. At 100 points per second this is 30 seconds. */
const WAVEFORM_HISTORY = 3000;
/**
 * The gap between two segments that starts a new line for the same track.
 *
 * This is `merge::pause_break_gap()` in hacky-core — a 5 second pause, less the 0.2s of
 * padding `speech_regions` adds to each side of a region. Segments arrive anchored to
 * those padded regions, so the gap they appear to leave is 0.4s shorter than the silence
 * that actually separated them; comparing a flat 5.0 here would silently require a 5.4s
 * pause. Keep this in step with the Rust side, or the transcript would re-flow into
 * different paragraphs the moment the batch result replaces the preview.
 */
const PAUSE_BREAK_GAP_SECS = 5.0 - 2 * 0.2;
/**
 * The model the batch pass runs. Told to the backend both when a recording stops, so it
 * can start loading while the preview is still being read, and when Re-transcribe is
 * clicked, so the two agree on which model is meant.
 */
const BATCH_MODEL = "models/ggml-large-v3.bin";
/** How long the Copy button says "Copied" before going back to "Copy". */
const COPIED_FEEDBACK_MS = 1500;

type Endpoint = "input" | "output";

interface DeviceOption {
  name: string;
  endpoint: Endpoint;
  is_default: boolean;
}

interface WaveformPoint {
  min: number;
  max: number;
  rms: number;
}

interface WaveformUpdate {
  name: string;
  points: WaveformPoint[];
}

interface TranscriptLine {
  track: string;
  start_secs: number;
  end_secs: number;
  text: string;
  provisional: boolean;
}

interface Poll {
  recording: boolean;
  elapsed_secs: number;
  waveforms: WaveformUpdate[];
  lines: TranscriptLine[];
}

interface FinishedSummary {
  name: string;
  device_name: string;
  wav_path: string;
  duration_secs: number;
  silence_filled_frames: number;
  overlap_trimmed_frames: number;
}

interface StopResult {
  output_dir: string;
  tracks: FinishedSummary[];
  lines: TranscriptLine[];
}

/** One report from the batch pass, streamed while `transcribe_last` runs. */
interface BatchProgress {
  stage: "loading" | "transcribing" | "writing";
  track: string;
  fraction: number;
  tracks_done: number;
  track_count: number;
}

/** A row in the left pane, plus the waveform history the canvas draws from. */
interface Track {
  id: number;
  element: HTMLElement;
  nameInput: HTMLInputElement;
  deviceSelect: HTMLSelectElement;
  canvas: HTMLCanvasElement;
  points: WaveformPoint[];
  /**
   * The name this track was actually started under, which is the trimmed field value or a
   * generated fallback. Waveform updates come back keyed by that name, so matching on the
   * raw field value instead would silently miss every update for a row whose name was
   * blank or had surrounding whitespace.
   */
  recordingName?: string;
}

const els = {
  record: document.getElementById("record") as HTMLButtonElement,
  elapsed: document.getElementById("elapsed") as HTMLElement,
  status: document.getElementById("status") as HTMLElement,
  live: document.getElementById("live") as HTMLInputElement,
  outputDir: document.getElementById("output-dir") as HTMLInputElement,
  addTrack: document.getElementById("add-track") as HTMLButtonElement,
  tracks: document.getElementById("tracks") as HTMLElement,
  transcript: document.getElementById("transcript") as HTMLElement,
  retranscribe: document.getElementById("retranscribe") as HTMLButtonElement,
  reset: document.getElementById("reset") as HTMLButtonElement,
  copy: document.getElementById("copy") as HTMLButtonElement,
  progress: document.getElementById("progress") as HTMLElement,
  progressBar: document.getElementById("progress-bar") as HTMLElement,
  progressLabel: document.getElementById("progress-label") as HTMLElement,
  template: document.getElementById("track-template") as HTMLTemplateElement,
};

let devices: DeviceOption[] = [];
let tracks: Track[] = [];
let nextTrackId = 1;
let recording = false;
let pollTimer: number | undefined;
let transcriptLines: TranscriptLine[] = [];
let transcribeAvailable = false;

function setStatus(message: string, isError = false): void {
  els.status.textContent = message;
  els.status.classList.toggle("error", isError);
}

function formatTime(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const minutes = Math.floor(total / 60);
  const rest = total % 60;
  return `${String(minutes).padStart(2, "0")}:${String(rest).padStart(2, "0")}`;
}

/** Populate a device dropdown, grouped so inputs and outputs stay distinguishable. */
function fillDeviceSelect(select: HTMLSelectElement, preferred?: Endpoint): void {
  select.innerHTML = "";

  for (const endpoint of ["input", "output"] as Endpoint[]) {
    const group = document.createElement("optgroup");
    group.label = endpoint === "input" ? "Microphones" : "Playback (loopback)";

    const systemDefault = document.createElement("option");
    systemDefault.value = `${endpoint}:`;
    systemDefault.textContent = "System default";
    group.appendChild(systemDefault);

    for (const device of devices.filter((d) => d.endpoint === endpoint)) {
      const option = document.createElement("option");
      option.value = `${endpoint}:${device.name}`;
      option.textContent = device.is_default ? `${device.name} (default)` : device.name;
      group.appendChild(option);
    }

    select.appendChild(group);
  }

  if (preferred) {
    select.value = `${preferred}:`;
  }
}

function addTrack(name: string, preferred: Endpoint): Track {
  const fragment = els.template.content.cloneNode(true) as DocumentFragment;
  const element = fragment.querySelector(".track") as HTMLElement;
  const nameInput = element.querySelector(".track-name") as HTMLInputElement;
  const deviceSelect = element.querySelector(".track-device") as HTMLSelectElement;
  const canvas = element.querySelector(".waveform") as HTMLCanvasElement;
  const remove = element.querySelector(".remove") as HTMLButtonElement;

  nameInput.value = name;
  fillDeviceSelect(deviceSelect, preferred);

  const track: Track = {
    id: nextTrackId++,
    element,
    nameInput,
    deviceSelect,
    canvas,
    points: [],
  };

  remove.addEventListener("click", () => {
    if (recording) return;
    tracks = tracks.filter((t) => t.id !== track.id);
    element.remove();
  });

  els.tracks.appendChild(element);
  tracks.push(track);
  return track;
}

/**
 * Draw a track's waveform.
 *
 * Each point carries the minimum and maximum of its bucket, which is what gives the
 * filled shape; drawing only RMS would produce a smooth blob that hides transients.
 */
function drawWaveform(track: Track): void {
  const canvas = track.canvas;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (width === 0 || height === 0) return;

  const ratio = window.devicePixelRatio || 1;
  if (canvas.width !== width * ratio || canvas.height !== height * ratio) {
    canvas.width = width * ratio;
    canvas.height = height * ratio;
  }

  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const middle = height / 2;
  ctx.strokeStyle = "#3a3f4a";
  ctx.beginPath();
  ctx.moveTo(0, middle);
  ctx.lineTo(width, middle);
  ctx.stroke();

  if (track.points.length === 0) return;

  // Show the most recent points that fit, one pixel column each, scrolling right to left.
  const visible = track.points.slice(-Math.floor(width));
  const startX = width - visible.length;

  ctx.strokeStyle = "#5b9dff";
  ctx.beginPath();
  for (let i = 0; i < visible.length; i++) {
    const point = visible[i];
    const x = startX + i + 0.5;
    const top = middle - Math.min(1, Math.abs(point.max)) * middle;
    const bottom = middle + Math.min(1, Math.abs(point.min)) * middle;
    ctx.moveTo(x, top);
    ctx.lineTo(x, Math.max(bottom, top + 0.5));
  }
  ctx.stroke();
}

/**
 * Reset only means something when there is a transcript and nothing is recording. Copy
 * needs only the transcript: the preview is worth copying mid-recording too.
 */
function updateActionAvailability(): void {
  els.reset.disabled = recording || transcriptLines.length === 0;
  els.copy.disabled = transcriptLines.length === 0;
}

/**
 * Group the transcript into the blocks it is shown and copied as.
 *
 * A live window boundary rarely lands on a sentence boundary, so consecutive windows
 * from the same track are joined into one paragraph. Otherwise a single continuous
 * run of speech renders as a column of fragments.
 *
 * Up to a point: a pause of PAUSE_BREAK_GAP_SECS or more starts a new block even on the
 * same track, because that is a new region rather than a continuing one, and it
 * gets its own timestamp so the transcript can be scanned by time. Measured from the
 * previous segment's end to this one's start, so the gap reflects how long the silence
 * was rather than how much was said before it. Matches merge::pause_break_gap() on the
 * Rust side, so the preview and the batch transcript break in the same places.
 */
function groupBlocks(lines: TranscriptLine[]): TranscriptLine[] {
  const blocks: TranscriptLine[] = [];
  for (const line of lines) {
    const previous = blocks[blocks.length - 1];
    const continues =
      previous !== undefined &&
      previous.track === line.track &&
      previous.provisional === line.provisional &&
      line.start_secs - previous.end_secs < PAUSE_BREAK_GAP_SECS;
    if (continues) {
      previous.text = `${previous.text} ${line.text}`;
      previous.end_secs = line.end_secs;
    } else {
      blocks.push({ ...line });
    }
  }
  return blocks;
}

/**
 * The transcript as plain text, one block per paragraph, laid out the way it is on
 * screen. Plain rather than Markdown because the clipboard is most often headed for a
 * chat box or a document, where the emphasis markers would just be noise.
 */
function transcriptText(): string {
  return groupBlocks(transcriptLines)
    .map((block) => `${block.track} [${formatTime(block.start_secs)}]\n${block.text}`)
    .join("\n\n");
}

/**
 * Put text on the clipboard.
 *
 * The clipboard API is only offered on a secure origin and can still refuse, so the
 * old command is kept as the fallback: it is deprecated, but it is what every webview
 * still answers to.
 */
async function writeClipboard(text: string): Promise<void> {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return;
    } catch {
      // Fall through to the command below.
    }
  }

  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  const copied = document.execCommand("copy");
  area.remove();
  if (!copied) {
    throw new Error("the clipboard is not available");
  }
}

let copiedTimer: number | undefined;

async function copyTranscript(): Promise<void> {
  if (transcriptLines.length === 0) return;

  try {
    await writeClipboard(transcriptText());
  } catch (error) {
    setStatus(`could not copy: ${error}`, true);
    return;
  }

  // Say so on the button itself, which is where the eye is, and only briefly.
  els.copy.textContent = "Copied";
  if (copiedTimer !== undefined) {
    window.clearTimeout(copiedTimer);
  }
  copiedTimer = window.setTimeout(() => {
    els.copy.textContent = "Copy";
    copiedTimer = undefined;
  }, COPIED_FEEDBACK_MS);
}

function renderTranscript(): void {
  updateActionAvailability();

  if (transcriptLines.length === 0) {
    els.transcript.innerHTML = '<p class="empty">Nothing yet.</p>';
    return;
  }

  const atBottom =
    els.transcript.scrollHeight - els.transcript.scrollTop - els.transcript.clientHeight < 40;

  const blocks = groupBlocks(transcriptLines);

  els.transcript.innerHTML = "";
  for (const line of blocks) {
    const block = document.createElement("div");
    block.className = line.provisional ? "line provisional" : "line";

    const head = document.createElement("div");
    head.className = "line-head";

    const speaker = document.createElement("span");
    speaker.className = "speaker";
    speaker.textContent = line.track;

    const time = document.createElement("span");
    time.className = "time";
    time.textContent = formatTime(line.start_secs);

    head.append(speaker, time);

    const text = document.createElement("div");
    text.className = "text";
    text.textContent = line.text;

    block.append(head, text);
    els.transcript.appendChild(block);
  }

  // Follow along while recording, but do not yank the view if the user scrolled up.
  if (atBottom) {
    els.transcript.scrollTop = els.transcript.scrollHeight;
  }
}

async function tick(): Promise<void> {
  try {
    const state = await invoke<Poll>("poll");
    if (!state.recording) return;

    els.elapsed.textContent = formatTime(state.elapsed_secs);

    for (const update of state.waveforms) {
      const track = tracks.find((t) => t.recordingName === update.name);
      if (!track) continue;
      track.points.push(...update.points);
      if (track.points.length > WAVEFORM_HISTORY) {
        track.points.splice(0, track.points.length - WAVEFORM_HISTORY);
      }
      drawWaveform(track);
    }

    if (state.lines.length > 0) {
      transcriptLines.push(...state.lines);
      renderTranscript();
    }
  } catch (error) {
    setStatus(String(error), true);
  }
}

async function startRecording(): Promise<void> {
  const setups = tracks.map((track) => {
    const [endpoint, deviceName] = track.deviceSelect.value.split(/:(.*)/s);
    // Remember the resolved name on the row: it is the key the backend reports waveform
    // and transcript data under.
    track.recordingName = track.nameInput.value.trim() || `Track ${track.id}`;
    return {
      name: track.recordingName,
      endpoint: endpoint as Endpoint,
      device_name: deviceName || null,
    };
  });

  const names = setups.map((s) => s.name);
  if (new Set(names).size !== names.length) {
    setStatus("track names must be unique; they become file names", true);
    return;
  }

  try {
    await invoke("start_session", {
      tracks: setups,
      outputDir: els.outputDir.value.trim() || "recordings",
      prefix: "session",
      live: els.live.checked,
      // Empty means "pick the best model installed". Naming one here hard-coded the
      // weakest option and, when it was missing, failed the whole recording.
      liveModel: "",
    });
  } catch (error) {
    setStatus(String(error), true);
    return;
  }

  recording = true;
  transcriptLines = [];
  renderTranscript();
  for (const track of tracks) {
    track.points = [];
    track.nameInput.disabled = true;
    track.deviceSelect.disabled = true;
  }
  els.record.textContent = "Stop";
  els.record.classList.add("recording");
  els.addTrack.disabled = true;
  els.live.disabled = true;
  els.retranscribe.disabled = true;
  setStatus(els.live.checked ? "recording, live transcript on" : "recording");

  pollTimer = window.setInterval(tick, POLL_INTERVAL_MS);
}

async function stopRecording(): Promise<void> {
  if (pollTimer !== undefined) {
    window.clearInterval(pollTimer);
    pollTimer = undefined;
  }

  try {
    const result = await invoke<StopResult>("stop_session", {
      keepRaw: false,
      // Starts loading the batch model in the background, so Re-transcribe does not pay
      // the load when it is clicked.
      batchModel: BATCH_MODEL,
    });
    // The poll timer is already stopped, so the preview lines produced during shutdown
    // arrive with the stop result instead.
    if (result.lines.length > 0) {
      transcriptLines.push(...result.lines);
      renderTranscript();
    }
    const total = result.tracks.reduce((max, t) => Math.max(max, t.duration_secs), 0);
    setStatus(`saved ${result.tracks.length} track(s), ${formatTime(total)}, to ${result.output_dir}`);
    els.retranscribe.disabled = !transcribeAvailable;
  } catch (error) {
    setStatus(String(error), true);
  }

  recording = false;
  for (const track of tracks) {
    track.nameInput.disabled = false;
    track.deviceSelect.disabled = false;
  }
  els.record.textContent = "Record";
  els.record.classList.remove("recording");
  els.addTrack.disabled = false;
  updateActionAvailability();
  // Not unconditionally: a build without transcription support disables this at startup,
  // and re-enabling it here let the user tick a box that makes the next Record fail after
  // the session had already started.
  els.live.disabled = !transcribeAvailable;
}

/**
 * Throw away the transcript on screen and the recording it came from.
 *
 * Disabled while recording, both here and in the backend: the running session would keep
 * appending to a transcript the user believes they cleared, and the summary this drops is
 * the one stopping is about to write.
 */
async function resetTranscript(): Promise<void> {
  if (recording) return;

  try {
    await invoke("reset_transcript");
  } catch (error) {
    setStatus(String(error), true);
    return;
  }

  transcriptLines = [];
  renderTranscript();
  // Nothing left to re-transcribe: the summary it worked from is gone.
  els.retranscribe.disabled = true;
  setStatus("transcript cleared; the recordings are still on disk");
}

/** Draw one batch-pass report on the bar under the transcript header. */
function showProgress(progress: BatchProgress): void {
  els.progress.hidden = false;
  const percent = Math.round(progress.fraction * 100);

  switch (progress.stage) {
    case "loading":
      // Nothing to count while the model loads, so the bar sweeps instead.
      els.progress.classList.add("indeterminate");
      els.progressLabel.textContent = "Loading model…";
      break;
    case "transcribing":
      els.progress.classList.remove("indeterminate");
      els.progressBar.style.width = `${percent}%`;
      els.progressLabel.textContent =
        `Transcribing · ${percent}% · ${progress.tracks_done} of ${progress.track_count} track` +
        `${progress.track_count === 1 ? "" : "s"} done`;
      break;
    case "writing":
      els.progress.classList.remove("indeterminate");
      els.progressBar.style.width = "100%";
      els.progressLabel.textContent = "Writing transcript…";
      break;
  }
}

function hideProgress(): void {
  els.progress.hidden = true;
  els.progress.classList.remove("indeterminate");
  els.progressBar.style.width = "0";
  els.progressLabel.textContent = "";
}

async function retranscribe(): Promise<void> {
  els.retranscribe.disabled = true;
  els.reset.disabled = true;
  setStatus("transcribing every track in full");

  // Progress arrives over a channel while the command runs, since the command itself
  // only returns at the end.
  const onProgress = new Channel<BatchProgress>();
  onProgress.onmessage = showProgress;
  showProgress({ stage: "loading", track: "", fraction: 0, tracks_done: 0, track_count: 0 });

  try {
    const lines = await invoke<TranscriptLine[]>("transcribe_last", {
      model: BATCH_MODEL,
      formats: ["markdown"],
      onProgress,
    });
    // The batch pass replaces the live text rather than appending to it: it saw each
    // track whole, so it is strictly better informed than the windowed preview.
    transcriptLines = lines;
    renderTranscript();
    setStatus("transcript complete");
  } catch (error) {
    setStatus(String(error), true);
  } finally {
    hideProgress();
    els.retranscribe.disabled = false;
    updateActionAvailability();
  }
}

async function main(): Promise<void> {
  try {
    devices = await invoke<DeviceOption[]>("list_devices");
  } catch (error) {
    setStatus(`could not list audio devices: ${error}`, true);
  }

  try {
    transcribeAvailable = await invoke<boolean>("transcription_available");
  } catch {
    transcribeAvailable = false;
  }

  // Live transcript is on by default, but a build without transcription cannot honour it.
  if (!transcribeAvailable) {
    els.live.checked = false;
    els.live.disabled = true;
    els.live.title = "This build has no transcription support.";
  }

  // One track to start. Adding more is a click, and guessing at a second one just makes
  // something to delete.
  addTrack(`Track ${nextTrackId}`, "input");

  els.addTrack.addEventListener("click", () => addTrack(`Track ${nextTrackId}`, "input"));
  els.record.addEventListener("click", () => (recording ? stopRecording() : startRecording()));
  els.retranscribe.addEventListener("click", retranscribe);
  els.reset.addEventListener("click", resetTranscript);
  els.copy.addEventListener("click", copyTranscript);
  window.addEventListener("resize", () => tracks.forEach(drawWaveform));

  tracks.forEach(drawWaveform);
}

main();
