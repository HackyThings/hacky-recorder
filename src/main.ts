import { Channel, invoke } from "@tauri-apps/api/core";

import { type Format, highlight } from "./highlight";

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
/**
 * Below this a word is marked as one the model was unsure of. whisper.cpp's own colour
 * mode puts its red band at roughly the same place.
 */
const UNSURE_BELOW = 0.5;
/** How long after the last change the setup is written to config.toml. */
const CONFIG_SAVE_DEBOUNCE_MS = 400;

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

/** One word of a batch-transcribed segment, with the model's confidence in it. */
interface Word {
  text: string;
  start_secs: number;
  end_secs: number;
  confidence: number;
}

interface TranscriptLine {
  track: string;
  start_secs: number;
  end_secs: number;
  text: string;
  provisional: boolean;
  /** 0 to 1. The live pass has it too; only the batch pass has words. */
  confidence: number;
  /** How likely the window held no speech at all; high beside text means invented. */
  no_speech: number;
  words: Word[];
  /**
   * Set when this line is something heard on the track rather than something said on
   * it. Absent on every ordinary line, and on every transcript written before the tone
   * pass existed.
   */
  event?: "laughter";
  /** The event's score, 0 to 1. Only meaningful beside `event`. */
  peak?: number;
  /** Which laugh class scored highest. Carried so exports keep it. */
  class?: string;
}

interface Poll {
  recording: boolean;
  paused: boolean;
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
  stem: string;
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

/** What is saved to config.toml. Field names are the file's. */
interface AppConfig {
  session: { output_dir: string; live_transcript: boolean };
  tracks: { name: string; endpoint: Endpoint; device_name: string }[];
}

/** What loading the config produced, and anything worth saying about the file. */
interface LoadedConfig {
  config: AppConfig;
  warning: string | null;
}

/** One past session found in the output folder. */
interface SessionInfo {
  stem: string;
  started_at: string;
  /** The name it was given, or null: the row shows the start time then. */
  name: string | null;
  tracks: { name: string; device_name: string }[];
  /** `<stem>.json` exists: the session can be opened and renamed. */
  has_transcript: boolean;
  /** Only `<stem>.md` exists (the command line's default): re-transcribe to open it. */
  has_markdown: boolean;
  needs_recovery: boolean;
  wavs_present: boolean;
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
  /**
   * A saved device that was not present when the setup loaded. The row shows the system
   * default meanwhile, but the name is kept so a save does not erase it — plug the
   * device back in and the next launch finds it again. Cleared once the user picks
   * something else for the row.
   */
  missingDevice?: { endpoint: Endpoint; name: string };
}

const els = {
  record: document.getElementById("record") as HTMLButtonElement,
  pause: document.getElementById("pause") as HTMLButtonElement,
  elapsed: document.getElementById("elapsed") as HTMLElement,
  status: document.getElementById("status") as HTMLElement,
  live: document.getElementById("live") as HTMLInputElement,
  outputDir: document.getElementById("output-dir") as HTMLInputElement,
  addTrack: document.getElementById("add-track") as HTMLButtonElement,
  tracks: document.getElementById("tracks") as HTMLElement,
  transcript: document.getElementById("transcript") as HTMLElement,
  transcriptTitle: document.getElementById("transcript-title") as HTMLElement,
  search: document.getElementById("search") as HTMLInputElement,
  searchCount: document.getElementById("search-count") as HTMLElement,
  retranscribe: document.getElementById("retranscribe") as HTMLButtonElement,
  reset: document.getElementById("reset") as HTMLButtonElement,
  copy: document.getElementById("copy") as HTMLButtonElement,
  viewAs: document.getElementById("view-as") as HTMLButtonElement,
  progress: document.getElementById("progress") as HTMLElement,
  progressBar: document.getElementById("progress-bar") as HTMLElement,
  progressLabel: document.getElementById("progress-label") as HTMLElement,
  cancel: document.getElementById("cancel") as HTMLButtonElement,
  sessionsSection: document.getElementById("sessions-section") as HTMLDetailsElement,
  sessions: document.getElementById("sessions") as HTMLElement,
  sessionsCount: document.getElementById("sessions-count") as HTMLElement,
  sessionMenu: document.getElementById("session-menu") as HTMLElement,
  sessionRename: document.getElementById("session-rename") as HTMLButtonElement,
  sessionDelete: document.getElementById("session-delete") as HTMLButtonElement,
  confirmDialog: document.getElementById("confirm-dialog") as HTMLDialogElement,
  confirmTitle: document.getElementById("confirm-title") as HTMLElement,
  confirmBody: document.getElementById("confirm-body") as HTMLElement,
  confirmCancel: document.getElementById("confirm-cancel") as HTMLButtonElement,
  confirmOk: document.getElementById("confirm-ok") as HTMLButtonElement,
  archiveOpen: document.getElementById("archive-open") as HTMLButtonElement,
  archiveDialog: document.getElementById("archive-dialog") as HTMLDialogElement,
  archiveList: document.getElementById("archive-list") as HTMLElement,
  archiveClose: document.getElementById("archive-close") as HTMLButtonElement,
  formatDialog: document.getElementById("format-dialog") as HTMLDialogElement,
  formatTabs: Array.from(document.querySelectorAll<HTMLButtonElement>(".format-tab")),
  formatBody: document.getElementById("format-body") as HTMLElement,
  formatCopy: document.getElementById("format-copy") as HTMLButtonElement,
  formatSave: document.getElementById("format-save") as HTMLButtonElement,
  formatClose: document.getElementById("format-close") as HTMLButtonElement,
  template: document.getElementById("track-template") as HTMLTemplateElement,
};

let devices: DeviceOption[] = [];
let tracks: Track[] = [];
let nextTrackId = 1;
let recording = false;
let paused = false;
let transcribing = false;
let pollTimer: number | undefined;
let transcriptLines: TranscriptLine[] = [];
let transcribeAvailable = false;
/** The session the transcript pane is showing: just recorded, or opened from the list. */
let subject: { stem: string; outputDir: string; name?: string } | undefined;
/** Whether the subject's WAVs are on disk, which is what a re-transcribe needs. */
let subjectHasAudio = false;
let sessions: SessionInfo[] = [];
/** One rename, archive, restore or delete at a time; a second click waits its turn. */
let sessionBusy = false;
/** The row the context menu was opened over, while it is open. */
let menuTarget: { info: SessionInfo; label: HTMLElement } | undefined;
/** The folder the archive dialog was opened for, so every action in it targets the same one. */
let archiveDir = "";
let searchQuery = "";
let formatShown: Format = "markdown";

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
    scheduleConfigSave();
  });
  nameInput.addEventListener("change", scheduleConfigSave);
  deviceSelect.addEventListener("change", () => {
    // A choice made by hand replaces whatever was saved, present or not.
    track.missingDevice = undefined;
    scheduleConfigSave();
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

/* Config ------------------------------------------------------------------------- */

/**
 * The live setting as loaded, kept for builds without transcription: they force the
 * checkbox off, and saving that would turn the preview off for the build that has it.
 */
let savedLiveTranscript = true;

/** The setup as it stands in the window, in config.toml's shape. */
function currentConfig(): AppConfig {
  return {
    session: {
      output_dir: els.outputDir.value.trim() || "recordings",
      live_transcript: transcribeAvailable ? els.live.checked : savedLiveTranscript,
    },
    tracks: tracks.map((track) => {
      const [endpoint, deviceName] = track.deviceSelect.value.split(/:(.*)/s);
      // A device that was saved but is not plugged in right now is still the device
      // this row is for.
      const kept =
        !deviceName && track.missingDevice?.endpoint === endpoint ? track.missingDevice.name : "";
      return {
        name: track.nameInput.value.trim() || nextTrackName(),
        endpoint: endpoint as Endpoint,
        device_name: deviceName || kept,
      };
    }),
  };
}

/** The lowest "Track N" no row is using. Loaded setups can hold any numbers. */
function nextTrackName(): string {
  const used = new Set(tracks.map((track) => track.nameInput.value.trim()));
  let n = 1;
  while (used.has(`Track ${n}`)) n++;
  return `Track ${n}`;
}

let configSaveTimer: number | undefined;

/** Write the setup soon. Debounced, because a select fires on every arrow key. */
function scheduleConfigSave(): void {
  if (configSaveTimer !== undefined) {
    window.clearTimeout(configSaveTimer);
  }
  configSaveTimer = window.setTimeout(() => {
    configSaveTimer = undefined;
    void saveConfig();
  }, CONFIG_SAVE_DEBOUNCE_MS);
}

async function saveConfig(): Promise<void> {
  try {
    await invoke("save_config", { config: currentConfig() });
  } catch (error) {
    // Worth knowing, not worth interrupting anything over.
    console.warn("could not save config.toml:", error);
  }
}

/** Rebuild the track rows and fields from a saved setup. */
function applyConfig(config: AppConfig): void {
  els.outputDir.value = config.session.output_dir;
  savedLiveTranscript = config.session.live_transcript;
  if (transcribeAvailable) {
    els.live.checked = config.session.live_transcript;
  }

  for (const track of tracks) {
    track.element.remove();
  }
  tracks = [];

  const missing: string[] = [];
  for (const saved of config.tracks) {
    const track = addTrack(saved.name, saved.endpoint);
    if (saved.device_name) {
      const wanted = `${saved.endpoint}:${saved.device_name}`;
      const exists = Array.from(track.deviceSelect.options).some((o) => o.value === wanted);
      if (exists) {
        track.deviceSelect.value = wanted;
      } else {
        // The endpoint is unplugged or renamed. Falling back silently would record the
        // wrong device without a word, so the row is kept but the fact is said — and
        // the name is remembered, so the setup survives the device being away.
        track.missingDevice = { endpoint: saved.endpoint, name: saved.device_name };
        missing.push(`${saved.name} (${saved.device_name})`);
      }
    }
  }
  if (tracks.length === 0) {
    addTrack(nextTrackName(), "input");
  }
  if (missing.length > 0) {
    setStatus(`saved device not found, using the system default for: ${missing.join(", ")}`);
  }
}

/* Transcript --------------------------------------------------------------------- */

/**
 * Reset only means something when there is a transcript and nothing is recording. The
 * rest need only the transcript: the preview is worth copying and searching mid-recording.
 */
function updateActionAvailability(): void {
  const empty = transcriptLines.length === 0;
  els.reset.disabled = recording || transcribing || empty;
  els.copy.disabled = empty;
  els.viewAs.disabled = empty;
  els.search.disabled = empty;
  els.retranscribe.disabled =
    recording || transcribing || !transcribeAvailable || subject === undefined || !subjectHasAudio;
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
      previous.event === undefined &&
      line.event === undefined &&
      previous.track === line.track &&
      previous.provisional === line.provisional &&
      line.start_secs - previous.end_secs < PAUSE_BREAK_GAP_SECS;
    if (continues) {
      previous.text = `${previous.text} ${line.text}`;
      previous.end_secs = line.end_secs;
      previous.words = previous.words.concat(line.words);
    } else {
      blocks.push({ ...line, words: [...line.words] });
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
    .map((block) => {
      // Something heard rather than said. Given the same "Speaker [time]\ntext" shape as
      // a line, it would read — to a person or to whatever is handed this next — as if
      // the track had said the word "laughs". Parentheses make it an aside instead.
      if (block.event !== undefined) {
        const score = block.peak === undefined ? "" : `, ${block.peak.toFixed(2)}`;
        return `(${block.track} laughs${score}) [${formatTime(block.start_secs)}]`;
      }
      return `${block.track} [${formatTime(block.start_secs)}]\n${block.text}`;
    })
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

const flashTimers = new Map<HTMLButtonElement, { timer: number; label: string }>();

/**
 * Say what just happened on the button itself, which is where the eye is, and briefly.
 *
 * The label to go back to is whatever the button said before the first flash, so a
 * second click while one is still showing cannot leave "Saved" there for good.
 */
function flash(button: HTMLButtonElement, message: string): void {
  const previous = flashTimers.get(button);
  const label = previous?.label ?? button.textContent ?? "";
  if (previous !== undefined) {
    window.clearTimeout(previous.timer);
  }

  button.textContent = message;
  const timer = window.setTimeout(() => {
    button.textContent = label;
    flashTimers.delete(button);
  }, COPIED_FEEDBACK_MS);
  flashTimers.set(button, { timer, label });
}

/** Copy, and say so on the button. */
async function copyWithFeedback(button: HTMLButtonElement, text: string): Promise<void> {
  try {
    await writeClipboard(text);
  } catch (error) {
    setStatus(`could not copy: ${error}`, true);
    return;
  }
  flash(button, "Copied");
}

async function copyTranscript(): Promise<void> {
  if (transcriptLines.length === 0) return;
  await copyWithFeedback(els.copy, transcriptText());
}

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Wrap every match of the search query in `<mark>`. Returns nodes, never HTML strings. */
function withMatches(text: string): (Node | string)[] {
  if (!searchQuery) return [text];
  const pattern = new RegExp(escapeRegExp(searchQuery), "gi");
  const parts: (Node | string)[] = [];
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    const index = match.index ?? 0;
    if (index > last) parts.push(text.slice(last, index));
    const mark = document.createElement("mark");
    mark.textContent = match[0];
    parts.push(mark);
    last = index + match[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return parts;
}

/**
 * Render a block's text. With word scores, each word is its own span so the ones the
 * model was unsure of can be marked; without them (the live preview, older files) it is
 * one run of text.
 */
function renderText(block: TranscriptLine, into: HTMLElement): void {
  if (block.words.length === 0) {
    into.append(...withMatches(block.text));
    return;
  }

  block.words.forEach((word, index) => {
    const span = document.createElement("span");
    if (word.confidence < UNSURE_BELOW) {
      span.className = "unsure";
      span.title = `${Math.round(word.confidence * 100)}% sure`;
    }
    span.append(...withMatches(word.text));
    into.appendChild(span);
    if (index < block.words.length - 1) {
      into.append(" ");
    }
  });
}

/** Turn a speaker label into an input; Enter or blur applies, Escape abandons. */
function startRename(speakerEl: HTMLElement, from: string): void {
  if (recording || transcribing) return;

  const input = document.createElement("input");
  input.type = "text";
  input.className = "speaker-input";
  input.value = from;
  input.spellcheck = false;
  speakerEl.replaceWith(input);
  input.focus();
  input.select();

  let done = false;
  const finish = async (apply: boolean) => {
    if (done) return;
    done = true;
    const to = input.value.trim();
    if (apply && to && to !== from) {
      await renameSpeaker(from, to);
    }
    renderTranscript();
  };
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") void finish(true);
    if (event.key === "Escape") void finish(false);
  });
  input.addEventListener("blur", () => void finish(true));
}

async function renameSpeaker(from: string, to: string): Promise<void> {
  if (transcriptLines.some((line) => line.track === to)) {
    setStatus(`there is already a speaker called ${to}`, true);
    return;
  }

  // The files on disk first, so the window never shows a name the transcript does not
  // have. A preview with nothing written yet has no files to rewrite, which is fine.
  if (subject) {
    try {
      await invoke("rename_speaker", { from, to });
    } catch (error) {
      setStatus(String(error), true);
      return;
    }
  }

  for (const line of transcriptLines) {
    if (line.track === from) line.track = to;
  }
  for (const track of tracks) {
    if (track.recordingName === from) track.recordingName = to;
  }
  setStatus(`renamed ${from} to ${to}`);
}

function renderTranscript(): void {
  updateActionAvailability();

  if (transcriptLines.length === 0) {
    els.transcript.innerHTML = '<p class="empty">Nothing yet.</p>';
    els.searchCount.textContent = "";
    return;
  }

  const atBottom =
    els.transcript.scrollHeight - els.transcript.scrollTop - els.transcript.clientHeight < 40;

  let blocks = groupBlocks(transcriptLines);
  if (searchQuery) {
    const needle = searchQuery.toLowerCase();
    blocks = blocks.filter(
      (block) =>
        block.text.toLowerCase().includes(needle) || block.track.toLowerCase().includes(needle),
    );
    const matches = blocks.reduce(
      (count, block) =>
        count + (block.text.toLowerCase().split(needle).length - 1),
      0,
    );
    els.searchCount.textContent = `${matches} match${matches === 1 ? "" : "es"}`;
  } else {
    els.searchCount.textContent = "";
  }

  els.transcript.innerHTML = "";
  if (blocks.length === 0) {
    els.transcript.innerHTML = '<p class="empty">No matches.</p>';
    return;
  }

  for (const line of blocks) {
    if (line.event !== undefined) {
      const heard = document.createElement("div");
      heard.className = "line event";
      const score =
        line.peak === undefined ? "" : ` (${line.peak.toFixed(2)})`;
      heard.textContent = `${line.track} laughs${score}`;
      heard.title =
        "Heard by the audio tagger on this track. Most laughter does not follow " +
        "anything funny, and quiet laughter is missed entirely.";
      const time = document.createElement("span");
      time.className = "time";
      time.textContent = formatTime(line.start_secs);
      heard.appendChild(time);
      els.transcript.appendChild(heard);
      continue;
    }

    const block = document.createElement("div");
    block.className = line.provisional ? "line provisional" : "line";

    const head = document.createElement("div");
    head.className = "line-head";

    const speaker = document.createElement("button");
    speaker.className = "speaker link";
    speaker.title = "Rename this speaker";
    speaker.append(...withMatches(line.track));
    speaker.addEventListener("click", () => startRename(speaker, line.track));

    const time = document.createElement("span");
    time.className = "time";
    time.textContent = formatTime(line.start_secs);

    head.append(speaker, time);

    const text = document.createElement("div");
    text.className = "text";
    renderText(line, text);

    block.append(head, text);
    els.transcript.appendChild(block);
  }

  // Follow along while recording, but do not yank the view if the user scrolled up.
  if (atBottom && !searchQuery) {
    els.transcript.scrollTop = els.transcript.scrollHeight;
  }
}

/* Format viewer ------------------------------------------------------------------ */

/** Which render is the latest one asked for; an older one landing later is dropped. */
let formatRequest = 0;

async function showFormat(format: Format): Promise<void> {
  formatShown = format;
  const request = ++formatRequest;
  for (const tab of els.formatTabs) {
    tab.classList.toggle("active", tab.dataset.format === format);
  }
  els.formatBody.textContent = "Rendering…";
  try {
    const text = await invoke<string>("render_transcript", {
      lines: transcriptLines,
      format,
      title: subjectTitle(),
    });
    // Two quick tab clicks send two renders; only the one for the tab now shown may
    // paint, whichever order they return in.
    if (request !== formatRequest) return;
    els.formatBody.innerHTML = highlight(format, text);
  } catch (error) {
    if (request !== formatRequest) return;
    els.formatBody.textContent = String(error);
  }
}

function openFormatDialog(): void {
  if (transcriptLines.length === 0) return;
  els.formatDialog.showModal();
  void showFormat(formatShown);
}

async function copyFormat(): Promise<void> {
  // From the rendered text, not the highlighted HTML.
  await copyWithFeedback(els.formatCopy, els.formatBody.textContent ?? "");
}

/**
 * Write the format now shown to a file, wherever the user says.
 *
 * The native dialog opens where the last save landed. Nothing is sent from here but the
 * lines and which format they are wanted in: the file is rendered and written by the
 * same code that writes a session's own transcripts.
 */
async function saveFormat(): Promise<void> {
  if (transcriptLines.length === 0) return;
  els.formatSave.disabled = true;
  try {
    // The title is also the suggested file name, so a renamed session saves under its
    // name; the backend makes it safe for a file name.
    const path = await invoke<string | null>("save_transcript_as", {
      lines: transcriptLines,
      format: formatShown,
      title: subjectTitle(),
    });
    // Null is the dialog being dismissed, which needs no comment.
    if (path === null) return;
    flash(els.formatSave, "Saved");
    setStatus(`saved ${path}`);
  } catch (error) {
    setStatus(`could not save: ${error}`, true);
  } finally {
    els.formatSave.disabled = false;
  }
}

/* Sessions ----------------------------------------------------------------------- */

/** The folder the list is read from, as the box says, with the default filled in. */
function outputDir(): string {
  return els.outputDir.value.trim() || "recordings";
}

function sessionWhen(info: SessionInfo): string {
  const date = new Date(info.started_at);
  if (Number.isNaN(date.getTime())) return info.stem;
  return date.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** What a row calls its session: the name it was given, or when it started. */
function sessionLabel(info: SessionInfo): string {
  return info.name ?? sessionWhen(info);
}

/**
 * What the transcript pane's session is called wherever a person reads it: the
 * Markdown heading, and the file name Save… suggests.
 */
function subjectTitle(): string {
  return subject?.name ?? subject?.stem ?? "transcript";
}

/**
 * One row of a session list. The label is returned separately so a rename can swap it
 * for an input in place, and the badge strip so each list can add its own buttons. Only
 * text goes in, never markup: a name is whatever was typed.
 */
function sessionRow(info: SessionInfo): {
  row: HTMLElement;
  label: HTMLElement;
  badges: HTMLElement;
} {
  const row = document.createElement("div");
  row.className = "session";

  const label = document.createElement("div");
  label.className = info.name ? "session-name" : "session-when";
  label.textContent = sessionLabel(info);
  row.title = info.name ? `${info.stem}\n${sessionWhen(info)}` : info.stem;

  const trackNames = info.tracks.map((t) => t.name).join(", ");
  const meta = document.createElement("div");
  meta.className = "session-tracks";
  // With a name on the first line, the time moves down beside the tracks.
  meta.textContent = info.name ? `${sessionWhen(info)} · ${trackNames}` : trackNames;
  meta.title = info.tracks.map((t) => `${t.name}: ${t.device_name}`).join("\n");

  const badges = document.createElement("div");
  badges.className = "session-badges";
  row.append(label, meta, badges);
  return { row, label, badges };
}

function sessionBadges(info: SessionInfo, badges: HTMLElement): void {
  if (!info.needs_recovery && !info.wavs_present) {
    badges.appendChild(badge("no audio", ""));
  }
  if (info.has_transcript) {
    badges.appendChild(badge("transcript", "good"));
  } else if (info.has_markdown) {
    badges.appendChild(badge("markdown only", "warn"));
  } else if (info.wavs_present) {
    badges.appendChild(badge("not transcribed", "warn"));
  }
}

function renderSessions(): void {
  els.sessions.innerHTML = "";
  els.sessionsCount.textContent = sessions.length === 0 ? "" : String(sessions.length);

  if (sessions.length === 0) {
    els.sessions.innerHTML = '<p class="empty">No sessions in this folder yet.</p>';
    return;
  }

  for (const info of sessions) {
    const { row, label, badges } = sessionRow(info);
    if (subject?.stem === info.stem) row.classList.add("open");
    if (recording || transcribing) row.classList.add("disabled");

    if (info.needs_recovery) {
      const recover = document.createElement("button");
      recover.className = "small";
      recover.textContent = "Recover";
      recover.title = "Rebuild the WAV files from the raw stream this session left behind";
      recover.addEventListener("click", (event) => {
        event.stopPropagation();
        void recoverSession(info);
      });
      badges.appendChild(recover);
    }
    sessionBadges(info, badges);

    row.addEventListener("click", () => void openSession(info));
    row.addEventListener("contextmenu", (event) => openSessionMenu(event, info, label));
    els.sessions.appendChild(row);
  }
}

function badge(text: string, kind: string): HTMLElement {
  const el = document.createElement("span");
  el.className = kind ? `badge ${kind}` : "badge";
  el.textContent = text;
  return el;
}

async function refreshSessions(): Promise<void> {
  try {
    sessions = await invoke<SessionInfo[]>("list_sessions", { outputDir: outputDir() });
  } catch (error) {
    sessions = [];
    console.warn("could not list sessions:", error);
  }
  renderSessions();
}

async function openSession(info: SessionInfo): Promise<void> {
  if (recording || transcribing) return;
  if (!info.wavs_present && !info.has_transcript) {
    setStatus("that session has neither audio nor a transcript to open", true);
    return;
  }

  try {
    const lines = await invoke<TranscriptLine[]>("open_session", {
      outputDir: outputDir(),
      stem: info.stem,
    });
    subject = { stem: info.stem, outputDir: outputDir(), name: info.name ?? undefined };
    subjectHasAudio = info.wavs_present;
    transcriptLines = lines;
    searchQuery = "";
    els.search.value = "";
    els.transcriptTitle.textContent = sessionLabel(info);
    renderTranscript();
    renderSessions();
    const label = sessionLabel(info);
    if (info.has_transcript) {
      setStatus(`opened ${label}`);
    } else if (info.has_markdown) {
      setStatus(
        `opened ${label}; its transcript is Markdown only, Re-transcribe to load it here`,
      );
    } else {
      setStatus(`opened ${label}; no transcript yet, Re-transcribe will make one`);
    }
  } catch (error) {
    setStatus(String(error), true);
  }
}

async function recoverSession(info: SessionInfo): Promise<void> {
  if (recording || transcribing) return;
  setStatus(`recovering ${sessionLabel(info)}…`);
  try {
    const written = await invoke<string[]>("recover_session", {
      outputDir: outputDir(),
      stem: info.stem,
    });
    setStatus(`recovered ${written.length} track(s) for ${sessionLabel(info)}`);
  } catch (error) {
    setStatus(String(error), true);
  }
  await refreshSessions();
}

/* Session menu, rename, delete ---------------------------------------------------- */

/** Show Rename / Delete… for a row, at the pointer, kept inside the window. */
function openSessionMenu(event: MouseEvent, info: SessionInfo, label: HTMLElement): void {
  // The rename box keeps the browser's own menu: cut, copy, paste.
  if (event.target instanceof HTMLInputElement) return;
  event.preventDefault();
  event.stopPropagation();
  if (recording || transcribing || sessionBusy) return;

  menuTarget = { info, label };
  const menu = els.sessionMenu;
  menu.hidden = false;
  const { width, height } = menu.getBoundingClientRect();
  menu.style.left = `${Math.max(0, Math.min(event.clientX, window.innerWidth - width - 4))}px`;
  menu.style.top = `${Math.max(0, Math.min(event.clientY, window.innerHeight - height - 4))}px`;
  els.sessionRename.focus();
}

function closeSessionMenu(): void {
  if (els.sessionMenu.hidden) return;
  els.sessionMenu.hidden = true;
  menuTarget = undefined;
}

/**
 * Ask before something destructive. Resolves to whether the user said yes. The buttons
 * close the dialog themselves through `method="dialog"`; Escape closes it too, leaving
 * the return value as it was, which is why it is cleared first.
 */
function confirmAction(title: string, body: string, okLabel: string): Promise<boolean> {
  els.confirmTitle.textContent = title;
  els.confirmBody.textContent = body;
  els.confirmOk.textContent = okLabel;
  els.confirmDialog.returnValue = "";
  return new Promise((resolve) => {
    els.confirmDialog.addEventListener(
      "close",
      () => resolve(els.confirmDialog.returnValue === "ok"),
      { once: true },
    );
    els.confirmDialog.showModal();
    // Enter must never be the destructive answer.
    els.confirmCancel.focus();
  });
}

/** Turn a row's label into an input; Enter or blur applies, Escape abandons. */
function startSessionRename(info: SessionInfo, label: HTMLElement): void {
  if (recording || transcribing || sessionBusy) return;

  const input = document.createElement("input");
  input.type = "text";
  input.className = "session-name-input";
  input.value = info.name ?? "";
  input.placeholder = sessionWhen(info);
  input.maxLength = 120;
  input.spellcheck = false;
  // The row opens on click; a click to place the caret must not.
  input.addEventListener("click", (event) => event.stopPropagation());
  label.replaceWith(input);
  input.focus();
  input.select();

  let done = false;
  const finish = async (apply: boolean) => {
    if (done) return;
    done = true;
    if (apply && input.value.trim() !== (info.name ?? "")) {
      await renameSession(info, input.value);
    }
    await refreshSessions();
  };
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") void finish(true);
    if (event.key === "Escape") void finish(false);
  });
  input.addEventListener("blur", () => void finish(true));
}

async function renameSession(info: SessionInfo, raw: string): Promise<void> {
  sessionBusy = true;
  try {
    const name = await invoke<string | null>("rename_session", {
      outputDir: outputDir(),
      stem: info.stem,
      name: raw,
    });
    if (subject?.stem === info.stem) {
      subject.name = name ?? undefined;
      els.transcriptTitle.textContent = subject.name ?? subject.stem;
    }
    setStatus(name ? `renamed to ${name}` : "name cleared");
  } catch (error) {
    setStatus(String(error), true);
  } finally {
    sessionBusy = false;
  }
}

/** Delete from the list, which is to say move into the archive. */
async function archiveSession(info: SessionInfo): Promise<void> {
  if (recording || transcribing || sessionBusy) return;
  const label = sessionLabel(info);
  const ok = await confirmAction(
    `Delete "${label}"?`,
    "It moves to the archive, where it can be restored or deleted for good.",
    "Delete",
  );
  if (!ok) return;

  sessionBusy = true;
  try {
    await invoke("archive_session", { outputDir: outputDir(), stem: info.stem });
    if (subject?.stem === info.stem) {
      // The backend has already let go of it; this is the window's half of a reset.
      transcriptLines = [];
      subject = undefined;
      subjectHasAudio = false;
      els.transcriptTitle.textContent = "";
      renderTranscript();
    }
    setStatus(`archived ${label}`);
  } catch (error) {
    setStatus(String(error), true);
  } finally {
    sessionBusy = false;
  }
  await refreshSessions();
}

/* Archive ------------------------------------------------------------------------ */

async function openArchive(): Promise<void> {
  if (recording || transcribing) return;
  archiveDir = outputDir();
  els.archiveDialog.showModal();
  await refreshArchive();
}

async function refreshArchive(): Promise<void> {
  let archived: SessionInfo[] = [];
  try {
    archived = await invoke<SessionInfo[]>("list_archived_sessions", { outputDir: archiveDir });
  } catch (error) {
    setStatus(String(error), true);
  }
  renderArchive(archived);
}

/** Archived rows can be restored or deleted for good, and nothing else: no opening. */
function renderArchive(archived: SessionInfo[]): void {
  els.archiveList.innerHTML = "";
  if (archived.length === 0) {
    els.archiveList.innerHTML = '<p class="empty">Nothing archived.</p>';
    return;
  }

  for (const info of archived) {
    const { row, badges } = sessionRow(info);
    row.classList.add("archived");
    if (info.needs_recovery) badges.appendChild(badge("needs recovery", "warn"));
    sessionBadges(info, badges);

    const restore = document.createElement("button");
    restore.className = "small";
    restore.textContent = "Unarchive";
    restore.title = "Put it back in the session list";
    restore.addEventListener("click", () => void unarchiveSession(info));

    const remove = document.createElement("button");
    remove.className = "small danger";
    remove.textContent = "Delete permanently";
    remove.addEventListener("click", () => void deleteArchivedSession(info));

    badges.append(restore, remove);
    els.archiveList.appendChild(row);
  }
}

async function unarchiveSession(info: SessionInfo): Promise<void> {
  if (sessionBusy) return;
  sessionBusy = true;
  try {
    await invoke("unarchive_session", { outputDir: archiveDir, stem: info.stem });
    setStatus(`restored ${sessionLabel(info)}`);
  } catch (error) {
    setStatus(String(error), true);
  } finally {
    sessionBusy = false;
  }
  await refreshArchive();
  await refreshSessions();
}

async function deleteArchivedSession(info: SessionInfo): Promise<void> {
  if (sessionBusy) return;
  const label = sessionLabel(info);
  const ok = await confirmAction(
    `Delete "${label}" permanently?`,
    "Every file of this session is removed from disk. This cannot be undone.",
    "Delete permanently",
  );
  if (!ok) return;

  sessionBusy = true;
  try {
    await invoke("delete_archived_session", { outputDir: archiveDir, stem: info.stem });
    setStatus(`deleted ${label}`);
  } catch (error) {
    setStatus(String(error), true);
  } finally {
    sessionBusy = false;
  }
  await refreshArchive();
  await refreshSessions();
}

/* Recording ---------------------------------------------------------------------- */

async function tick(): Promise<void> {
  try {
    const state = await invoke<Poll>("poll");
    if (!state.recording) return;

    els.elapsed.textContent = formatTime(state.elapsed_secs);
    if (state.paused !== paused) {
      paused = state.paused;
      showPaused();
    }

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

function showPaused(): void {
  els.pause.textContent = paused ? "Resume" : "Pause";
  els.record.classList.toggle("paused", paused);
  if (paused) {
    setStatus("paused — recording silence until resumed");
  } else if (recording) {
    setStatus(els.live.checked ? "recording, live transcript on" : "recording");
  }
}

async function togglePause(): Promise<void> {
  if (!recording) return;
  // The poll is the only thing that sets `paused`: flipping it here as well raced a
  // poll already in flight, which carried the old state back and flickered the button.
  // The next tick, at most 100 ms away, reflects the change.
  els.pause.disabled = true;
  try {
    await invoke(paused ? "resume_session" : "pause_session");
  } catch (error) {
    setStatus(String(error), true);
  } finally {
    els.pause.disabled = false;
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

  // The setup that is about to record is the one worth keeping.
  await saveConfig();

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
  paused = false;
  subject = undefined;
  subjectHasAudio = false;
  transcriptLines = [];
  searchQuery = "";
  els.search.value = "";
  els.transcriptTitle.textContent = "";
  renderTranscript();
  renderSessions();
  for (const track of tracks) {
    track.points = [];
    track.nameInput.disabled = true;
    track.deviceSelect.disabled = true;
  }
  els.record.textContent = "Stop";
  els.record.classList.add("recording");
  els.pause.hidden = false;
  els.pause.textContent = "Pause";
  els.addTrack.disabled = true;
  els.archiveOpen.disabled = true;
  els.live.disabled = true;
  els.outputDir.disabled = true;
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
    subject = { stem: result.stem, outputDir: result.output_dir };
    subjectHasAudio = true;
    els.transcriptTitle.textContent = result.stem;
    // The poll timer is already stopped, so the preview lines produced during shutdown
    // arrive with the stop result instead.
    if (result.lines.length > 0) {
      transcriptLines.push(...result.lines);
    }
    const total = result.tracks.reduce((max, t) => Math.max(max, t.duration_secs), 0);
    setStatus(`saved ${result.tracks.length} track(s), ${formatTime(total)}, to ${result.output_dir}`);
  } catch (error) {
    setStatus(String(error), true);
  }

  recording = false;
  paused = false;
  for (const track of tracks) {
    track.nameInput.disabled = false;
    track.deviceSelect.disabled = false;
  }
  els.record.textContent = "Record";
  els.record.classList.remove("recording", "paused");
  els.pause.hidden = true;
  els.addTrack.disabled = false;
  els.archiveOpen.disabled = false;
  els.outputDir.disabled = false;
  // Not unconditionally: a build without transcription support disables this at startup,
  // and re-enabling it here let the user tick a box that makes the next Record fail after
  // the session had already started.
  els.live.disabled = !transcribeAvailable;
  renderTranscript();
  await refreshSessions();
}

/**
 * Throw away the transcript on screen and the recording it came from.
 *
 * Disabled while recording, both here and in the backend: the running session would keep
 * appending to a transcript the user believes they cleared, and the summary this drops is
 * the one stopping is about to write.
 */
async function resetTranscript(): Promise<void> {
  if (recording || transcribing) return;

  try {
    await invoke("reset_transcript");
  } catch (error) {
    setStatus(String(error), true);
    return;
  }

  transcriptLines = [];
  subject = undefined;
  subjectHasAudio = false;
  els.transcriptTitle.textContent = "";
  renderTranscript();
  renderSessions();
  setStatus("transcript cleared; the recordings are still on disk");
}

/* Batch pass --------------------------------------------------------------------- */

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
  els.cancel.disabled = false;
  els.cancel.textContent = "Cancel";
}

async function retranscribe(): Promise<void> {
  if (transcribing || subject === undefined) return;
  transcribing = true;
  updateActionAvailability();
  // The archive dialog would hide the progress bar and Cancel, and every action in it
  // is refused while the pass runs anyway.
  els.archiveOpen.disabled = true;
  renderSessions();
  setStatus("transcribing every track in full");

  // Progress arrives over a channel while the command runs, since the command itself
  // only returns at the end.
  const onProgress = new Channel<BatchProgress>();
  onProgress.onmessage = showProgress;
  showProgress({ stage: "loading", track: "", fraction: 0, tracks_done: 0, track_count: 0 });

  try {
    const lines = await invoke<TranscriptLine[] | null>("transcribe_last", {
      model: BATCH_MODEL,
      formats: ["markdown", "json"],
      onProgress,
    });
    if (lines === null) {
      // Cancelled. Whatever was on screen stays: the live preview, or the previous batch.
      setStatus("re-transcribe cancelled, current text kept");
    } else {
      // The batch pass replaces the live text rather than appending to it: it saw each
      // track whole, so it is strictly better informed than the windowed preview.
      transcriptLines = lines;
      setStatus("transcript complete");
    }
  } catch (error) {
    setStatus(String(error), true);
  } finally {
    transcribing = false;
    els.archiveOpen.disabled = false;
    hideProgress();
    renderTranscript();
    await refreshSessions();
  }
}

async function cancelTranscribe(): Promise<void> {
  if (!transcribing) return;
  els.cancel.disabled = true;
  els.cancel.textContent = "Cancelling…";
  try {
    await invoke("cancel_transcribe");
  } catch (error) {
    setStatus(String(error), true);
  }
}

/* Startup ------------------------------------------------------------------------ */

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

  // The last setup, or one track to start with. Adding more is a click, and guessing at
  // a second one just makes something to delete.
  try {
    const loaded = await invoke<LoadedConfig>("load_config");
    applyConfig(loaded.config);
    if (loaded.warning) {
      // Said after applyConfig, which may have set a milder status of its own: a file
      // that could not be used is the thing to know.
      setStatus(loaded.warning, true);
    }
  } catch (error) {
    console.warn("could not load config.toml:", error);
    addTrack(nextTrackName(), "input");
  }

  els.addTrack.addEventListener("click", () => {
    addTrack(nextTrackName(), "input");
    scheduleConfigSave();
  });
  els.live.addEventListener("change", scheduleConfigSave);
  els.outputDir.addEventListener("change", () => {
    scheduleConfigSave();
    void refreshSessions();
  });
  els.record.addEventListener("click", () => (recording ? stopRecording() : startRecording()));
  els.pause.addEventListener("click", togglePause);
  els.retranscribe.addEventListener("click", retranscribe);
  els.cancel.addEventListener("click", cancelTranscribe);
  els.reset.addEventListener("click", resetTranscript);
  els.copy.addEventListener("click", copyTranscript);
  els.viewAs.addEventListener("click", openFormatDialog);
  els.formatClose.addEventListener("click", () => els.formatDialog.close());
  els.formatCopy.addEventListener("click", copyFormat);
  els.formatSave.addEventListener("click", () => void saveFormat());
  for (const tab of els.formatTabs) {
    tab.addEventListener("click", () => void showFormat(tab.dataset.format as Format));
  }
  els.search.addEventListener("input", () => {
    searchQuery = els.search.value.trim();
    renderTranscript();
  });

  // The Archive… button sits inside the <summary>; a click there would also fold the
  // list, so the default is stopped.
  els.archiveOpen.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    void openArchive();
  });
  els.archiveClose.addEventListener("click", () => els.archiveDialog.close());
  els.sessionRename.addEventListener("click", () => {
    const target = menuTarget;
    closeSessionMenu();
    if (target) startSessionRename(target.info, target.label);
  });
  els.sessionDelete.addEventListener("click", () => {
    const target = menuTarget;
    closeSessionMenu();
    if (target) void archiveSession(target.info);
  });
  // The menu goes away on anything that is not a click inside it: a click elsewhere,
  // Escape, the list scrolling under it, the window moving or losing focus.
  document.addEventListener(
    "pointerdown",
    (event) => {
      if (!els.sessionMenu.contains(event.target as Node)) closeSessionMenu();
    },
    true,
  );
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeSessionMenu();
  });
  document.addEventListener("scroll", closeSessionMenu, true);
  window.addEventListener("blur", closeSessionMenu);
  window.addEventListener("resize", () => {
    closeSessionMenu();
    tracks.forEach(drawWaveform);
  });

  tracks.forEach(drawWaveform);
  renderTranscript();
  await refreshSessions();
}

main();
