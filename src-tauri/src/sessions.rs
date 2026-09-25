//! The session list, session names, and the archive.
//!
//! A session is a flat set of sibling files sharing a stem in the output folder: the
//! manifest, one WAV per track (and a raw stream per track until a clean stop removes
//! it), and whichever transcript formats have been written. Nothing here reads audio.
//! The manifest is the index — it is the one file every session has — so a folder is
//! scanned for manifests, and moving or deleting a session means moving or deleting every
//! file of its stem.
//!
//! Deleting from the window moves the set into `archive/` under the output folder, where
//! it can be restored or deleted for good. The scan is not recursive, so the archive is
//! invisible to the main list, and the same scan pointed at the subfolder lists the
//! archive.

use std::path::Path;
use std::sync::atomic::Ordering;

use serde::Serialize;
use tauri::State;

use hacky_core::stream::{self, SessionManifest};

use crate::{AppState, BatchSubject};

/// Subfolder of the output folder that deleted sessions are moved to.
pub const ARCHIVE_DIR: &str = "archive";
/// Longest name a session can be given. It becomes a Markdown heading and a suggested
/// file name, and neither wants a paragraph.
const MAX_NAME_CHARS: usize = 120;

/// One session found in a folder.
#[derive(Debug, Clone, Serialize)]
pub struct SessionInfo {
    pub stem: String,
    pub started_at: String,
    /// The name the user gave it, if any. The window shows the start time otherwise.
    pub name: Option<String>,
    pub tracks: Vec<SessionTrackInfo>,
    /// `<stem>.json` exists, so the session can be opened without transcribing.
    pub has_transcript: bool,
    /// `<stem>.md` exists. Without the JSON — the command line writes Markdown alone by
    /// default — the window cannot open or rename it, only re-transcribe it.
    pub has_markdown: bool,
    /// A raw stream file is still beside the manifest: the session did not stop cleanly
    /// (or was kept on purpose) and the WAVs may be missing or short.
    pub needs_recovery: bool,
    /// Every track's WAV is present, so the session can be transcribed.
    pub wavs_present: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SessionTrackInfo {
    pub name: String,
    pub device_name: String,
}

/// Refuse anything that could not be a stem this program wrote.
///
/// A stem is `sanitize(prefix)_YYYY-MM-DD_HHMMSS`: alphanumerics, `-` and `_` only. It
/// arrives from the window and is joined onto a path, so this is what keeps a stem from
/// naming a file outside the folder — `/`, `\`, `:` and `.` are all refused, and `..`
/// with them.
pub fn validate_stem(stem: &str) -> Result<(), String> {
    let plain = !stem.is_empty()
        && stem
            .chars()
            .all(|c| c.is_alphanumeric() || c == '-' || c == '_');
    if plain {
        Ok(())
    } else {
        Err(format!("{stem:?} is not a session"))
    }
}

fn manifest_file_name(stem: &str) -> String {
    format!("{stem}{}", stream::MANIFEST_SUFFIX)
}

/// Every file of one session, by name, the manifest last.
///
/// Membership is "starts with the stem and the next character is `.` or `_`": that is
/// `<stem>.session.json`, `<stem>.json`, `<stem>.md`, `<stem>.srt`, `<stem>.live.md`,
/// `<stem>_<track>.wav` and `<stem>_<track>.f32`, plus a `<stem>.session.tmp` left by an
/// interrupted manifest write. The boundary is what keeps one stem from sweeping up
/// another that merely begins the same way. Directories are skipped; a folder that does
/// not exist has no files.
///
/// The manifest goes last because it is what lists the session: whatever is done to the
/// files in this order, a failure partway leaves the session listed where it was.
fn session_files(dir: &Path, stem: &str) -> Result<Vec<String>, String> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("could not read {}: {error}", dir.display())),
    };

    let mut files = Vec::new();
    for entry in entries.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let belongs = name
            .strip_prefix(stem)
            .is_some_and(|rest| rest.starts_with('.') || rest.starts_with('_'));
        if !belongs || !entry.file_type().is_ok_and(|kind| kind.is_file()) {
            continue;
        }
        files.push(name);
    }
    files.sort();

    let manifest_name = manifest_file_name(stem);
    if let Some(index) = files.iter().position(|name| *name == manifest_name) {
        let manifest = files.remove(index);
        files.push(manifest);
    }
    Ok(files)
}

/// Move a session's file set from one folder to another. Returns how many files moved.
///
/// Nothing is overwritten: `fs::rename` on Windows replaces an existing destination
/// without a word, so every destination is checked before the first file moves. A
/// failure partway — a WAV held open by a player, a crash — leaves the session listed in
/// the source folder with files missing, because the manifest moves last; running the
/// same operation again moves what is left, since files already across are no longer in
/// the source and so are not in the list.
fn move_session(from: &Path, to: &Path, stem: &str) -> Result<usize, String> {
    validate_stem(stem)?;
    let files = session_files(from, stem)?;
    if !files.contains(&manifest_file_name(stem)) {
        return Err(format!("there is no session {stem} in {}", from.display()));
    }

    std::fs::create_dir_all(to)
        .map_err(|error| format!("could not create {}: {error}", to.display()))?;
    for name in &files {
        if to.join(name).exists() {
            return Err(format!(
                "{name} is already in {}; nothing was moved",
                to.display()
            ));
        }
    }
    for name in &files {
        std::fs::rename(from.join(name), to.join(name)).map_err(|error| {
            format!(
                "could not move {name}: {error}; if a program has it open, close it and try again"
            )
        })?;
    }
    Ok(files.len())
}

/// Remove a session's file set from a folder. Returns how many files were removed.
///
/// The manifest goes last, for the same reason it moves last. A file already gone is not
/// an error.
fn delete_session_files(dir: &Path, stem: &str) -> Result<usize, String> {
    validate_stem(stem)?;
    let files = session_files(dir, stem)?;
    if !files.contains(&manifest_file_name(stem)) {
        return Err(format!("there is no session {stem} in {}", dir.display()));
    }

    let mut removed = 0;
    for name in &files {
        match std::fs::remove_file(dir.join(name)) {
            Ok(()) => removed += 1,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "could not delete {name}: {error}; if a program has it open, close it and try again"
                ));
            }
        }
    }
    Ok(removed)
}

/// Trim a name as typed, and treat an empty one as "no name".
///
/// A control character is refused rather than stripped: a line break would split the
/// Markdown heading the name becomes, and nobody types one into a name on purpose.
fn normalize_name(raw: &str) -> Result<Option<String>, String> {
    let name = raw.trim();
    if name.is_empty() {
        return Ok(None);
    }
    if name.chars().any(char::is_control) {
        return Err("a session name cannot contain line breaks or control characters".into());
    }
    if name.chars().count() > MAX_NAME_CHARS {
        return Err(format!(
            "a session name can be at most {MAX_NAME_CHARS} characters"
        ));
    }
    Ok(Some(name.to_string()))
}

/// Write a name into a session's manifest. `None` clears it. The write is atomic, see
/// [`SessionManifest::write`]; nothing else about the session is touched.
fn set_session_name(dir: &Path, stem: &str, name: Option<String>) -> Result<(), String> {
    validate_stem(stem)?;
    let path = SessionManifest::path_for(dir, stem);
    let mut manifest = SessionManifest::read(&path).map_err(|e| e.to_string())?;
    // `write` names the file after the stem inside the manifest. One that disagrees with
    // its own file name would be written out as a second session rather than updated.
    if manifest.stem != stem {
        return Err(format!(
            "the manifest for {stem} says it is {}; not touching it",
            manifest.stem
        ));
    }
    if manifest.name == name {
        return Ok(());
    }
    manifest.name = name;
    manifest.write(dir).map_err(|e| e.to_string())?;
    Ok(())
}

/// Every session in one folder, newest first.
///
/// A session is a manifest. It is written before any audio exists, so it is the one file
/// every session has, whatever else happened to it. The scan does not descend, which is
/// what keeps the archive out of the main list.
fn scan_sessions(dir: &Path) -> Result<Vec<SessionInfo>, String> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        // A folder that does not exist yet has no sessions; that is not an error.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("could not read {}: {error}", dir.display())),
    };

    let mut sessions = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            continue;
        };
        // Suffix, not extension: the transcript is `<stem>.json` too.
        if !name.ends_with(stream::MANIFEST_SUFFIX) {
            continue;
        }
        let manifest = match SessionManifest::read(&path) {
            Ok(manifest) => manifest,
            Err(error) => {
                tracing::warn!(path = %path.display(), %error, "skipping unreadable manifest");
                continue;
            }
        };

        let subject = BatchSubject::from_manifest(&manifest, dir);
        sessions.push(SessionInfo {
            has_transcript: subject.transcript_path().exists(),
            has_markdown: subject.transcript_path().with_extension("md").exists(),
            needs_recovery: manifest
                .tracks
                .iter()
                .any(|track| dir.join(&track.raw_file).exists()),
            wavs_present: !subject.tracks.is_empty()
                && subject.tracks.iter().all(|track| track.wav_path.exists()),
            tracks: manifest
                .tracks
                .iter()
                .map(|track| SessionTrackInfo {
                    name: track.name.clone(),
                    device_name: track.device_name.clone(),
                })
                .collect(),
            stem: manifest.stem,
            started_at: manifest.started_at,
            name: manifest.name,
        });
    }

    // Newest first by the manifest's own clock; the stem breaks ties and orders any
    // manifest with an unreadable time. A name does not move a row.
    sessions.sort_by(|a, b| {
        b.started_at
            .cmp(&a.started_at)
            .then_with(|| b.stem.cmp(&a.stem))
    });
    Ok(sessions)
}

/// Nothing that moves or rewrites session files runs while a recording or a batch pass
/// could be writing beside them.
fn ensure_idle(state: &AppState, doing: &str) -> Result<(), String> {
    if state
        .session
        .lock()
        .map_err(|_| "state is poisoned")?
        .is_some()
    {
        return Err(format!("stop the recording before {doing}"));
    }
    if state.transcribing.load(Ordering::Relaxed) {
        return Err(format!(
            "wait for the transcription to finish before {doing}"
        ));
    }
    Ok(())
}

/// Every session in the output folder, newest first.
#[tauri::command]
pub fn list_sessions(output_dir: String) -> Result<Vec<SessionInfo>, String> {
    scan_sessions(Path::new(&output_dir))
}

/// Every session in the output folder's archive, newest first.
#[tauri::command]
pub fn list_archived_sessions(output_dir: String) -> Result<Vec<SessionInfo>, String> {
    scan_sessions(&Path::new(&output_dir).join(ARCHIVE_DIR))
}

/// Give a session a name, or clear it with an empty one. Returns the name as stored.
///
/// Only the manifest changes. File names stay as they are, and a transcript already on
/// disk keeps its heading until the next batch pass rewrites it.
#[tauri::command]
pub fn rename_session(
    state: State<'_, AppState>,
    output_dir: String,
    stem: String,
    name: String,
) -> Result<Option<String>, String> {
    ensure_idle(&state, "renaming a session")?;
    let name = normalize_name(&name)?;
    set_session_name(Path::new(&output_dir), &stem, name.clone())?;

    // The subject too, so the next batch pass writes the new heading.
    if let Some(subject) = state
        .subject
        .lock()
        .map_err(|_| "state is poisoned")?
        .as_mut()
    {
        if subject.stem == stem {
            subject.name = name.clone();
        }
    }

    tracing::info!(stem, name = ?name, "session renamed");
    Ok(name)
}

/// Move a session into the archive, where it can be restored or deleted for good.
#[tauri::command]
pub fn archive_session(
    state: State<'_, AppState>,
    output_dir: String,
    stem: String,
) -> Result<(), String> {
    ensure_idle(&state, "deleting a session")?;
    let dir = Path::new(&output_dir);
    let moved = move_session(dir, &dir.join(ARCHIVE_DIR), &stem)?;

    // If it was the one the transcript pane shows, the pane now points at files that are
    // not there. Compared on the stem alone: the subject's folder was captured when it
    // was opened, and the folder box may have changed since.
    let was_open = {
        let mut subject = state.subject.lock().map_err(|_| "state is poisoned")?;
        let open = subject.as_ref().is_some_and(|subject| subject.stem == stem);
        if open {
            *subject = None;
        }
        open
    };
    if was_open {
        *state.live.lock().map_err(|_| "state is poisoned")? = None;
    }

    tracing::info!(stem, files = moved, "session archived");
    Ok(())
}

/// Move a session out of the archive, back into the output folder.
#[tauri::command]
pub fn unarchive_session(
    state: State<'_, AppState>,
    output_dir: String,
    stem: String,
) -> Result<(), String> {
    ensure_idle(&state, "restoring a session")?;
    let dir = Path::new(&output_dir);
    let moved = move_session(&dir.join(ARCHIVE_DIR), dir, &stem)?;
    tracing::info!(stem, files = moved, "session restored from the archive");
    Ok(())
}

/// Remove an archived session from disk. Only the archive: a session still in the output
/// folder has to be deleted from the list first, which is what puts it here.
#[tauri::command]
pub fn delete_archived_session(
    state: State<'_, AppState>,
    output_dir: String,
    stem: String,
) -> Result<(), String> {
    ensure_idle(&state, "deleting a session for good")?;
    let removed = delete_session_files(&Path::new(&output_dir).join(ARCHIVE_DIR), &stem)?;
    tracing::info!(stem, files = removed, "archived session deleted");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;

    use hacky_core::stream::TrackManifest;

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    /// A fresh directory per test, so tests can run in parallel.
    fn scratch() -> PathBuf {
        let index = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hacky-recorder-sessions-test-{}-{index}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// A session with one track, its WAV, and two transcript formats. Returns the file
    /// names it made, sorted.
    fn fake_session(dir: &Path, stem: &str, name: Option<&str>) -> Vec<String> {
        SessionManifest {
            stem: stem.into(),
            started_at: "2026-01-01T00:00:00".into(),
            name: name.map(str::to_string),
            tracks: vec![TrackManifest {
                name: "A".into(),
                device_name: "test".into(),
                sample_rate: 16_000,
                raw_file: format!("{stem}_A.f32"),
                format: "f32le-mono".into(),
            }],
        }
        .write(dir)
        .unwrap();

        let mut names = vec![
            format!("{stem}_A.wav"),
            format!("{stem}.json"),
            format!("{stem}.md"),
        ];
        for name in &names {
            fs::write(dir.join(name), b"").unwrap();
        }
        names.push(manifest_file_name(stem));
        names.sort();
        names
    }

    /// The plain files in a folder, sorted. A folder that does not exist has none.
    fn names_in(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = match fs::read_dir(dir) {
            Ok(entries) => entries
                .flatten()
                .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_file()))
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect(),
            Err(_) => Vec::new(),
        };
        names.sort();
        names
    }

    fn sorted(mut names: Vec<String>) -> Vec<String> {
        names.sort();
        names
    }

    #[test]
    fn session_files_stops_at_the_stem_boundary() {
        let dir = scratch();
        let mine = fake_session(&dir, "x", None);
        fake_session(&dir, "xy", None);
        fs::write(dir.join("x-1.json"), b"").unwrap();
        fs::create_dir(dir.join("x_dir")).unwrap();

        let files = session_files(&dir, "x").unwrap();
        assert_eq!(files.last().map(String::as_str), Some("x.session.json"));
        assert_eq!(sorted(files), mine);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_files_of_a_missing_folder_is_empty() {
        let dir = scratch().join("nowhere");
        assert_eq!(session_files(&dir, "x").unwrap(), Vec::<String>::new());
    }

    #[test]
    fn a_stem_with_path_characters_is_rejected() {
        for bad in [
            "",
            ".",
            "..",
            "../config",
            r"..\x",
            "a/b",
            "a b",
            "a.session",
        ] {
            assert!(validate_stem(bad).is_err(), "{bad:?} should be refused");
        }
        assert!(validate_stem("session_2026-01-02_030405").is_ok());
        assert!(validate_stem("Ünïcode_2026-01-02_030405").is_ok());
    }

    #[test]
    fn archiving_moves_every_file_and_the_lists_follow() {
        let dir = scratch();
        let archive = dir.join(ARCHIVE_DIR);
        let stem = "session_2026-01-02_030405";
        let mine = fake_session(&dir, stem, Some("Alpha"));

        let moved = move_session(&dir, &archive, stem).unwrap();
        assert_eq!(moved, mine.len());
        assert_eq!(names_in(&dir), Vec::<String>::new());
        assert_eq!(names_in(&archive), mine);

        assert!(scan_sessions(&dir).unwrap().is_empty());
        let listed = scan_sessions(&archive).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].stem, stem);
        assert_eq!(listed[0].name.as_deref(), Some("Alpha"));
        assert!(listed[0].has_transcript);
        assert!(listed[0].wavs_present);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unarchiving_puts_the_set_back() {
        let dir = scratch();
        let archive = dir.join(ARCHIVE_DIR);
        let stem = "session_2026-01-02_030405";
        let mine = fake_session(&dir, stem, Some("Alpha"));

        move_session(&dir, &archive, stem).unwrap();
        move_session(&archive, &dir, stem).unwrap();
        assert_eq!(names_in(&dir), mine);
        assert_eq!(names_in(&archive), Vec::<String>::new());
        assert_eq!(
            scan_sessions(&dir).unwrap()[0].name.as_deref(),
            Some("Alpha")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_partial_move_is_finished_by_running_it_again() {
        let dir = scratch();
        let archive = dir.join(ARCHIVE_DIR);
        let stem = "session_2026-01-02_030405";
        let mine = fake_session(&dir, stem, None);

        // The crash: one file across, the manifest still at home.
        fs::create_dir_all(&archive).unwrap();
        let wav = format!("{stem}_A.wav");
        fs::rename(dir.join(&wav), archive.join(&wav)).unwrap();

        let listed = scan_sessions(&dir).unwrap();
        assert_eq!(listed.len(), 1, "still listed where it was");
        assert!(!listed[0].wavs_present);
        assert!(scan_sessions(&archive).unwrap().is_empty());

        let moved = move_session(&dir, &archive, stem).unwrap();
        assert_eq!(moved, mine.len() - 1);
        assert_eq!(names_in(&dir), Vec::<String>::new());
        assert_eq!(names_in(&archive), mine);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nothing_moves_if_any_destination_exists() {
        let dir = scratch();
        let archive = dir.join(ARCHIVE_DIR);
        let stem = "session_2026-01-02_030405";
        let mine = fake_session(&dir, stem, None);
        fs::create_dir_all(&archive).unwrap();
        fs::write(archive.join(format!("{stem}.json")), b"other").unwrap();

        let error = move_session(&dir, &archive, stem).unwrap_err();
        assert!(error.contains(&format!("{stem}.json")), "{error}");
        assert_eq!(names_in(&dir), mine);
        assert_eq!(names_in(&archive), vec![format!("{stem}.json")]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unarchiving_refuses_when_the_stem_is_already_in_the_folder() {
        let dir = scratch();
        let archive = dir.join(ARCHIVE_DIR);
        let stem = "session_2026-01-02_030405";
        let at_home = fake_session(&dir, stem, Some("home"));
        fs::create_dir_all(&archive).unwrap();
        let archived = fake_session(&archive, stem, Some("archived"));

        assert!(move_session(&archive, &dir, stem).is_err());
        assert_eq!(names_in(&dir), at_home);
        assert_eq!(names_in(&archive), archived);
        assert_eq!(
            scan_sessions(&dir).unwrap()[0].name.as_deref(),
            Some("home")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn deleting_removes_only_that_stem() {
        let dir = scratch();
        let archive = dir.join(ARCHIVE_DIR);
        fs::create_dir_all(&archive).unwrap();
        let doomed = fake_session(&archive, "x", None);
        let kept = fake_session(&archive, "xy", None);

        let removed = delete_session_files(&archive, "x").unwrap();
        assert_eq!(removed, doomed.len());
        assert_eq!(names_in(&archive), kept);
        assert_eq!(scan_sessions(&archive).unwrap()[0].stem, "xy");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn deleting_needs_the_manifest_to_be_there() {
        let dir = scratch();
        let archive = dir.join(ARCHIVE_DIR);
        let stem = "session_2026-01-02_030405";
        let mine = fake_session(&dir, stem, None);

        // Only ever pointed at the archive: a session still at home is out of reach.
        assert!(delete_session_files(&archive, stem).is_err());
        assert_eq!(names_in(&dir), mine);

        // And a stray file with no manifest beside it is not a session to delete.
        fs::create_dir_all(&archive).unwrap();
        fs::write(archive.join(format!("{stem}.json")), b"").unwrap();
        assert!(delete_session_files(&archive, stem).is_err());
        assert_eq!(names_in(&archive), vec![format!("{stem}.json")]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_session_that_needs_recovery_archives_whole() {
        let dir = scratch();
        let archive = dir.join(ARCHIVE_DIR);
        let stem = "session_2026-01-02_030405";
        let mut mine = fake_session(&dir, stem, None);
        for extra in [format!("{stem}_A.f32"), format!("{stem}.session.tmp")] {
            fs::write(dir.join(&extra), b"").unwrap();
            mine.push(extra);
        }
        mine.sort();

        move_session(&dir, &archive, stem).unwrap();
        assert_eq!(names_in(&dir), Vec::<String>::new());
        assert_eq!(names_in(&archive), mine);
        assert!(scan_sessions(&archive).unwrap()[0].needs_recovery);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_name_is_trimmed_and_an_empty_one_clears() {
        assert_eq!(
            normalize_name("  Alpha  ").unwrap().as_deref(),
            Some("Alpha")
        );
        assert_eq!(normalize_name("   ").unwrap(), None);
        assert_eq!(normalize_name("").unwrap(), None);
        assert!(normalize_name("a\nb").is_err());
        assert!(normalize_name("a\tb").is_err());
        assert!(normalize_name(&"a".repeat(MAX_NAME_CHARS + 1)).is_err());
        assert!(normalize_name(&"a".repeat(MAX_NAME_CHARS)).is_ok());
    }

    #[test]
    fn renaming_rewrites_the_manifest_and_nothing_else() {
        let dir = scratch();
        let stem = "session_2026-01-02_030405";
        let mine = fake_session(&dir, stem, None);

        set_session_name(&dir, stem, Some("Alpha".into())).unwrap();
        assert_eq!(names_in(&dir), mine, "no new files, no temp file left");
        assert_eq!(
            scan_sessions(&dir).unwrap()[0].name.as_deref(),
            Some("Alpha")
        );
        for name in &mine {
            if name != &manifest_file_name(stem) {
                assert_eq!(fs::read(dir.join(name)).unwrap(), b"", "{name} untouched");
            }
        }

        set_session_name(&dir, stem, None).unwrap();
        assert_eq!(scan_sessions(&dir).unwrap()[0].name, None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn renaming_a_manifest_whose_stem_does_not_match_its_file_is_refused() {
        let dir = scratch();
        SessionManifest {
            stem: "b".into(),
            started_at: "2026-01-01T00:00:00".into(),
            name: None,
            tracks: Vec::new(),
        }
        .write(&dir)
        .unwrap();
        fs::rename(dir.join("b.session.json"), dir.join("a.session.json")).unwrap();

        assert!(set_session_name(&dir, "a", Some("x".into())).is_err());
        assert_eq!(names_in(&dir), vec!["a.session.json".to_string()]);

        let _ = fs::remove_dir_all(&dir);
    }
}
