//! The window's remembered setup: track rows, output folder, live checkbox.
//!
//! Kept in `config.toml` in the working directory — the same root `recordings/` and
//! `models/` resolve against — and gitignored, because endpoint names and output paths
//! tend to carry machine and account names. The app writes it itself whenever the setup
//! changes, so it is a memory rather than a file anyone has to maintain, though it can
//! be edited by hand between runs.
//!
//! Loading never fails. A missing file is the first run; an unreadable one is logged and
//! treated as missing, since a setup that has to be retyped is a nuisance and a window
//! that will not open is a bug.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

use hacky_core::devices::Endpoint;

/// File name, relative to the working directory.
pub const CONFIG_FILE: &str = "config.toml";

/// Written at the top of the file so nobody mistakes it for something to commit.
const HEADER: &str = "# hacky-recorder local configuration. Machine-specific and gitignored; the app\n\
# rewrites this whenever the setup in the window changes.\n\n";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub session: SessionConfig,
    #[serde(default)]
    pub tone: ToneConfig,
    #[serde(default)]
    pub export: ExportConfig,
    /// Absent from the file means "the default single track"; an explicit empty
    /// `tracks = []` means no tracks, and is kept as such.
    #[serde(default = "default_tracks")]
    pub tracks: Vec<TrackConfig>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            session: SessionConfig::default(),
            tone: ToneConfig::default(),
            export: ExportConfig::default(),
            tracks: default_tracks(),
        }
    }
}

/// Listening for laughter on each finished track.
///
/// Off unless asked for. The pass needs a model this program does not download by
/// default, and a setting that silently does nothing because a file is missing is worse
/// than one that was never switched on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToneConfig {
    #[serde(default)]
    pub enabled: bool,
    /// Score at or above which a window counts as laughing. The default is the measured
    /// one; see research/tone/README.md before changing it.
    #[serde(default = "default_tone_threshold")]
    pub threshold: f32,
}

impl Default for ToneConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: default_tone_threshold(),
        }
    }
}

fn default_tone_threshold() -> f32 {
    hacky_core::tone::DEFAULT_THRESHOLD
}

/// Where the last transcript saved out of the format viewer went.
///
/// Kept so the next save opens where the last one landed, rather than wherever the
/// platform decides. Like [`ToneConfig`] this is not something the window can edit — it
/// is written by the save itself — so [`save_preserving`] has to carry it across.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExportConfig {
    /// Absolute path, or empty when nothing has been saved yet. A folder that has since
    /// been deleted or unplugged is treated as empty rather than being offered.
    #[serde(default)]
    pub last_dir: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionConfig {
    /// Where finished recordings and transcripts are written. Relative paths resolve
    /// against the working directory.
    #[serde(default = "default_output_dir")]
    pub output_dir: String,
    /// Whether the live preview runs while recording.
    #[serde(default = "default_live_transcript")]
    pub live_transcript: bool,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            output_dir: default_output_dir(),
            live_transcript: default_live_transcript(),
        }
    }
}

/// One row in the left pane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackConfig {
    /// Becomes the file name and the speaker label.
    pub name: String,
    /// `input` records a microphone; `output` records a playback endpoint via loopback.
    pub endpoint: Endpoint,
    /// Friendly endpoint name. Empty means the system default.
    #[serde(default)]
    pub device_name: String,
}

fn default_output_dir() -> String {
    "recordings".to_string()
}

fn default_live_transcript() -> bool {
    true
}

fn default_tracks() -> Vec<TrackConfig> {
    vec![TrackConfig {
        name: "Track 1".to_string(),
        endpoint: Endpoint::Input,
        device_name: String::new(),
    }]
}

/// Suffix a config file that would not parse is moved to, so the next save cannot
/// overwrite what the user typed.
const BROKEN_SUFFIX: &str = "toml.broken";

/// What a load produced: the config to use, and anything the window should say about it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Loaded {
    pub config: AppConfig,
    /// Set when the file could not be used and defaults were taken instead.
    pub warning: Option<String>,
}

/// Read the config, falling back to defaults for anything missing or broken.
#[cfg(test)]
pub fn load(path: &Path) -> AppConfig {
    load_with_warning(path).config
}

/// Read the config, and say so if it could not be used.
///
/// A file that does not parse is moved aside rather than left in place: the app saves on
/// every change, and a save over a hand-edited file with one bad quote in it would
/// replace everything the user typed with defaults. Moved aside, the text survives, the
/// window says where it went, and the next save writes a fresh file beside it.
pub fn load_with_warning(path: &Path) -> Loaded {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Loaded {
                config: AppConfig::default(),
                warning: None,
            };
        }
        Err(error) => {
            tracing::warn!(path = %path.display(), %error, "could not read config; using defaults");
            return Loaded {
                config: AppConfig::default(),
                warning: Some(format!(
                    "could not read {}: {error}; using the default setup",
                    path.display()
                )),
            };
        }
    };

    match toml::from_str(&text) {
        Ok(config) => Loaded {
            config,
            warning: None,
        },
        Err(error) => {
            let aside = path.with_extension(BROKEN_SUFFIX);
            let moved = fs::rename(path, &aside);
            tracing::warn!(
                path = %path.display(),
                %error,
                moved_to = %aside.display(),
                "could not parse config; using defaults"
            );
            let where_it_went = match moved {
                Ok(()) => format!("it was moved to {}", aside.display()),
                Err(rename_error) => format!("and it could not be moved aside: {rename_error}"),
            };
            Loaded {
                config: AppConfig::default(),
                warning: Some(format!(
                    "{} could not be parsed ({error}); using the default setup — {where_it_went}",
                    path.display()
                )),
            }
        }
    }
}

/// Write the config durably, via a temporary file and a rename.
///
/// The same shape as the session manifest's write: a reader sees either the previous
/// file or the complete new one, never a half-written one.
pub fn save(path: &Path, config: &AppConfig) -> std::io::Result<()> {
    let body = toml::to_string_pretty(config).map_err(std::io::Error::other)?;

    if let Some(dir) = path.parent()
        && !dir.as_os_str().is_empty()
    {
        fs::create_dir_all(dir)?;
    }

    let temp_path = path.with_extension("toml.tmp");
    {
        let mut file = File::create(&temp_path)?;
        file.write_all(HEADER.as_bytes())?;
        file.write_all(body.as_bytes())?;
        file.sync_all()?;
    }
    fs::rename(&temp_path, path)
}

#[tauri::command]
pub fn load_config() -> Loaded {
    load_with_warning(Path::new(CONFIG_FILE))
}

/// Read the settings without repairing the file.
///
/// [`load_with_warning`] moves a config it cannot parse aside and reports that to the
/// window, which is the right thing at startup where someone is there to be told. Code
/// that only wants to look at one setting must not go through it: it would move the
/// user's setup out from under them as a side effect of a read, somewhere with no way to
/// say so. Anything unreadable here simply reads as the defaults.
pub fn read_settings(path: &Path) -> AppConfig {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| toml::from_str(&text).ok())
        .unwrap_or_default()
}

/// Save the setup the window is holding, keeping every setting the window does not own.
///
/// The window sends the track rows and the session options, because those are what it
/// can edit. It has no control for `[tone]` or `[export]`, so what arrives here has only
/// the serde default in those fields — writing them straight back turns the setting off
/// in the file. That is not hypothetical: `saveConfig()` runs on every Record and on
/// every track edit, so a setting only reachable by editing the file by hand was erased
/// the first time anyone pressed Record, and the pass that reads it later then silently
/// did nothing.
///
/// Anything the window cannot edit is therefore carried across from the file on disk. A
/// control for one of these settings and a field on the window's payload have to arrive
/// together; until then the file is the only place they live.
pub fn save_preserving(path: &Path, config: AppConfig) -> std::io::Result<()> {
    let on_disk = read_settings(path);
    let config = AppConfig {
        tone: on_disk.tone,
        export: on_disk.export,
        ..config
    };
    save(path, &config)
}

/// Remember the folder a transcript was just saved into.
///
/// Read, change one field, write: the window never sends this setting, so there is
/// nothing to merge it into. A config that does not parse is left alone — replacing a
/// setup somebody typed with defaults, as a side effect of saving a file somewhere, is
/// not a trade this is allowed to make, and there is no window here to say it happened.
pub fn remember_save_dir(path: &Path, dir: &Path) -> std::io::Result<()> {
    let mut config = match fs::read_to_string(path) {
        Ok(text) => match toml::from_str::<AppConfig>(&text) {
            Ok(config) => config,
            Err(error) => {
                tracing::warn!(
                    path = %path.display(),
                    %error,
                    "not remembering the save folder: the config does not parse"
                );
                return Ok(());
            }
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => AppConfig::default(),
        Err(error) => return Err(error),
    };

    let dir = dir.to_string_lossy().to_string();
    if config.export.last_dir == dir {
        return Ok(());
    }
    config.export.last_dir = dir;
    save(path, &config)
}

#[tauri::command]
pub fn save_config(config: AppConfig) -> Result<(), String> {
    save_preserving(Path::new(CONFIG_FILE), config)
        .map_err(|e| format!("could not save {CONFIG_FILE}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    /// A fresh directory per test, so tests can run in parallel.
    fn scratch() -> PathBuf {
        let index = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "hacky-recorder-config-test-{}-{index}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample() -> AppConfig {
        AppConfig {
            session: SessionConfig {
                output_dir: "captures".to_string(),
                live_transcript: false,
            },
            tone: ToneConfig {
                enabled: true,
                threshold: 0.2,
            },
            export: ExportConfig {
                last_dir: "somewhere".to_string(),
            },
            tracks: vec![
                TrackConfig {
                    name: "Track A".to_string(),
                    endpoint: Endpoint::Input,
                    device_name: "Desk Mic".to_string(),
                },
                TrackConfig {
                    name: "Track B".to_string(),
                    endpoint: Endpoint::Output,
                    device_name: String::new(),
                },
            ],
        }
    }

    #[test]
    fn saving_from_the_window_keeps_a_setting_the_window_cannot_edit() {
        // The window has no control for [tone], so its payload always carries the serde
        // default. Writing that straight back turned the setting off on the first Record.
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        let mut on_disk = sample();
        on_disk.tone = ToneConfig {
            enabled: true,
            threshold: 0.05,
        };
        save(&path, &on_disk).unwrap();

        // What the window sends: its own fields, and tone left at the default.
        let from_window = AppConfig {
            tone: ToneConfig::default(),
            ..sample()
        };
        save_preserving(&path, from_window).unwrap();

        let reloaded = load(&path);
        assert!(reloaded.tone.enabled, "the window erased [tone]");
        assert_eq!(reloaded.tone.threshold, 0.05);
    }

    #[test]
    fn saving_from_the_window_keeps_the_remembered_save_folder() {
        // Same trap as [tone]: the window has no control for it, so its payload carries
        // the default, and writing that back would forget the folder on the next Record.
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        save(&path, &sample()).unwrap();

        let from_window = AppConfig {
            export: ExportConfig::default(),
            ..sample()
        };
        save_preserving(&path, from_window).unwrap();

        assert_eq!(load(&path).export.last_dir, "somewhere");
    }

    #[test]
    fn the_save_folder_is_remembered_and_replaced() {
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        save(&path, &sample()).unwrap();

        remember_save_dir(&path, Path::new("first")).unwrap();
        assert_eq!(load(&path).export.last_dir, "first");

        remember_save_dir(&path, Path::new("second")).unwrap();
        let reloaded = load(&path);
        assert_eq!(reloaded.export.last_dir, "second");
        // Everything else survives a write that only meant to change one field.
        assert_eq!(reloaded.session.output_dir, "captures");
        assert!(reloaded.tone.enabled);
        assert_eq!(reloaded.tracks.len(), 2);
    }

    #[test]
    fn remembering_the_save_folder_leaves_a_broken_config_alone() {
        // A file that does not parse is somebody's setup with a typo in it. Saving a
        // transcript must not quietly overwrite it with defaults.
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        let broken = "[session
output_dir = ";
        fs::write(&path, broken).unwrap();

        remember_save_dir(&path, Path::new("anywhere")).unwrap();

        assert_eq!(fs::read_to_string(&path).unwrap(), broken);
    }

    #[test]
    fn remembering_the_save_folder_with_no_config_yet_writes_one() {
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        remember_save_dir(&path, Path::new("elsewhere")).unwrap();
        assert_eq!(load(&path).export.last_dir, "elsewhere");
    }

    #[test]
    fn a_config_written_before_the_save_folder_existed_still_loads() {
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        fs::write(
            &path,
            "[session]
output_dir = \"captures\"
",
        )
        .unwrap();
        assert_eq!(load(&path).export.last_dir, "");
    }

    #[test]
    fn saving_still_records_what_the_window_does_own() {
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        save(&path, &sample()).unwrap();

        let edited = AppConfig {
            session: SessionConfig {
                output_dir: "elsewhere".to_string(),
                live_transcript: true,
            },
            ..sample()
        };
        save_preserving(&path, edited).unwrap();

        let reloaded = load(&path);
        assert_eq!(reloaded.session.output_dir, "elsewhere");
        assert!(reloaded.session.live_transcript);
    }

    #[test]
    fn saving_into_a_directory_with_no_config_yet_works() {
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        save_preserving(&path, sample()).unwrap();
        assert_eq!(load(&path).session.output_dir, "captures");
    }

    #[test]
    fn a_config_written_before_the_tone_pass_existed_still_loads() {
        // Every config.toml on disk predates the [tone] table, and a missing table has
        // to mean "off with the measured threshold", not a parse failure.
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        fs::write(
            &path,
            "[session]\noutput_dir = \"captures\"\nlive_transcript = true\n",
        )
        .unwrap();

        let config = load(&path);
        assert!(!config.tone.enabled);
        assert_eq!(config.tone.threshold, hacky_core::tone::DEFAULT_THRESHOLD);
    }

    #[test]
    fn round_trips_through_a_file() {
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        save(&path, &sample()).unwrap();

        let text = fs::read_to_string(&path).unwrap();
        assert!(text.starts_with("# hacky-recorder local configuration"));
        assert!(
            !dir.join("config.toml.tmp").exists(),
            "temp file left behind"
        );

        assert_eq!(load(&path), sample());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn missing_file_is_the_default() {
        let dir = scratch();
        assert_eq!(load(&dir.join("nope.toml")), AppConfig::default());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn malformed_file_is_the_default() {
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        fs::write(&path, "[session\noutput_dir = ").unwrap();
        assert_eq!(load(&path), AppConfig::default());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn unknown_tables_are_ignored() {
        let dir = scratch();
        let path = dir.join(CONFIG_FILE);
        fs::write(
            &path,
            "[session]\noutput_dir = \"out\"\n\n[transcribe]\nmodel_path = \"models/x.bin\"\n\n\
             [[tracks]]\nname = \"A\"\nendpoint = \"output\"\n",
        )
        .unwrap();

        let config = load(&path);
        assert_eq!(config.session.output_dir, "out");
        assert!(
            config.session.live_transcript,
            "absent field takes its default"
        );
        assert_eq!(config.tracks.len(), 1);
        assert_eq!(config.tracks[0].endpoint, Endpoint::Output);
        assert_eq!(config.tracks[0].device_name, "");
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn absent_tracks_fall_back_but_explicit_empty_stays_empty() {
        let dir = scratch();

        let absent = dir.join("absent.toml");
        fs::write(&absent, "[session]\nlive_transcript = false\n").unwrap();
        let config = load(&absent);
        assert!(!config.session.live_transcript);
        assert_eq!(config.tracks, default_tracks());

        let empty = dir.join("empty.toml");
        fs::write(&empty, "tracks = []\n").unwrap();
        assert!(load(&empty).tracks.is_empty());

        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn default_is_one_input_track() {
        let config = AppConfig::default();
        assert_eq!(config.session.output_dir, "recordings");
        assert!(config.session.live_transcript);
        assert_eq!(config.tracks.len(), 1);
        assert_eq!(config.tracks[0].endpoint, Endpoint::Input);
    }
}
