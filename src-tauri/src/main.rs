// Keep the console window from appearing behind the app in release builds, while leaving
// it available in debug where the log output is useful.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    hacky_recorder_app::run()
}
