# Build the command line tool with transcription enabled.
#
# The transcribe feature compiles whisper.cpp, which needs more than a plain cargo build.
# scripts\_prepare-native-env.ps1 documents and arranges all of it.
#
# For the desktop app use build-app.ps1 instead: a bare cargo build leaves Tauri in
# development mode and the window opens on a dev server that is not running.
#
# Usage:
#   .\scripts\build-transcribe.ps1              # vulkan (default)
#   .\scripts\build-transcribe.ps1 -Backend cuda
#   .\scripts\build-transcribe.ps1 -Clean       # after changing generator or backend

# No [CmdletBinding()] here, unlike build-app.ps1: it would add the common -Debug
# parameter, which collides with this script's own -Debug and makes the script refuse to
# run at all. $Rest below does the same job — without it a script quietly collects an
# unknown switch in $args and builds something other than what was asked for.
param(
    [ValidateSet("vulkan", "cuda", "cpu")]
    [string]$Backend = "vulkan",
    [switch]$Debug,
    # Remove whisper.cpp's build directories first. A CMake cache remembers which
    # generator produced it, so switching generators or backends fails against a stale one
    # with errors that look unrelated to the change.
    [switch]$Clean,
    # Also detect laughter on each track, through sherpa-onnx on the CPU. Links
    # dynamically, so the build drops its DLLs beside the exe.
    [switch]$Tone
)

# Anything PowerShell could not bind lands in $args, where it would otherwise be ignored
# in silence. Checked by hand rather than with [CmdletBinding()] or a [Parameter()]
# attribute: either one turns this into an advanced function, which adds a common -Debug
# parameter that collides with this script's own and stops it running at all.
if ($args.Count -gt 0) {
    throw "unknown argument(s): $($args -join ' ')"
}

$ErrorActionPreference = "Stop"

& "$PSScriptRoot\_prepare-native-env.ps1" -Backend $Backend

if ($Clean) {
    foreach ($profileDir in @("release", "debug")) {
        $buildRoot = Join-Path $env:CARGO_TARGET_DIR "$profileDir\build"
        if (Test-Path $buildRoot) {
            Get-ChildItem $buildRoot -Directory -Filter "whisper-rs-sys-*" | ForEach-Object {
                Write-Host "Removing stale build dir $($_.Name)" -ForegroundColor DarkGray
                Remove-Item $_.FullName -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    }
}

$features = if ($Backend -eq "cpu") { "transcribe" } else { "transcribe,$Backend" }
if ($Tone) { $features = "$features,tone" }

$profileArgs = @("--release")
if ($Debug) { $profileArgs = @() }

Write-Host "Building with features: $features" -ForegroundColor Cyan
cargo build @profileArgs -p hacky-cli --features $features
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$builtProfile = if ($Debug) { "debug" } else { "release" }
$exe = Join-Path $env:CARGO_TARGET_DIR "$builtProfile\hacky-recorder.exe"

Write-Host "Build succeeded." -ForegroundColor Green
if (Test-Path $exe) {
    Write-Host "  $exe" -ForegroundColor DarkGray
}
Write-Host "  Models go in .\models, see scripts\models.ps1" -ForegroundColor DarkGray
