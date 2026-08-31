# Build the desktop app.
#
# This has to go through the Tauri CLI rather than plain cargo. A bare `cargo build` leaves
# the app in development mode, where it loads the interface from a dev server that is not
# running, and the window opens on "localhost refused to connect". Only the CLI sets the
# flags that embed the built frontend into the binary.
#
# Everything the transcription feature needs is prepared the same way as
# build-transcribe.ps1, since the app links whisper.cpp too.
#
# Usage:
#   .\scripts\build-app.ps1                  # release exe, no installer
#   .\scripts\build-app.ps1 -Bundle          # also build the MSI and NSIS installers
#   .\scripts\build-app.ps1 -Backend cuda
#   .\scripts\build-app.ps1 -NoTranscribe    # recording only, much faster to build
#   .\scripts\build-app.ps1 -Tone            # also listen for laughter on each track

# CmdletBinding so a misspelled switch is an error. Without it a script quietly collects
# unknown arguments in $args, and -Tone built a recorder with no tone support at all and
# said nothing about it.
[CmdletBinding()]
param(
    [ValidateSet("vulkan", "cuda", "cpu")]
    [string]$Backend = "vulkan",
    [switch]$Bundle,
    [switch]$NoTranscribe,
    # Also listen for laughter on each finished track, through sherpa-onnx on the CPU.
    # Links dynamically, so the build drops its DLLs beside the exe.
    [switch]$Tone
)

$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Push-Location $repo

try {
    if (-not $NoTranscribe) {
        # Reuse the environment preparation, but stop short of building. Dot-sourcing would
        # run its build, so the pieces are repeated deliberately and kept in one place by
        # calling the script with a backend that only checks.
        & "$PSScriptRoot\_prepare-native-env.ps1" -Backend $Backend
    }

    $names = @()
    if (-not $NoTranscribe) {
        $names += "transcribe"
        if ($Backend -ne "cpu") { $names += $Backend }
    }
    if ($Tone) { $names += "tone" }
    $features = if ($names.Count -gt 0) { @("--features", ($names -join ",")) } else { @() }

    $bundleArgs = if ($Bundle) { @() } else { @("--no-bundle") }

    if ($Bundle -and $Tone) {
        # The installers are built from a static resource list, and sherpa-onnx's DLLs
        # arrive in whichever target directory this build used. Nothing copies them in,
        # so an installed copy would start and then fail the moment the tone pass ran.
        Write-Warning "-Bundle does not package the tone DLLs. The installers it produces will build, but the installed app exits on launch (0xc0000135) because sherpa-onnx-c-api.dll and onnxruntime.dll are missing. Install without -Tone, or run the exe from the build directory."
    }

    # node_modules is gitignored, so a fresh clone has none. Without this, `npx tauri`
    # fetches a throwaway CLI and the Vite build then fails on missing typescript and
    # vite, which reads as a broken repository rather than a missing install step.
    if (-not (Test-Path (Join-Path $repo "node_modules"))) {
        if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
            Write-Error "npm was not found. Install Node.js (https://nodejs.org), or run scripts\setup.ps1."
        }
        Write-Host "Installing frontend dependencies" -ForegroundColor Cyan
        if (Test-Path (Join-Path $repo "package-lock.json")) { npm ci } else { npm install }
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    Write-Host "Building the desktop app" -ForegroundColor Cyan
    # No @ splatting here: PowerShell only splats for cmdlets, and a native command sees
    # "@bundleArgs" as a literal argument. Arrays expand on their own.
    npx tauri build $bundleArgs $features
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $repo "target" }
    $exe = Join-Path $target "release\hacky-recorder-app.exe"

    Write-Host "Build succeeded." -ForegroundColor Green
    if (Test-Path $exe) { Write-Host "  $exe" -ForegroundColor DarkGray }

    if ($Tone) {
        # sherpa-onnx links dynamically. Without these beside the exe the app exits
        # immediately with 0xc0000135 and no message at all.
        $needed = @(
            "sherpa-onnx-c-api.dll",
            "onnxruntime.dll"
        )
        $missing = $needed | Where-Object { -not (Test-Path (Join-Path (Split-Path $exe) $_)) }
        if ($missing) {
            Write-Warning "the tone pass needs these beside the exe: $($missing -join ', ')"
        }
        else {
            Write-Host "  tone support linked; its DLLs are beside the exe" -ForegroundColor DarkGray
        }
        $model = Join-Path $repo "models\sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"
        if (-not (Test-Path $model)) {
            Write-Host "  the tagging model is not downloaded yet: .\scripts\tone-model.ps1" -ForegroundColor DarkGray
        }
    }
}
finally {
    Pop-Location
}
