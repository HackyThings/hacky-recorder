# First-time setup on a machine that has only just cloned this repository.
#
# The repository deliberately carries no binaries: no model weights, no node_modules, no
# compiled output. Everything they would have contained is fetched or built here, so a
# fresh clone plus this script is a working install.
#
# Safe to run repeatedly. Every step checks first and reports what it found, so the usual
# outcome on an already-set-up machine is a page of green ticks and no work done.
#
# Two tiers of prerequisite, and the difference matters:
#
#   recording        Rust and Node. Without these nothing builds at all.
#   transcription    MSVC build tools, LLVM, CMake, Ninja, and a GPU SDK, because the
#                    transcription feature compiles whisper.cpp from source. Missing any
#                    of these is not fatal: the app still records, and this script falls
#                    back to building without transcription rather than failing.
#
# Usage:
#   .\scripts\setup.ps1                  interactive, installs what is missing
#   .\scripts\setup.ps1 -NonInteractive  never prompt; skip anything needing approval
#   .\scripts\setup.ps1 -Minimal         only the small live-pass model, not the 3 GB one
#   .\scripts\setup.ps1 -SkipModels      leave the models alone
#   .\scripts\setup.ps1 -SkipBuild       prepare everything but do not compile
#   .\scripts\setup.ps1 -NoTranscribe    recording only; skips the native stack entirely

param(
    [switch]$NonInteractive,
    [switch]$Minimal,
    [switch]$SkipModels,
    [switch]$SkipBuild,
    [switch]$NoTranscribe,
    [ValidateSet("vulkan", "cuda", "cpu")]
    [string]$Backend = "vulkan"
)

$ErrorActionPreference = "Stop"
$repo = Split-Path $PSScriptRoot -Parent
Push-Location $repo

# Collected as we go and printed at the end, so a long scrolling install still finishes
# with a readable summary of what the machine is now missing.
$script:Warnings = @()

function Write-Step($text) { Write-Host "`n== $text" -ForegroundColor Cyan }
function Write-Ok($text) { Write-Host "   [ok] $text" -ForegroundColor Green }
function Write-Info($text) { Write-Host "        $text" -ForegroundColor DarkGray }
function Write-Miss($text) { Write-Host "   [--] $text" -ForegroundColor Yellow }
function Write-Warn($text) {
    Write-Host "   [!!] $text" -ForegroundColor Yellow
    $script:Warnings += $text
}

function Test-Tool([string]$name) {
    return [bool](Get-Command $name -ErrorAction SilentlyContinue)
}

# winget and rustup both edit PATH for future processes, not for this one. Re-reading it
# from the registry is what lets a tool installed a moment ago be used immediately,
# instead of telling the user to close the window and start again.
function Update-PathFromRegistry {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:PATH = (@($machine, $user) | Where-Object { $_ }) -join ";"
    $cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
    if ((Test-Path $cargoBin) -and ($env:PATH -notlike "*$cargoBin*")) {
        $env:PATH = "$cargoBin;$env:PATH"
    }
}

function Confirm-Action([string]$question) {
    if ($NonInteractive) { return $false }
    $answer = Read-Host "        $question [Y/n]"
    return ($answer -eq "" -or $answer -match '^(y|yes)$')
}

# winget is the only installer available without asking the user to go and find an MSI.
# It ships with Windows 11 and recent Windows 10, but not with every image, so its
# absence has to degrade into printed instructions rather than a failure.
function Install-WithWinget([string]$id, [string]$label, [string]$manualUrl, [string[]]$extraArgs = @()) {
    if (-not (Test-Tool "winget")) {
        Write-Warn "$label is missing, and winget is not available to install it. Install it from $manualUrl"
        return $false
    }
    if (-not (Confirm-Action "Install $label with winget?")) {
        Write-Warn "$label was not installed. Install it from $manualUrl"
        return $false
    }

    Write-Info "winget install $id"
    $arguments = @(
        "install", "--id", $id, "--exact",
        "--accept-source-agreements", "--accept-package-agreements",
        "--disable-interactivity"
    ) + $extraArgs
    & winget @arguments
    # 0 is success; -1978335189 is "no applicable upgrade", which means it is already
    # installed and is not a failure.
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne -1978335189) {
        Write-Warn "winget could not install $label (exit $LASTEXITCODE). Install it from $manualUrl"
        return $false
    }
    Update-PathFromRegistry
    return $true
}

try {
    Write-Host ""
    Write-Host "  hacky-recorder setup" -ForegroundColor Cyan
    Write-Host "  $repo" -ForegroundColor DarkGray

    # -- Rust ---------------------------------------------------------------------------
    # The workspace is edition 2024 with resolver 3, so an old toolchain fails with a
    # message about the edition rather than about the toolchain.
    Write-Step "Rust toolchain"
    Update-PathFromRegistry

    if (-not (Test-Tool "cargo")) {
        Write-Miss "cargo was not found"
        if (Install-WithWinget "Rustlang.Rustup" "Rust (rustup)" "https://rustup.rs") {
            Update-PathFromRegistry
        }
    }

    if (Test-Tool "cargo") {
        $rustcVersion = (& rustc --version) -replace '^rustc\s+([0-9]+\.[0-9]+\.[0-9]+).*$', '$1'
        $required = [version]"1.85.0"
        if ([version]$rustcVersion -lt $required) {
            Write-Miss "rustc $rustcVersion is older than the 1.85 this workspace needs"
            if (Test-Tool "rustup") {
                if (Confirm-Action "Run 'rustup update stable'?") {
                    & rustup update stable
                    if ($LASTEXITCODE -ne 0) { Write-Warn "rustup update failed" }
                }
            }
            else {
                Write-Warn "Update Rust to 1.85 or newer (https://rustup.rs)"
            }
        }
        else {
            Write-Ok "rustc $rustcVersion"
        }
    }
    else {
        Write-Warn "Rust is required. Nothing can be built without it."
    }

    # -- Node ---------------------------------------------------------------------------
    # The desktop app's window is a Vite build. Tauri embeds the built frontend into the
    # binary, so this is a build-time requirement even though nothing is served at runtime.
    Write-Step "Node and npm"
    if (-not (Test-Tool "npm")) {
        Write-Miss "npm was not found"
        Install-WithWinget "OpenJS.NodeJS.LTS" "Node.js LTS" "https://nodejs.org" | Out-Null
    }

    if (Test-Tool "npm") {
        Write-Ok "node $((& node --version)), npm $((& npm --version))"
    }
    else {
        Write-Warn "Node.js is required to build the desktop app window."
    }

    # -- Frontend dependencies ----------------------------------------------------------
    Write-Step "Frontend dependencies"
    if (-not (Test-Tool "npm")) {
        Write-Warn "Skipped: npm is not available"
    }
    else {
        # node_modules is gitignored, so a fresh clone always lands here. `npm ci` is the
        # right call when the lockfile is present: it installs exactly what was locked and
        # is considerably faster than resolving the tree again.
        $needsInstall = -not (Test-Path (Join-Path $repo "node_modules"))
        if ($needsInstall) {
            if (Test-Path (Join-Path $repo "package-lock.json")) {
                Write-Info "npm ci"
                & npm ci
            }
            else {
                Write-Info "npm install"
                & npm install
            }
            if ($LASTEXITCODE -ne 0) {
                Write-Warn "npm install failed; the desktop app cannot be built until it succeeds"
            }
            else {
                Write-Ok "installed"
            }
        }
        else {
            Write-Ok "node_modules is already present"
        }
    }

    # -- Native transcription stack -----------------------------------------------------
    # Detected, never silently installed: these are multi-gigabyte SDKs, and the app is
    # perfectly usable as a recorder without them.
    $transcribeReady = $false
    if ($NoTranscribe) {
        Write-Step "Transcription prerequisites"
        Write-Info "Skipped (-NoTranscribe)"
    }
    else {
        Write-Step "Transcription prerequisites"
        Write-Info "These compile whisper.cpp from source. Skipping them still leaves a working recorder."

        $missing = @()

        $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
        $hasMsvc = $false
        if (Test-Path $vswhere) {
            $vcRoot = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
            $hasMsvc = [bool]$vcRoot
        }
        if ($hasMsvc) { Write-Ok "MSVC build tools" } else { Write-Miss "MSVC build tools (C++ workload)"; $missing += "msvc" }

        $llvm = @("$env:ProgramFiles\LLVM\bin", "${env:ProgramFiles(x86)}\LLVM\bin") |
            Where-Object { Test-Path (Join-Path $_ "libclang.dll") } | Select-Object -First 1
        if ($llvm -or $env:LIBCLANG_PATH) { Write-Ok "LLVM / libclang" } else { Write-Miss "LLVM (bindgen needs libclang)"; $missing += "llvm" }

        if (Test-Tool "cmake") { Write-Ok "cmake" } else { Write-Miss "cmake"; $missing += "cmake" }
        # Ninja specifically: the Visual Studio generator cannot build ggml's
        # vulkan-shaders-gen, so this is not interchangeable with another generator.
        if (Test-Tool "ninja") { Write-Ok "ninja" } else { Write-Miss "ninja"; $missing += "ninja" }

        $hasBackend = switch ($Backend) {
            "vulkan" { [bool]$env:VULKAN_SDK }
            "cuda" { Test-Tool "nvcc" }
            "cpu" { $true }
        }
        if ($hasBackend) { Write-Ok "$Backend backend" } else { Write-Miss "$Backend SDK"; $missing += $Backend }

        if ($missing.Count -gt 0 -and -not $NonInteractive) {
            Write-Host ""
            Write-Info "$($missing.Count) of these are missing. Installing them is several gigabytes and can take a while."
            if (Confirm-Action "Install the missing transcription prerequisites with winget?") {
                if ($missing -contains "msvc") {
                    # The bare package installs the shell with no workload, which then
                    # fails later with a missing-compiler error. --override adds the C++
                    # workload that whisper.cpp actually needs.
                    Install-WithWinget "Microsoft.VisualStudio.2022.BuildTools" "Visual Studio Build Tools" `
                        "https://visualstudio.microsoft.com/downloads/" `
                        @("--override", "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended") | Out-Null
                }
                if ($missing -contains "llvm") { Install-WithWinget "LLVM.LLVM" "LLVM" "https://releases.llvm.org" | Out-Null }
                if ($missing -contains "cmake") { Install-WithWinget "Kitware.CMake" "CMake" "https://cmake.org/download/" | Out-Null }
                if ($missing -contains "ninja") { Install-WithWinget "Ninja-build.Ninja" "Ninja" "https://github.com/ninja-build/ninja/releases" | Out-Null }
                if ($missing -contains "vulkan") { Install-WithWinget "KhronosGroup.VulkanSDK" "Vulkan SDK" "https://vulkan.lunarg.com/sdk/home" | Out-Null }
                if ($missing -contains "cuda") { Write-Warn "Install the CUDA Toolkit from https://developer.nvidia.com/cuda-downloads" }

                Update-PathFromRegistry
                # VULKAN_SDK is set by the installer for new processes only, so re-read it
                # rather than reporting the SDK as missing immediately after installing it.
                $env:VULKAN_SDK = [Environment]::GetEnvironmentVariable("VULKAN_SDK", "Machine")
            }
        }

        # Re-check rather than trusting the installs, since a winget package can succeed
        # and still need a reboot before its tools appear.
        $stillMissing = @()
        if (-not (Test-Path $vswhere)) { $stillMissing += "MSVC" }
        if (-not (Test-Tool "cmake")) { $stillMissing += "cmake" }
        if (-not (Test-Tool "ninja")) { $stillMissing += "ninja" }
        $transcribeReady = ($stillMissing.Count -eq 0)

        if (-not $transcribeReady) {
            Write-Warn "Transcription prerequisites are incomplete ($($stillMissing -join ', ')). Building the recorder only; rerun setup after installing them."
        }
    }

    # -- Models -------------------------------------------------------------------------
    # Model weights are hundreds of megabytes to gigabytes and are gitignored, which is
    # exactly why this step exists.
    Write-Step "Transcription models"
    if ($SkipModels) {
        Write-Info "Skipped (-SkipModels)"
    }
    elseif ($NoTranscribe -and -not $transcribeReady) {
        Write-Info "Skipped: this build will have no transcription support"
    }
    else {
        $wantLarge = -not $Minimal
        if (-not $Minimal -and -not $NonInteractive) {
            Write-Info "base.en is the live preview pass (~150 MB)."
            Write-Info "large-v3 is the batch pass, the transcript worth keeping (~3 GB)."
            $wantLarge = Confirm-Action "Download large-v3 as well?"
        }

        # try/catch rather than $LASTEXITCODE: models.ps1 sets no exit code on its success
        # path, so $LASTEXITCODE there is whatever the last native command left behind. It
        # runs with $ErrorActionPreference = "Stop" and throws on a bad download, which is
        # the signal worth acting on.
        foreach ($model in @("base.en") + $(if ($wantLarge) { @("large-v3") } else { @() })) {
            try {
                & "$PSScriptRoot\models.ps1" -Model $model
            }
            catch {
                Write-Warn "Could not download the $model model: $($_.Exception.Message)"
            }
        }
        if (-not $wantLarge) {
            Write-Info "large-v3 skipped. Menu option [6] downloads it later."
        }
    }

    # -- Build --------------------------------------------------------------------------
    Write-Step "Building the desktop app"
    if ($SkipBuild) {
        Write-Info "Skipped (-SkipBuild)"
    }
    elseif (-not (Test-Tool "cargo") -or -not (Test-Tool "npm")) {
        Write-Warn "Skipped: Rust and Node must both be present to build"
    }
    else {
        # Cleared first so a stale code from an earlier native command cannot be read as a
        # build failure.
        $global:LASTEXITCODE = 0
        try {
            if ($NoTranscribe -or -not $transcribeReady) {
                Write-Info "Building without transcription (fast)."
                & "$PSScriptRoot\build-app.ps1" -NoTranscribe
            }
            else {
                Write-Info "Building with transcription. The first build compiles whisper.cpp and takes a while."
                & "$PSScriptRoot\build-app.ps1" -Backend $Backend
            }
            if ($LASTEXITCODE -ne 0) {
                Write-Warn "The build failed with exit code $LASTEXITCODE. See the output above."
            }
            else {
                Write-Ok "Build complete"
            }
        }
        catch {
            Write-Warn "The build failed: $($_.Exception.Message)"
        }
    }

    # -- Summary ------------------------------------------------------------------------
    Write-Host ""
    if ($script:Warnings.Count -eq 0) {
        Write-Host "  Setup complete. Run run.bat to start the app." -ForegroundColor Green
        Write-Host ""
        exit 0
    }

    Write-Host "  Setup finished with $($script:Warnings.Count) thing(s) to look at:" -ForegroundColor Yellow
    foreach ($warning in $script:Warnings) {
        Write-Host "    - $warning" -ForegroundColor Yellow
    }
    Write-Host ""
    Write-Host "  Anything installed just now may need a new terminal before it is on PATH." -ForegroundColor DarkGray
    Write-Host ""
    # Not a failure exit: an incomplete setup usually still leaves a working recorder, and
    # run.bat should carry on to the app rather than stopping on this.
    exit 0
}
finally {
    Pop-Location
}
