# Prepare the environment needed to compile whisper.cpp.
#
# Not meant to be run directly. build-transcribe.ps1 and build-app.ps1 both call it,
# because the app links whisper.cpp exactly like the CLI does.
#
# Five things have to be right, and each fails in a way that does not name itself:
#
#   libclang                 bindgen panics with "Unable to find libclang"
#   VULKAN_SDK or nvcc       the build script panics asking for the SDK
#   cmake and Ninja on PATH  the Visual Studio generator cannot build ggml's
#                            vulkan-shaders-gen, so Ninja is required
#   the MSVC environment     Ninja does not supply a compiler for itself
#   a short target directory CMake's compiler probe nests deep enough that a repo under
#                            Desktop lands at 259 characters against a 260 limit, and
#                            cl.exe reports "cannot open program database" instead
#
# Env vars set here persist into the calling script, since $env: changes are process-wide.

param(
    [ValidateSet("vulkan", "cuda", "cpu")]
    [string]$Backend = "vulkan"
)

$ErrorActionPreference = "Stop"

function Find-VsDevCmd {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $root = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($root) {
            $candidate = Join-Path $root "Common7\Tools\VsDevCmd.bat"
            if (Test-Path $candidate) { return $candidate }
        }
    }
    foreach ($edition in @("BuildTools", "Community", "Professional", "Enterprise")) {
        $candidate = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\$edition\Common7\Tools\VsDevCmd.bat"
        if (Test-Path $candidate) { return $candidate }
    }
    return $null
}

# Pull the MSVC environment into this process. Ninja will not find a compiler without it.
$vsDevCmd = Find-VsDevCmd
if (-not $vsDevCmd) {
    Write-Error "Visual Studio Build Tools with the C++ workload were not found. Install them, then retry."
}
Write-Host "Importing MSVC environment from $vsDevCmd" -ForegroundColor DarkGray

# stderr is discarded because VsDevCmd probes for vswhere.exe, which a Build Tools-only
# install does not always ship, and complains about it while still working correctly.
cmd /c "call `"$vsDevCmd`" -arch=x64 -host_arch=x64 >nul 2>nul && set" | ForEach-Object {
    if ($_ -match "^([^=]+)=(.*)$") {
        Set-Item -Path "env:$($matches[1])" -Value $matches[2] -ErrorAction SilentlyContinue
    }
}

# bindgen needs libclang.
if (-not $env:LIBCLANG_PATH) {
    foreach ($candidate in @("$env:ProgramFiles\LLVM\bin", "${env:ProgramFiles(x86)}\LLVM\bin")) {
        if (Test-Path (Join-Path $candidate "libclang.dll")) { $env:LIBCLANG_PATH = $candidate; break }
    }
}
if (-not $env:LIBCLANG_PATH) {
    Write-Error "libclang was not found. Install LLVM (winget install LLVM.LLVM), then retry."
}

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    Write-Error "cmake was not found. Install it (winget install Kitware.CMake), then retry."
}
if (-not (Get-Command ninja -ErrorAction SilentlyContinue)) {
    Write-Error "ninja was not found. Install it (winget install Ninja-build.Ninja), then retry."
}
$env:CMAKE_GENERATOR = "Ninja"

# Importing the MSVC environment also sets CMAKE_GENERATOR_INSTANCE and friends, which only
# the Visual Studio generator understands. Ninja treats them as a hard error.
foreach ($stale in @("CMAKE_GENERATOR_INSTANCE", "CMAKE_GENERATOR_PLATFORM", "CMAKE_GENERATOR_TOOLSET")) {
    if (Test-Path "env:$stale") { Remove-Item "env:$stale" }
}

switch ($Backend) {
    "vulkan" {
        if (-not $env:VULKAN_SDK) {
            $env:VULKAN_SDK = [System.Environment]::GetEnvironmentVariable("VULKAN_SDK", "Machine")
        }
        if (-not $env:VULKAN_SDK) {
            Write-Error "VULKAN_SDK is not set. Install the Vulkan SDK (winget install KhronosGroup.VulkanSDK), then retry."
        }
    }
    "cuda" {
        if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
            Write-Error "nvcc was not found. Install the CUDA Toolkit, then retry."
        }
    }
}

if (-not $env:CARGO_TARGET_DIR) {
    $env:CARGO_TARGET_DIR = Join-Path $env:USERPROFILE ".hb"
}
Write-Host "Target directory: $env:CARGO_TARGET_DIR" -ForegroundColor DarkGray
