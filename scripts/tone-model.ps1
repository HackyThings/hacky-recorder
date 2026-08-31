# Download the audio tagging model the tone pass uses to hear laughter.
#
# Separate from models.ps1 on purpose. That script is built around the whisper models:
# one file each, a fixed name, fetched from a huggingface repository that publishes an
# ETag per file. This one is a tar.bz2 of a directory from a GitHub release, and the two
# shapes have nothing useful in common but the idea of checking what is on disk first.
#
# The pass is off by default in config.toml. Downloading the model does not turn it on;
# see the [tone] section.
#
# Usage:
#   .\scripts\tone-model.ps1            download it if it is missing (default)
#   .\scripts\tone-model.ps1 -Check     report status only, download nothing
#   .\scripts\tone-model.ps1 -Force     download again regardless

param(
    [string]$Destination = "models",
    [switch]$Check,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$Name = "sherpa-onnx-zipformer-small-audio-tagging-2024-04-15"
$Url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/audio-tagging-models/$Name.tar.bz2"

# What the tone pass opens. Anything else in the archive is for other backends.
$Required = @("model.int8.onnx", "class_labels_indices.csv")

$modelDir = Join-Path $Destination $Name

function Test-Complete {
    if (-not (Test-Path $modelDir)) { return $false }
    foreach ($file in $Required) {
        $path = Join-Path $modelDir $file
        # A zero byte file is what an interrupted download leaves behind, and it fails
        # much later and less clearly than a missing one.
        if (-not (Test-Path $path)) { return $false }
        if ((Get-Item $path).Length -eq 0) { return $false }
    }
    return $true
}

if (Test-Complete) {
    Write-Host "tone model present: $modelDir"
    foreach ($file in $Required) {
        $item = Get-Item (Join-Path $modelDir $file)
        Write-Host ("  {0,-28} {1,10:N0} bytes" -f $item.Name, $item.Length)
    }
    if (-not $Force) { exit 0 }
    Write-Host "-Force given, downloading again"
}
elseif ($Check) {
    Write-Host "tone model missing. Run .\scripts\tone-model.ps1 to download it."
    exit 1
}

if ($Check) { exit 0 }

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
$archive = Join-Path $Destination "$Name.tar.bz2"

Write-Host "downloading $Name"
# curl.exe rather than Invoke-WebRequest: it streams to disk instead of buffering the
# whole body in memory, and it is present on every supported Windows build.
& curl.exe -L --fail --progress-bar -o $archive $Url
if ($LASTEXITCODE -ne 0) { throw "download failed with exit code $LASTEXITCODE" }

Write-Host "extracting"
# tar.exe handles bz2 and ships with Windows 10 1803 and later, which is the same floor
# curl.exe sets, so this adds no new prerequisite.
& tar.exe -xf $archive -C $Destination
if ($LASTEXITCODE -ne 0) { throw "extract failed with exit code $LASTEXITCODE" }

Remove-Item $archive -Force

if (-not (Test-Complete)) {
    throw "extracted, but $modelDir is missing one of: $($Required -join ', ')"
}

Write-Host "tone model ready: $modelDir"
foreach ($file in $Required) {
    $item = Get-Item (Join-Path $modelDir $file)
    Write-Host ("  {0,-28} {1,10:N0} bytes" -f $item.Name, $item.Length)
}
Write-Host ""
Write-Host "The tone pass stays off until config.toml enables it:"
Write-Host "  [tone]"
Write-Host "  enabled = true"
