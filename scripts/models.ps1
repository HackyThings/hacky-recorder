# Download, verify, and update the whisper.cpp models.
#
# Two models are worth having, and they do different jobs:
#
#   large-v3   the batch pass, run once per track after recording stops. Slower, and the
#              transcript you actually keep.
#   base.en    the live pass, run over short windows while recording. Fast enough to keep
#              up with several tracks on one GPU. Its output is a preview.
#
# A small manifest beside the models records the size and ETag each file was downloaded
# with. That is what makes update checking possible: the upstream repository publishes the
# same values, so a difference means the file changed. Without it there is nothing to
# compare against, since the models carry no version of their own.
#
# Usage:
#   .\scripts\models.ps1                     download anything missing (default)
#   .\scripts\models.ps1 -Check              report status only, download nothing
#   .\scripts\models.ps1 -Update             re-download anything the remote has changed
#   .\scripts\models.ps1 -Verify             check local files against the manifest
#   .\scripts\models.ps1 -Force              re-download regardless
#   .\scripts\models.ps1 -Model large-v3     limit to one model

param(
    [ValidateSet("large-v3", "base.en", "small.en", "medium.en", "all")]
    [string]$Model = "all",
    [string]$Destination = "models",
    [switch]$Check,
    [switch]$Update,
    [switch]$Verify,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$BaseUrl = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"
$ManifestName = ".models.json"

# The pair the app expects by default. Others are downloadable but not part of "all",
# because having every size on disk helps nobody.
$DefaultModels = @("large-v3", "base.en")

function Get-Targets {
    if ($Model -eq "all") { return $DefaultModels }
    return @($Model)
}

function Get-ManifestPath {
    return Join-Path $Destination $ManifestName
}

function Read-Manifest {
    $path = Get-ManifestPath
    if (-not (Test-Path $path)) { return @{} }
    try {
        $raw = Get-Content $path -Raw | ConvertFrom-Json
        $table = @{}
        foreach ($property in $raw.PSObject.Properties) {
            $table[$property.Name] = $property.Value
        }
        return $table
    }
    catch {
        Write-Warning "Could not read $path, treating it as empty: $_"
        return @{}
    }
}

function Write-Manifest($table) {
    $path = Get-ManifestPath
    $table | ConvertTo-Json -Depth 4 | Set-Content -Path $path -Encoding utf8
}

# Ask the server what it has without downloading it.
#
# Hugging Face serves these through an LFS redirect, and the useful identity lives in
# x-linked-etag / x-linked-size on the redirect rather than on the final CDN response, so
# both are checked.
function Get-RemoteInfo([string]$url) {
    try {
        $response = Invoke-WebRequest -Uri $url -Method Head -UseBasicParsing -ErrorAction Stop

        $etag = $response.Headers["x-linked-etag"]
        if (-not $etag) { $etag = $response.Headers["ETag"] }
        if ($etag) { $etag = $etag.Trim('"') }

        $size = $response.Headers["x-linked-size"]
        if (-not $size) { $size = $response.Headers["Content-Length"] }

        return @{
            Ok    = $true
            ETag  = $etag
            Size  = if ($size) { [long]$size } else { 0 }
        }
    }
    catch {
        return @{ Ok = $false; Error = $_.Exception.Message }
    }
}

function Format-Size([long]$bytes) {
    if ($bytes -ge 1GB) { return "{0:N2} GB" -f ($bytes / 1GB) }
    if ($bytes -ge 1MB) { return "{0:N0} MB" -f ($bytes / 1MB) }
    return "$bytes B"
}

function Get-ModelStatus([string]$name, $manifest) {
    $file = "ggml-$name.bin"
    $path = Join-Path $Destination $file
    $url = "$BaseUrl/$file"

    $status = [ordered]@{
        Name      = $name
        File      = $file
        Path      = $path
        Url       = $url
        Present   = Test-Path $path
        LocalSize = 0
        Recorded  = $manifest[$file]
        State     = "missing"
        Remote    = $null
    }

    if ($status.Present) {
        $status.LocalSize = (Get-Item $path).Length
        $status.State = "present"

        # A file that does not match what the manifest recorded is truncated or corrupt.
        if ($status.Recorded -and $status.Recorded.size -and $status.LocalSize -ne [long]$status.Recorded.size) {
            $status.State = "corrupt"
        }
    }

    return $status
}

function Compare-WithRemote($status) {
    $remote = Get-RemoteInfo $status.Url
    $status.Remote = $remote

    if (-not $remote.Ok) {
        $status.State = if ($status.Present) { "present (remote unreachable)" } else { "missing (remote unreachable)" }
        return $status
    }
    if (-not $status.Present) {
        $status.State = "missing"
        return $status
    }
    if ($status.State -eq "corrupt") {
        return $status
    }

    # Prefer the ETag when both sides have one, since size alone can collide.
    $recordedETag = if ($status.Recorded) { $status.Recorded.etag } else { $null }
    if ($recordedETag -and $remote.ETag) {
        $status.State = if ($recordedETag -eq $remote.ETag) { "current" } else { "outdated" }
    }
    elseif ($remote.Size -gt 0) {
        $status.State = if ($status.LocalSize -eq $remote.Size) { "current" } else { "outdated" }
    }
    else {
        $status.State = "present (cannot compare)"
    }

    return $status
}

function Save-Model($status, $manifest) {
    $temp = "$($status.Path).partial"
    # Records which upstream file the partial belongs to, so a resume can tell.
    $stamp = "$temp.source"

    $remote = if ($status.Remote -and $status.Remote.Ok) { $status.Remote } else { Get-RemoteInfo $status.Url }
    $identity = if ($remote.Ok) { "$($remote.ETag)|$($remote.Size)" } else { $null }

    # Resuming is only safe against the same bytes. Splicing a new tail onto a prefix of
    # an older upload produces a file curl reports as a clean exit and every later size
    # and ETag check then blesses, because the manifest is written from what was just
    # fetched rather than from what is actually on disk. The corruption only ever surfaces
    # as an opaque ggml error at load time, so it has to be caught here.
    if (Test-Path $temp) {
        $recorded = if (Test-Path $stamp) { (Get-Content -Path $stamp -Raw).Trim() } else { $null }
        if ((-not $identity) -or (-not $recorded) -or ($recorded -ne $identity)) {
            Write-Host "  discarding a partial download that no longer matches upstream" -ForegroundColor Yellow
            Remove-Item -Path $temp -Force
        }
    }
    if ($identity) {
        Set-Content -Path $stamp -Value $identity -Encoding ascii
    }

    Write-Host "Downloading $($status.File)" -ForegroundColor Cyan
    Write-Host "  from $($status.Url)" -ForegroundColor DarkGray

    try {
        # Written under a temporary name so an interrupted download can never be mistaken
        # for a complete model on the next run.
        #
        # curl.exe ships with Windows 10 1803 and later, and is used in preference to
        # Invoke-WebRequest because the latter buffers aggressively and takes an
        # unreasonable amount of time on a file this size. `-C -` also resumes a partial
        # file rather than starting a 3 GB download again.
        $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($curl) {
            & $curl.Source --location --fail --progress-bar --continue-at - --output $temp $status.Url
            if ($LASTEXITCODE -ne 0) {
                throw "curl exited with code $LASTEXITCODE"
            }
        }
        else {
            Invoke-WebRequest -Uri $status.Url -OutFile $temp -UseBasicParsing
        }
        Move-Item -Path $temp -Destination $status.Path -Force
    }
    catch {
        # The partial file is deliberately left in place so a retry can resume it.
        throw
    }

    Remove-Item -Path $stamp -Force -ErrorAction SilentlyContinue

    $size = (Get-Item $status.Path).Length

    # Compare against what the server said before recording anything. A short file here
    # means the transfer ended early, and writing its length into the manifest would make
    # every later -Check and -Verify agree that the truncated file is the right one.
    if ($remote.Ok -and $remote.Size -gt 0 -and $size -ne $remote.Size) {
        Remove-Item -Path $status.Path -Force -ErrorAction SilentlyContinue
        throw "$($status.File) downloaded as $(Format-Size $size) but upstream reports $(Format-Size $remote.Size); the file has been removed, run again to retry"
    }

    $manifest[$status.File] = [ordered]@{
        size         = $size
        etag         = if ($remote.Ok) { $remote.ETag } else { $null }
        url          = $status.Url
        downloadedAt = (Get-Date).ToString("s")
    }

    Write-Host "  saved $(Format-Size $size)" -ForegroundColor Green
}

# ---------------------------------------------------------------------------

if (-not (Test-Path $Destination)) {
    New-Item -ItemType Directory -Path $Destination | Out-Null
}

$manifest = Read-Manifest
$targets = Get-Targets
$needsRemote = $Check -or $Update
$results = @()

foreach ($name in $targets) {
    $status = Get-ModelStatus $name $manifest
    if ($needsRemote) {
        $status = Compare-WithRemote $status
    }
    $results += $status
}

# Verify only: compare what is on disk against what was recorded, touch nothing.
if ($Verify) {
    $bad = 0
    foreach ($status in $results) {
        if (-not $status.Present) {
            Write-Host ("{0,-12} missing" -f $status.Name) -ForegroundColor Yellow
            continue
        }
        if ($status.State -eq "corrupt") {
            $expected = Format-Size ([long]$status.Recorded.size)
            $actual = Format-Size $status.LocalSize
            Write-Host ("{0,-12} SIZE MISMATCH: {1} on disk, {2} recorded" -f $status.Name, $actual, $expected) -ForegroundColor Red
            $bad++
            continue
        }
        if (-not $status.Recorded) {
            Write-Host ("{0,-12} present, {1}, not in the manifest" -f $status.Name, (Format-Size $status.LocalSize)) -ForegroundColor DarkGray
            continue
        }
        Write-Host ("{0,-12} ok, {1}" -f $status.Name, (Format-Size $status.LocalSize)) -ForegroundColor Green
    }
    if ($bad -gt 0) {
        Write-Host "`nRe-download the mismatched files with -Force." -ForegroundColor Yellow
        exit 1
    }
    exit 0
}

# Check only: report and stop.
if ($Check) {
    foreach ($status in $results) {
        $color = switch -Wildcard ($status.State) {
            "current"  { "Green" }
            "outdated" { "Yellow" }
            "corrupt"  { "Red" }
            "missing*" { "Yellow" }
            default    { "DarkGray" }
        }
        $size = if ($status.Present) { Format-Size $status.LocalSize } else { "-" }
        Write-Host ("{0,-12} {1,-28} {2}" -f $status.Name, $status.State, $size) -ForegroundColor $color
    }

    if ($results | Where-Object { $_.State -eq "outdated" }) {
        Write-Host "`nRun with -Update to fetch the newer files." -ForegroundColor Yellow
    }
    exit 0
}

# Download, update, or force.
$downloaded = 0
foreach ($status in $results) {
    $should =
        $Force -or
        (-not $status.Present) -or
        ($status.State -eq "corrupt") -or
        ($Update -and $status.State -eq "outdated")

    if (-not $should) {
        $reason = if ($Update) { $status.State } else { "already present" }
        Write-Host ("{0,-12} {1}, {2}" -f $status.Name, $reason, (Format-Size $status.LocalSize)) -ForegroundColor DarkGray
        continue
    }

    if ($status.State -eq "corrupt") {
        Write-Host ("{0,-12} size does not match the manifest, re-downloading" -f $status.Name) -ForegroundColor Yellow
    }

    Save-Model $status $manifest
    $downloaded++
}

if ($downloaded -gt 0) {
    Write-Manifest $manifest
    Write-Host "`nUpdated $(Get-ManifestPath)" -ForegroundColor DarkGray
}
