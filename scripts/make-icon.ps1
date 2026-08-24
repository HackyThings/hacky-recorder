# Generate the source app icon, then hand it to Tauri to produce every size it needs.
#
# The mark is two stacked waveforms in different colors, which is what the app is: several
# tracks recorded at once and kept apart.
#
# Usage:  .\scripts\make-icon.ps1
# Then:   npx tauri icon .\icon-source.png

param([string]$Path = "icon-source.png", [int]$Size = 512)

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing

$bitmap = New-Object System.Drawing.Bitmap($Size, $Size)
$g = [System.Drawing.Graphics]::FromImage($bitmap)
$g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias

# Rounded dark plate.
$bg = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 22, 24, 29))
$g.FillRectangle($bg, 0, 0, $Size, $Size)

# Two waveforms, one per track, drawn as vertical bars around their own centre line.
$rand = New-Object System.Random 20260814
$tracks = @(
    @{ Center = $Size * 0.34; Color = [System.Drawing.Color]::FromArgb(255, 91, 157, 255) },
    @{ Center = $Size * 0.68; Color = [System.Drawing.Color]::FromArgb(255, 229, 72, 77) }
)

$barWidth = [int]($Size / 28)
$gap = [int]($barWidth / 2)
$margin = [int]($Size * 0.14)

foreach ($track in $tracks) {
    $brush = New-Object System.Drawing.SolidBrush $track.Color
    $x = $margin
    while ($x -lt ($Size - $margin)) {
        # Taper toward the edges so it reads as a clip rather than noise.
        $progress = ($x - $margin) / ($Size - 2 * $margin)
        $envelope = [Math]::Sin($progress * [Math]::PI)
        $amplitude = ($rand.NextDouble() * 0.55 + 0.25) * $envelope * ($Size * 0.16)
        if ($amplitude -lt 3) { $amplitude = 3 }

        $g.FillRectangle($brush, $x, [int]($track.Center - $amplitude), $barWidth, [int]($amplitude * 2))
        $x += $barWidth + $gap
    }
    $brush.Dispose()
}

$g.Dispose()
$bitmap.Save((Join-Path (Get-Location) $Path), [System.Drawing.Imaging.ImageFormat]::Png)
$bitmap.Dispose()

Write-Host "wrote $Path ($Size x $Size)" -ForegroundColor Green
Write-Host "next: npx tauri icon .\$Path" -ForegroundColor DarkGray
