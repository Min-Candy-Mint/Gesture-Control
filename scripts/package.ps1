# Build a submission zip: report (docx/pdf), code, docs, figures. Excludes data,
# runs, .venv and caches so the archive stays small and reproducible.
#
# Usage: .\scripts\package.ps1 [-Out "submission.zip"] [-DryRun]
param(
    [string]$Out = "submission.zip",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$include = @(
    "README.md", ".gitignore",
    "src", "tools", "scripts", "docs",
    "requirements.txt"
)
$exclude = @("*.pyc", "__pycache__", "*.log")

$files = @()
foreach ($item in $include) {
    if (-not (Test-Path $item)) { continue }
    if (Test-Path $item -PathType Leaf) {
        $files += Get-Item $item
    } else {
        $files += Get-ChildItem -Path $item -Recurse -File |
            Where-Object { $_.FullName -notmatch "__pycache__" -and $_.Extension -ne ".pyc" }
    }
}
# figures referenced by the report
if (Test-Path "reports/figs") {
    $files += Get-ChildItem -Path "reports/figs" -File -Include *.png, *.jpg -Recurse |
        Where-Object { $_.Name -notmatch "ep1|_150" }
}
$files = $files | Sort-Object FullName -Unique

Write-Host "files: $($files.Count)"
$total = ($files | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("total size: {0:N1} MB" -f $total)
foreach ($f in $files) {
    Write-Host ("  {0,8:N0} KB  {1}" -f ($f.Length / 1KB), $f.FullName.Replace($root + "\", ""))
}

if ($DryRun) { Write-Host "dry run, nothing written"; exit 0 }

if (Test-Path $Out) { Remove-Item $Out -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::Open($Out, "Create")
try {
    foreach ($f in $files) {
        $rel = $f.FullName.Substring($root.Length + 1)
        [System.IO.Compression.ZipFileExtensions]::CreateEntryFromFile($zip, $f.FullName, $rel) | Out-Null
    }
} finally {
    $zip.Dispose()
}
Write-Host "wrote $Out"
