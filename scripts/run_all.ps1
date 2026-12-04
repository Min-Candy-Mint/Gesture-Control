# One-command pipeline: build data -> train baseline -> evaluate -> figures -> report.
#
# Usage:
#   .\scripts\run_all.ps1                 # full run (dataset build + baseline train + finalize)
#   .\scripts\run_all.ps1 -SkipTrain      # reuse existing weights, only refresh metrics/figures/report
#   .\scripts\run_all.ps1 -Queue          # run the comparison experiments too
#
# Notes:
#   * uses the repo-local .venv (torch 2.4 + ultralytics + onnxruntime already installed)
#   * the report step needs the DSH bundled python (has python-docx)
param(
    [switch]$SkipTrain,
    [switch]$SkipData,
    [switch]$Queue,
    [string]$RunName = "yolo11n_640"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { throw "venv not found: $py" }

function Step($text) { Write-Host "`n=== $text ===" -ForegroundColor Cyan }

if (-not $SkipData) {
    Step "build dataset"
    & $py src\build_dataset.py build --cap 3000 --neg_ratio 0.15
    & $py tools\check_dataset.py
}

if (-not $SkipTrain) {
    Step "train $RunName (80 epoch cap, early stop patience 15)"
    & $py src\train.py --epochs 80 --batch 32 --imgsz 640 --workers 0 --name $RunName `
        --extra "cache=ram,close_mosaic=15"
}

if ($Queue) {
    Step "comparison experiments (E2 / E4 / E3)"
    & $py tools\run_queue.py
}

Step "finalise: evaluate, export ONNX, figures, summary"
& $py tools\finalize.py

$bundled = Join-Path $env:APPDATA "tokenworks-desktop-harness\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
if (Test-Path $bundled) {
    Step "report docx"
    & $bundled tools\make_report_docx.py --out "docs\基于目标检测的手势操控_大作业报告.docx"
} else {
    Write-Warning "bundled python not found; skip report generation"
}

Step "done"
Write-Host "results: docs\RESULTS.md"
Write-Host "report : docs\基于目标检测的手势操控_大作业报告.docx"
