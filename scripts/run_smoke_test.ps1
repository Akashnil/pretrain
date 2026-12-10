#Requires -Version 5.1
<#
.SYNOPSIS
    Runs a ~5-minute end-to-end smoke test on your RTX 3080 (streams 30M real open tokens,
    trains 49k lossless BPE, trains 32M ModernGPT, exports HF model, and compares against GPT-2).
#>
param(
    [switch]$ForcePrepareData
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$VenvPy = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Virtual environment not found at .\.venv. Run `.\scripts\setup_windows.ps1` first."
}

if ($ForcePrepareData -or (-not (Test-Path "data_smoke\shards\dataset_manifest.json"))) {
    Write-Host "=== [1/3] Preparing 30M-token Decontaminated 5-Genre Smoke Dataset ===" -ForegroundColor Cyan
    & $VenvPy -m pretrain.data.prepare --preset smoke --data-dir data_smoke
} else {
    Write-Host "=== [1/3] Reusing existing prepared smoke dataset in .\data_smoke ===" -ForegroundColor Cyan
}

Write-Host "`n=== [2/3] Training 32M ModernGPT Smoke Model on RTX 3080 ===" -ForegroundColor Cyan
$SmokeCfg = Get-Content "configs\smoke_32m.yaml" -Raw
$SmokeCfg = $SmokeCfg -replace "data_dir: data", "data_dir: data_smoke"
Set-Content -Path "configs\_smoke_32m_active.yaml" -Value $SmokeCfg -Encoding UTF8
try {
    & $VenvPy train.py --config configs\_smoke_32m_active.yaml --resume none
} finally {
    Remove-Item "configs\_smoke_32m_active.yaml" -ErrorAction SilentlyContinue
}

Write-Host "`n=== [3/3] Running Quick Head-to-Head Evaluation vs. OpenAI GPT-2 (124M) ===" -ForegroundColor Cyan
& $VenvPy eval.py --model runs\smoke_32m\final_model --data-dir data_smoke --compare-gpt2 --quick
