#Requires -Version 5.1
<#
.SYNOPSIS
    Creates an isolated `.venv` in the repository and installs CUDA-enabled PyTorch 2.x + dependencies.
    Does NOT modify your global Python / Anaconda installation.
#>
param(
    [string]$CudaIndexUrl = "https://download.pytorch.org/whl/cu124"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

Write-Host "=== [1/4] Locating Python 3.10+ interpreter ===" -ForegroundColor Cyan
$BasePy = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $BasePy = "py"
    $BaseArgs = @("-3.10")
} elseif (Test-Path "C:\ProgramData\anaconda3\python.exe") {
    $BasePy = "C:\ProgramData\anaconda3\python.exe"
    $BaseArgs = @()
} else {
    $BasePy = "python"
    $BaseArgs = @()
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "Creating virtual environment in .\.venv ..." -ForegroundColor Cyan
    & $BasePy @BaseArgs -m venv .venv
}

$VenvPy = Join-Path (Get-Location) ".venv\Scripts\python.exe"

Write-Host "=== [2/4] Upgrading pip, setuptools, wheel ===" -ForegroundColor Cyan
& $VenvPy -m pip install --upgrade pip setuptools wheel

Write-Host "=== [3/4] Installing CUDA-enabled PyTorch ($CudaIndexUrl) ===" -ForegroundColor Cyan
& $VenvPy -m pip install torch --index-url $CudaIndexUrl

Write-Host "=== [4/4] Installing PreTrain dependencies & editable package ===" -ForegroundColor Cyan
& $VenvPy -m pip install -r requirements.txt
& $VenvPy -m pip install -e . --no-deps

Write-Host "`n=== Verifying GPU & CUDA visibility ===" -ForegroundColor Green
& $VenvPy -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
