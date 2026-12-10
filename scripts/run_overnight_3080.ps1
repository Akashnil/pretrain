#Requires -Version 5.1
<#
.SYNOPSIS
    Full Overnight Windows Desktop RTX 3080 (10 GB) Pre-Training Pipeline.
    1. Prevents Windows idle sleep while running (allowing monitors to turn off normally).
    2. Streams, decontaminates (13-gram + 50-byte), & shards ~2.35B 5-genre tokens (skips if already prepared).
    3. Trains ModernGPT-139M with NorMuon+AdamW, WSD Stage-2 cooldown, 1024->2048 context extension & CPU EMA.
    4. Exports PreTrainBench-compliant HF model and runs full head-to-head evaluation against OpenAI GPT-2!

.PARAMETER TargetHours
    Wall-clock budget in hours for the training phase (default: 9.0 hours). Automatically calibrates step budget
    after warmup so Stage-2 cooldown and evaluation finish cleanly before morning.

.PARAMETER ForcePrepareData
    Re-build data shards even if `data\shards\dataset_manifest.json` already exists.
#>
param(
    [double]$TargetHours = 9.0,
    [switch]$ForcePrepareData,
    [string]$Resume = "auto"
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$VenvPy = Join-Path (Get-Location) ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    throw "Virtual environment not found at .\.venv. Run `.\scripts\setup_windows.ps1` first."
}

# Win32 SetThreadExecutionState: keeps system & GPU awake overnight while letting display turn off
Add-Type -Namespace Win32 -Name PowerAwake -MemberDefinition @"
    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint esFlags);
"@ -ErrorAction SilentlyContinue

$ES_CONTINUOUS      = [uint32]2147483648 # 0x80000000
$ES_SYSTEM_REQUIRED = [uint32]1          # 0x00000001

New-Item -ItemType Directory -Force -Path "runs\stage1_139m_overnight_3080" | Out-Null
$LogPath = "runs\stage1_139m_overnight_3080\overnight_console.log"
$DashPath = Join-Path (Get-Location) "runs\stage1_139m_overnight_3080\dashboard.html"

# Helper: in Windows PowerShell 5.1, `2>&1` under `$ErrorActionPreference = "Stop"` aborts on any
# stderr warning or tqdm progress bar (`NativeCommandError`). Temporarily use `Continue`, unwrap
# stderr ErrorRecords to plain strings, tee to log, and check `$LASTEXITCODE` explicitly.
function Invoke-LoggedPython {
    param(
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$StepName
    )
    $PrevEAP = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $VenvPy @Arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $LogPath -Append
        $ExitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $PrevEAP
    }
    if ($ExitCode -ne 0) {
        throw "$StepName failed with exit code $ExitCode."
    }
}

# Write an initial status dashboard immediately so opening dashboard.html during Step 1 works right away
if (-not (Test-Path $DashPath)) {
    @"
<!DOCTYPE html><html><head><meta charset="utf-8"/><meta http-equiv="refresh" content="15"/>
<title>PreTrain Live Monitor</title>
<style>body{background:#020617;color:#e2e8f0;font-family:system-ui,sans-serif;padding:32px;}</style></head>
<body><h2>PreTrain Overnight Run — Preparing 5-Genre Dataset Shards (Step 1/3)...</h2>
<p style="color:#94a3b8;">This page auto-refreshes every 15 seconds and will switch to live GPU training charts automatically once Step 2/3 begins (~10-15 mins).</p>
</body></html>
"@ | Set-Content -Path $DashPath -Encoding UTF8
}

Write-Host "==========================================================================" -ForegroundColor Green
Write-Host " PreTrain Stage-1 Overnight Run (RTX 3080 10GB) | Target: $TargetHours hrs" -ForegroundColor Green
Write-Host " Console log mirrored to : $LogPath" -ForegroundColor Green
Write-Host " Live browser dashboard  : $DashPath" -ForegroundColor Green
Write-Host " Windows idle sleep temporarily inhibited (monitors can still sleep)." -ForegroundColor Green
Write-Host "==========================================================================" -ForegroundColor Green

[Win32.PowerAwake]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null

try {
    $ManifestPath = "data\shards\dataset_manifest.json"
    $NeedPrep = $ForcePrepareData.IsPresent -or (-not (Test-Path $ManifestPath))
    if (-not $NeedPrep) {
        $Manifest = Get-Content $ManifestPath -Raw | ConvertFrom-Json
        if ($Manifest.preset -ne "overnight_3080" -and $Manifest.preset -ne "extended_3080") {
            $NeedPrep = $true
        }
    }

    if ($NeedPrep) {
        Write-Host "`n>>> [Step 1/3] Preparing 880M-Token Decontaminated 5-Genre Shards & 49k BPE Tokenizer <<<" -ForegroundColor Cyan
        Invoke-LoggedPython -StepName "Data preparation" -Arguments @("-u", "-m", "pretrain.data.prepare", "--preset", "overnight_3080", "--data-dir", "data")
    } else {
        Write-Host "`n>>> [Step 1/3] Reusing existing 'overnight_3080' shards in .\data\shards <<<" -ForegroundColor Cyan
    }

    Write-Host "`n>>> [Step 2/3] Launching ModernGPT-139M Overnight Pre-Training ($TargetHours hrs) <<<" -ForegroundColor Cyan
    Invoke-LoggedPython -StepName "Training" -Arguments @("-u", "train.py", "--config", "configs\stage1_139m_overnight_3080.yaml", "--resume", $Resume, "--target-hours", "$TargetHours")

    Write-Host "`n>>> [Step 3/3] Running Full Honest Evaluation vs. OpenAI GPT-2 (124M & 355M) <<<" -ForegroundColor Cyan
    Invoke-LoggedPython -StepName "Evaluation" -Arguments @("-u", "eval.py", "--model", "runs\stage1_139m_overnight_3080\final_model", "--data-dir", "data", "--compare-gpt2", "--compare-gpt2-medium")

    Write-Host "`n=== OVERNIGHT RUN COMPLETE! ===" -ForegroundColor Green
    Write-Host "Exported HF Model : runs\stage1_139m_overnight_3080\final_model" -ForegroundColor Green
    Write-Host "Benchmark Report  : runs\stage1_139m_overnight_3080\eval_report.md" -ForegroundColor Green
} finally {
    [Win32.PowerAwake]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
    Write-Host "Restored default Windows sleep policy." -ForegroundColor DarkGray
}
