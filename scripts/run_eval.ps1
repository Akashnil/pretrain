#Requires -Version 5.1
<#
.SYNOPSIS
    Evaluates any exported ModernGPT model side-by-side against official OpenAI GPT-2 checkpoints.
#>
param(
    [string]$ModelDir = "runs\stage1_139m_overnight_3080\final_model",
    [string]$DataDir = "data",
    [switch]$IncludeGpt2Medium,
    [switch]$Quick
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$VenvPy = Join-Path (Get-Location) ".venv\Scripts\python.exe"
$EvalArgs = @("eval.py", "--model", $ModelDir, "--data-dir", $DataDir, "--compare-gpt2")
if ($IncludeGpt2Medium) { $EvalArgs += "--compare-gpt2-medium" }
if ($Quick) { $EvalArgs += "--quick" }

& $VenvPy @EvalArgs
