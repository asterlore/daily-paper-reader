# Full local DPR pipeline with GPU Ollama embedding (Windows PowerShell 7+).
# First use: .\scripts\run_dpr_local.ps1 -Setup -Days 10
# Subsequent: .\scripts\run_dpr_local.ps1 -Days 30 -TimeShards
[CmdletBinding()]
param(
    [ValidateRange(1, 30)][int] $Days = 10,
    [string] $StartDate = "",
    [string] $EndDate = "",
    [string] $ProfileTag = "en-de",
    [ValidateSet("auto", "standard", "skims")][string] $Mode = "auto",
    [ValidateSet("all", "accepted_only")][string] $AcceptanceMode = "all",
    [ValidateRange(1, 128)][int] $BatchSize = 16,
    [string] $OllamaUrl = "http://localhost:11434",
    [switch] $TimeShards,
    [switch] $Setup,
    [switch] $CheckOnly,
    [switch] $DryRun
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$venvDir = Join-Path $root ".venv"
$venvPython = Join-Path $venvDir "Scripts\python.exe"
$runner = Join-Path $root "scripts\run_dpr_local.py"

if (-not (Test-Path -LiteralPath $runner)) {
    throw "Cannot find scripts/run_dpr_local.py. Check out the correct DPR branch."
}
if (-not (Test-Path -LiteralPath $venvPython)) {
    if (-not $Setup) {
        throw "Missing .venv Python. First run: .\scripts\run_dpr_local.ps1 -Setup -Days 10"
    }
    Write-Host "[SETUP] Creating isolated Python environment in .venv"
    $created = $false
    if (Get-Command "py" -ErrorAction SilentlyContinue) {
        & py -3.11 -m venv $venvDir
        $created = ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $venvPython))
    }
    if (-not $created) {
        if (-not (Get-Command "python" -ErrorAction SilentlyContinue)) {
            throw "Python 3.11+ not found. Install Python and retry with -Setup."
        }
        & python -m venv $venvDir
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $venvPython)) {
            throw "Failed creating .venv; check your installed Python version."
        }
    }
}
if ($Setup) {
    Write-Host "[SETUP] Installing DPR requirements (without Torch/SentenceTransformers; Ollama provides embeddings)"
    & $venvPython -m pip install -r (Join-Path $root "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency install failed; check pip logs and rerun with -Setup."
    }
}

$arguments = @(
    $runner,
    "--days", "$Days",
    "--profile-tag", $ProfileTag,
    "--mode", $Mode,
    "--acceptance-mode", $AcceptanceMode,
    "--ollama-url", $OllamaUrl,
    "--batch-size", "$BatchSize"
)
if ($StartDate -or $EndDate) {
    $arguments += @("--start-date", $StartDate, "--end-date", $EndDate)
}
if ($TimeShards) { $arguments += "--time-shards" }
if ($CheckOnly) { $arguments += "--check-only" }
if ($DryRun) { $arguments += "--dry-run" }

$logDir = Join-Path $root "logs"
if (-not (Test-Path -LiteralPath $logDir)) {
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
}
$logFile = Join-Path $logDir ("dpr-local-{0}.log" -f (Get-Date -Format "yyyyMMdd-HHmmss"))
if (-not $DryRun -and -not $CheckOnly) {
    $arguments += @("--log-file", $logFile)
    Write-Host "[INFO] Full local DPR run. Log: $logFile"
}

Push-Location $root
try {
    & $venvPython @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "DPR exited with code $LASTEXITCODE. See the console / log above."
    }
    if (-not $DryRun -and -not $CheckOnly) {
        Write-Host "[OK] Local pipeline completed. Reports are in docs/ and archive/<run>/recommend/."
        Write-Host "[INFO] No GitHub push was performed. Review local outputs before publishing."
    }
} finally {
    Pop-Location
}
