# ------------------------------------------------------------
# Sync (create/update) a project virtual environment
#
# Behavior:
#   - Uses uv exclusively for locked, reproducible installs from uv.lock
#   - Resolves project root (walks upward for .git / pyproject.toml)
#   - Creates the venv if missing (or recreates with -Force)
#   - uv only reinstalls when the lockfile changed (native incremental sync)
#   - If uv is not installed, the script stops and tells you how to get it
#
# Exit codes:
#   0 = OK
#   1 = failure (uv missing, uv sync failed)
#
# Usage:
#   .\scripts\sync_venv.ps1
#   .\scripts\sync_venv.ps1 -Force
#   .\scripts\sync_venv.ps1 -Dev
#   .\scripts\sync_venv.ps1 -Minimal             # core deps including both database drivers
#   .\scripts\sync_venv.ps1 -Extras sql          # core deps including both database drivers
#   .\scripts\sync_venv.ps1 -Quiet
#   .\scripts\sync_venv.ps1 -Inexact            # install what is missing, remove nothing
#
# The launchers (run_generator.ps1, run_web.ps1) sync with -Inexact, so a
# venv set up with the dev extra keeps pytest, httpx and ruff.
#
# Both database drivers are core dependencies. The sql/postgres extras remain
# compatibility aliases; -Minimal skips only optional extras. See README.
# ------------------------------------------------------------

[CmdletBinding()]
param(
    [string]$VenvDir = ".venv",
    [switch]$Force,
    [switch]$Dev,
    # Optional-dependency extras to install (installed by default).
    [string[]]$Extras = @(),
    [switch]$Minimal,
    [switch]$Quiet,
    [switch]$Inexact,
    [string]$ProjectRoot
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

. (Join-Path $PSScriptRoot "_common.ps1")

# Helper to conditionally log
function Log {
    param([string]$Msg, [string]$Level = "info")
    if (-not $Quiet) { Write-Step $Msg -Level $Level }
}

try {
    $RootPath = if ($ProjectRoot) { (Resolve-Path $ProjectRoot).Path } else { Resolve-ProjectRoot -StartDir $PSScriptRoot }
    $VenvPath = Join-Path $RootPath $VenvDir

    Log "Project root  : $RootPath"
    Log "Venv path     : $VenvPath"

    # Require uv — this project standardizes on uv for reproducible installs.
    Assert-UvAvailable

    # Handle -Force: remove existing venv
    if ($Force -and (Test-Path -LiteralPath $VenvPath)) {
        Log "Removing existing venv (-Force)..." -Level warn
        Remove-Item -LiteralPath $VenvPath -Recurse -Force
    }

    Log "Using uv sync (locked dependencies)" -Level ok

    $uvArgs = Build-UvSyncArgs -ProjectRoot $RootPath -Dev:$Dev -Minimal:$Minimal -Extras $Extras -Quiet:$Quiet -Inexact:$Inexact
    Invoke-Checked -Exe "uv" -Arguments $uvArgs -ErrorMessage "uv sync failed."
    Log "Virtual environment synced successfully (uv, locked)." -Level ok
    exit 0
}
catch {
    Log "sync_venv failed: $($_.Exception.Message)" -Level err
    exit 1
}
