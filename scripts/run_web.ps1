<#
.SYNOPSIS
    Launch the FastAPI + React web UI for ContosoForge.

.DESCRIPTION
    Starts uvicorn serving web.api:app on port 8502.
    First syncs .venv with uv.lock (creating it if missing), installing what is
    missing without removing extras such as pytest.

.PARAMETER Reload
    Pass -Reload to enable auto-reload during development.

.PARAMETER SkipSync
    Start with .venv as it is, without syncing it first.

.PARAMETER PauseOnError
    Wait for Enter before exiting on an error, so a double-clicked window
    stays open long enough to read the message (used by "Open Web UI.cmd").

.PARAMETER Host_
    Address to listen on (default 127.0.0.1). The server answers only requests
    for localhost, so another address is added to WEB_ALLOWED_HOSTS for this run.
    With 0.0.0.0 the browser opens 127.0.0.1; to reach the UI from another
    computer, add this computer's name or address to WEB_ALLOWED_HOSTS.

.EXAMPLE
    .\scripts\run_web.ps1
    .\scripts\run_web.ps1 -Reload
#>
param(
    [switch]$Reload,
    [int]$Port = 8502,
    [string]$Host_ = "127.0.0.1",
    [switch]$SkipSync,
    [switch]$PauseOnError
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Resolve repo root (script lives in <repo>/scripts/)
$ScriptDir  = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RepoRoot   = (Resolve-Path (Join-Path $ScriptDir "..")).Path

. (Join-Path $ScriptDir "_common.ps1")

function Stop-WebLauncher {
    param([string]$Message)
    Write-Host $Message -ForegroundColor Red
    if ($PauseOnError) { Read-Host "Press Enter to close" | Out-Null }
    exit 1
}

Push-Location $RepoRoot
try {
    $VenvActivate = Join-Path $RepoRoot ".venv\Scripts\Activate.ps1"

    # Bring .venv up to date with uv.lock (creating it if missing). -Inexact
    # installs what is missing and never removes extras such as pytest.
    if (-not $SkipSync) {
        Write-Host "Checking the Python environment..." -ForegroundColor DarkGray
        $Sync = Join-Path $ScriptDir "sync_venv.ps1"
        & $Sync -Quiet -Inexact
        if ($LASTEXITCODE -ne 0) {
            # Run it again without -Quiet to show why it failed.
            & $Sync -Inexact
        }
        if ($LASTEXITCODE -ne 0) {
            if (-not (Test-Path $VenvActivate)) {
                Stop-WebLauncher "Could not create the Python environment. Read the messages above."
            }
            Write-Host "Could not update .venv; starting with it as it is." -ForegroundColor Yellow
        }
    }

    # Activate venv if present
    if (Test-Path $VenvActivate) {
        Write-Host "Activating virtual environment..." -ForegroundColor DarkGray
        & $VenvActivate
    }

    # Windows PowerShell 5.1 turns native stderr into errors under "Stop";
    # judge the import check by its exit code instead.
    $ErrorActionPreference = "Continue"
    python -c "import fastapi, uvicorn" 2>$null
    $DepsOk = $LASTEXITCODE -eq 0
    $ErrorActionPreference = "Stop"
    if (-not $DepsOk) {
        Stop-WebLauncher "The web dependencies are missing. Run .\scripts\sync_venv.ps1, then try again."
    }

    # Check port availability before launching
    try {
        $listener = [System.Net.Sockets.TcpClient]::new()
        $listener.Connect($Host_, $Port)
        $listener.Close()
        Stop-WebLauncher "Port $Port is already in use. Choose a different port with -Port."
    } catch [System.Net.Sockets.SocketException] {
        # Port is available (connection refused = nobody listening)
    }

    # Launch
    # web/api.py answers only requests for localhost: allow the chosen address
    # too, and open a wildcard bind through 127.0.0.1.
    $BrowseHost = $Host_
    if ($Host_ -in @("0.0.0.0", "::", "[::]")) {
        $BrowseHost = "127.0.0.1"
    } elseif ($Host_ -notin @("127.0.0.1", "localhost", "::1", "[::1]")) {
        $Allowed = @(@($env:WEB_ALLOWED_HOSTS -split ",") | Where-Object { $_ -and $_.Trim() })
        $env:WEB_ALLOWED_HOSTS = (@($Allowed) + $Host_.Trim("[]")) -join ","
    }
    $Url = "http://${BrowseHost}:${Port}"
    $UvicornArgs = @("--host", $Host_, "--port", $Port)
    if ($Reload) { $UvicornArgs += "--reload" }

    Write-Host ""
    Write-Host "Starting web UI at $Url" -ForegroundColor Cyan
    Write-Host "Press Ctrl+C to stop." -ForegroundColor DarkGray
    Write-Host ""

    # Open browser after a short delay (non-blocking)
    Start-Job -ScriptBlock {
        param($u)
        Start-Sleep -Milliseconds 1500
        Start-Process $u
    } -ArgumentList $Url | Out-Null

    python -m uvicorn web.api:app @UvicornArgs
    if ($LASTEXITCODE -ne 0) {
        Stop-WebLauncher "The web UI stopped with exit code $LASTEXITCODE. Read the messages above."
    }
}
finally {
    Pop-Location
}
