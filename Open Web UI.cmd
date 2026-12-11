@echo off
setlocal
rem ==================================================================
rem  ContosoForge - open the web UI
rem
rem  Double-click this file. Your browser opens the web UI, where you
rem  can change settings and generate datasets. Close this window to
rem  stop the web UI.
rem
rem  The first start sets up the Python environment, which takes a
rem  few minutes; later starts only check it is up to date.
rem ==================================================================

rem Port for the web UI; change it if 8502 is already in use
set "PORT=8502"

rem ==================================================================
rem  No changes needed below this line. The PowerShell call stays the
rem  last command so stopping the web UI leaves nothing else to run.
rem ==================================================================

cd /d "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_web.ps1" -Port %PORT% -PauseOnError
