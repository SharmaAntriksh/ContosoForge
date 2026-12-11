@echo off
setlocal
rem ==================================================================
rem  ContosoForge - generate a dataset
rem
rem  Double-click this file to generate a dataset with the settings in
rem  config.yaml and models.yaml.
rem
rem  To change rows, customers, dates or the output format, edit
rem  config.yaml (scale, defaults.dates, sales.file_format), save it,
rem  then double-click this file again.
rem ==================================================================

cd /d "%~dp0"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_generator.ps1"
set "EXITCODE=%ERRORLEVEL%"

echo.
if not "%EXITCODE%"=="0" goto failed
echo Done. The dataset is in a new timestamped folder inside the output
echo folder that config.yaml names in defaults.final_output.
goto finish

:failed
echo The run failed with exit code %EXITCODE%. Read the messages above.

:finish
echo.
pause
exit /b %EXITCODE%
