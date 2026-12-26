@echo off
setlocal
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start.ps1" %*
set "EXITCODE=%ERRORLEVEL%"
echo.
echo ANT NEST exit code: %EXITCODE%
pause
endlocal & exit /b %EXITCODE%
