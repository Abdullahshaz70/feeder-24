@echo off
rem FEEDER-24 demo launcher. Double-click to start the backend and a public tunnel.
rem Options pass through, e.g.  start_demo.bat -KeepRunning   or   start_demo.bat -NoTunnel
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_demo.ps1" %*
echo.
pause
