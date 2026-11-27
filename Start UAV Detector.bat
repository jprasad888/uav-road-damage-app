@echo off
rem Double-click this after cloning: sets everything up on the first run, then starts the app.
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_app.ps1"
if errorlevel 1 pause
