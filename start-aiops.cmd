@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0aiops-app.ps1" start %*
if errorlevel 1 pause
