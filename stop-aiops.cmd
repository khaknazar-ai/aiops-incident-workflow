@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0aiops-app.ps1" stop %*
if errorlevel 1 (
  pause
  exit /b 1
)
timeout /t 4 >nul 2>nul
exit /b 0
