@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist "%~dp0scripts\launch_app.ps1" (
  echo The startup files are missing. Extract the complete SHINARI-2D archive again.
  pause
  exit /b 1
)
where powershell.exe >nul 2>nul
if errorlevel 1 (
  echo Windows PowerShell is unavailable. Ask your PC administrator for help.
  pause
  exit /b 1
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch_app.ps1" -Application preprocess
set "SHINARI_LAUNCH_EXIT=%ERRORLEVEL%"
if not "%SHINARI_LAUNCH_EXIT%"=="0" (
  echo SHINARI-2D could not start. Check the messages above.
  echo On a managed PC, show the messages above to your administrator.
  pause
  exit /b %SHINARI_LAUNCH_EXIT%
)
exit /b 0
