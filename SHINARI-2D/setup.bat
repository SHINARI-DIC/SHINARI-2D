@echo off
setlocal
chcp 65001 >nul
title SHINARI-2D setup
cd /d "%~dp0"
echo.
echo SHINARI-2D setup / update is starting.
echo.
echo Close every running SHINARI-2D window before starting setup.
echo Setup stops if it detects a running SHINARI-2D application.
echo.
echo Setup downloads packages; duration depends on your PC and network.
echo On a PC with an NVIDIA GPU, setup may also prepare the GPU environment and
echo check that the GPU measures known displacements in three images.
echo The first GPU setup can take longer; the output may not change for a while.
echo Please do not close this window.
echo.
where powershell.exe >nul 2>nul
if errorlevel 1 (
  echo ERROR: powershell.exe was not found.
  echo Ask your administrator to check access to Windows PowerShell, then retry.
  echo.
  pause
  exit /b 1
)

if not exist "%~dp0setup.ps1" (
  echo The setup files are missing. Extract the complete SHINARI-2D archive again.
  pause
  exit /b 1
)

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1" -NoPause
set "SHINARI_SETUP_EXIT=%ERRORLEVEL%"

echo.
if "%SHINARI_SETUP_EXIT%"=="0" (
  echo SHINARI-2D setup finished.
  echo When the SHINARI-2D window appears, setup has succeeded.
  echo If it does not appear, open the SHINARI-2D desktop shortcut
  echo or Start_SHINARI-2D.bat in the SHINARI-2D folder.
  echo Check the final GPU status above. If a red GPU error is shown, CPU analysis is still available.
  echo To enable GPU analysis in that case, follow the next step shown with the error.
) else (
  echo SHINARI-2D setup failed. Exit code: %SHINARI_SETUP_EXIT%
  echo See README.md or GETTING_STARTED_JA.md in the SHINARI-2D folder for troubleshooting and report contacts.
  echo Review messages for personal information before sharing them.
)
echo.
pause
exit /b %SHINARI_SETUP_EXIT%
