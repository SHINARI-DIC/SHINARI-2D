@echo off
rem SHINARI-2D setup entry. The application and its own setup files are in the
rem SHINARI-2D folder next to this file; this file only starts that setup.
rem The next line hands control over without CALL, so it never returns here and
rem the exit code of SHINARI-2D\setup.bat becomes the exit code of this file.
if exist "%~dp0SHINARI-2D\setup.bat" "%~dp0SHINARI-2D\setup.bat" %*
echo.
echo ERROR: SHINARI-2D\setup.bat was not found next to this file.
echo.
echo If you opened this file from inside a ZIP, first right-click the ZIP and
echo choose "Extract All", then open setup.bat in the extracted folder.
echo Otherwise, extract the complete SHINARI-2D archive again. Keep this file
echo and the SHINARI-2D folder together.
echo.
pause
exit /b 1
