@echo off
rem Start Welder in safe mode: no splash screen, no floating panel windows, the default layout
rem (the saved layout is kept as layout.ini.bak). Use this if Welder opens to a blank window or
rem closes right after the splash screen.
cd /d "%~dp0"
rem A dev build (Preferences > Dev mode) that won't start: offer the release's files back first.
if exist "%~dp0.dev\revert.bat" (
  echo A dev build is installed on top of this Welder ^(Preferences ^> Dev mode^).
  choice /c YN /m "Put the release's own files back first"
  if not errorlevel 2 call "%~dp0.dev\revert.bat"
  cd /d "%~dp0"
)
set OFX_PLUGIN_PATH=%CD%\ofx-test-plugins;%OFX_PLUGIN_PATH%
start "" "%~dp0bin\welder_ui.exe" --safe-mode %*
