@echo off
rem RemoteSigned applies only to this PowerShell process, not Windows policy.
powershell.exe -NoLogo -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0setup.ps1" %*
if errorlevel 1 (
  echo.
  echo Setup did not complete. Read the error above and QUICKSTART.md.
  pause
  exit /b 1
)
echo.
echo You can now double-click Start ChatEMT.cmd.
pause
