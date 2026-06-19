@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\liverse.exe" (
    echo LiveVerse is not installed.
    echo Run this command in PowerShell first:
    echo   powershell -ExecutionPolicy Bypass -File .\install-windows.ps1
    pause
    exit /b 1
)

".venv\Scripts\liverse.exe"
set EXIT_CODE=%ERRORLEVEL%

if not "%EXIT_CODE%"=="0" if not "%EXIT_CODE%"=="130" (
    echo.
    echo LiveVerse stopped with error %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%
