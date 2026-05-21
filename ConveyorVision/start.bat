@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

title ConveyorVision v2.0

cd /d "%~dp0"

echo ============================================
echo   ConveyorVision v2.0
echo ============================================
echo.

:: Check Python
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found!
    echo.
    echo Please run deploy.bat first, or install Python 3.10+
    echo   Download: https://www.python.org/downloads/
    goto :error_exit
)

:: Use virtual environment if available, otherwise system Python
set "PY=python"
if exist ".venv\Scripts\python.exe" (
    set "PY=.venv\Scripts\python.exe"
    call .venv\Scripts\activate.bat >nul 2>&1
    echo [INFO] Using virtual environment: .venv
) else (
    echo [INFO] Using system Python
)
echo.

:: Quick dependency check
"%PY%" -c "import cv2; import yaml; from PIL import Image" >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARN] Missing dependencies detected
    echo        Run deploy.bat to install all dependencies
    echo.
    echo Attempting auto-install...
    "%PY%" -m pip install opencv-python PyYAML Pillow --quiet 2>nul
)

:: Create necessary directories
if not exist "config" mkdir config
if not exist "captures" mkdir captures
if not exist "models" mkdir models
if not exist "weights" mkdir weights
if not exist "training_tasks" mkdir training_tasks

:: Start program
echo [START] Launching...
echo -------------------------------------------
"%PY%" main.py
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Program exited with code %errorlevel%
    goto :error_exit
)

echo.
echo Program exited normally
goto :normal_exit

:error_exit
echo.
echo -------------------------------------------
pause >nul
exit /b 1

:normal_exit
endlocal
exit /b 0
