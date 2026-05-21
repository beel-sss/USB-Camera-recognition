@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

title Deploy - ConveyorVision

cd /d "%~dp0"

echo ============================================
echo   ConveyorVision Deployment Tool
echo ============================================
echo.

:: Step 1: Check Python
echo [1/5] Checking Python...
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found!
    echo.
    echo Please install Python 3.10 - 3.12 first:
    echo   https://www.python.org/downloads/
    echo.
    echo IMPORTANT: Check "Add Python to PATH" during installation!
    pause
    exit /b 1
)
for /f "tokens=2 delims=. " %%v in ('python --version 2^>^&1') do set PYVER_MAJOR=%%v
for /f "tokens=3 delims=. " %%v in ('python --version 2^>^&1') do set PYVER_MINOR=%%v
echo        Found Python %PYVER_MAJOR%.%PYVER_MINOR%

if %PYVER_MAJOR% LSS 3 (
    echo [ERROR] Python version too old (need 3.10+)
    pause
    exit /b 1
)
if %PYVER_MAJOR% EQU 3 if %PYVER_MINOR% LSS 10 (
    echo [ERROR] Python 3.%PYVER_MINOR% too old (need 3.10+)
    pause
    exit /b 1
)
if %PYVER_MAJOR% GTR 3 (
    echo [WARN]  Python %PYVER_MAJOR%.%PYVER_MINOR% is very new, may have compatibility issues
    echo         Recommended: Python 3.10 - 3.12
)
echo.

:: Step 2: Create virtual environment
echo [2/5] Creating virtual environment...
if exist ".venv" (
    echo        .venv already exists, removing old one...
    rmdir /s /q .venv
)
python -m venv .venv
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create virtual environment
    pause
    exit /b 1
)
echo        Virtual environment created: .venv
echo.

:: Step 3: Activate and upgrade pip
echo [3/5] Upgrading pip...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip --quiet
if %errorlevel% neq 0 (
    echo [WARN]  pip upgrade failed, continuing anyway...
)
echo        Pip upgraded
echo.

:: Step 4: Install dependencies
echo [4/5] Installing dependencies (this may take several minutes)...
echo.

:: Detect CPU-only for smaller download
set TORCH_EXTRA=
python -c "import torch; print(torch.cuda.is_available())" >nul 2>&1
if errorlevel 1 (
    echo        No GPU detected, installing CPU-only PyTorch (smaller download)...
    set TORCH_EXTRA=torch --index-url https://download.pytorch.org/whl/cpu
)

pip install -r requirements.txt --quiet
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Dependency installation failed!
    echo.
    echo Try running manually:
    echo   .venv\Scripts\activate
    echo   pip install -r requirements.txt
    pause
    exit /b 1
)
echo        All dependencies installed
echo.

:: Step 5: Create necessary directories
echo [5/5] Creating directories...
if not exist "config" mkdir config
if not exist "captures" mkdir captures
if not exist "models" mkdir models
if not exist "weights" mkdir weights
if not exist "training_tasks" mkdir training_tasks
echo        Directories ready
echo.

:: Verify installation
echo.
echo ============================================
echo   Verifying installation...
echo ============================================
python -c "import cv2; print('  OpenCV:', cv2.__version__)"
python -c "from ultralytics import YOLO; print('  Ultralytics: OK')"
python -c "import yaml; print('  PyYAML: OK')"
python -c "import numpy; print('  NumPy:', numpy.__version__)"
python -c "import torch; print('  PyTorch:', torch.__version__, '(CPU)' if not torch.cuda.is_available() else '(GPU)')"
python -c "from PIL import Image; print('  Pillow: OK')
echo.
echo ============================================
echo   Deployment Complete!
echo ============================================
echo.
echo To start the program:
echo   double-click start.bat
echo.
echo Or run manually:
echo   .venv\Scripts\activate
echo   python main.py
echo.
pause
