@echo off
echo ============================================================
echo   Credit Card Fraud Detection System - Windows Setup
echo ============================================================
echo.

:: Check Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not found in PATH.
    echo Please install Python from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

echo [OK] Python found.
python --version

:: Create virtual environment
echo.
echo [STEP 1] Creating virtual environment...
python -m venv venv
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
)
echo [OK] Virtual environment created.

:: Activate virtual environment
echo.
echo [STEP 2] Activating virtual environment...
call venv\Scripts\activate.bat

:: Upgrade pip
echo.
echo [STEP 3] Upgrading pip...
python -m pip install --upgrade pip --quiet

:: Install dependencies
echo.
echo [STEP 4] Installing dependencies from requirements.txt...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install some packages.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Setup Complete! 
echo ============================================================
echo.
echo To run the project:
echo   1. Activate the environment : venv\Scripts\activate
echo   2. Run the pipeline         : python main.py
echo   3. Open the notebook        : jupyter notebook notebooks/fraud_detection.ipynb
echo.
pause
