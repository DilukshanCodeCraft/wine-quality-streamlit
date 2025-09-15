@echo off
echo ========================================
echo   Wine Quality Streamlit ML Project
echo ========================================
echo.

REM Check if Python is available
py --version >nul 2>&1
if %errorlevel% == 0 (
    echo ✓ Python found via py launcher!
    set PYTHON_CMD=py
    goto :install_deps
)

python --version >nul 2>&1
if %errorlevel% == 0 (
    echo ✓ Python found!
    set PYTHON_CMD=python
    goto :install_deps
)

echo ❌ Python not found!
pause
exit /b 1

:install_deps
echo Installing dependencies...
%PYTHON_CMD% -m pip install -r requirements.txt

if %errorlevel% neq 0 (
    echo ❌ Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo ✓ Dependencies installed!
echo.

:prepare_data
echo 📥 Preparing wine quality dataset...
cd data
%PYTHON_CMD% prepare_data.py
cd ..

if %errorlevel% neq 0 (
    echo ❌ Data preparation failed
    pause
    exit /b 1
)

echo.
echo ✓ Dataset prepared!
echo.

:train_model
echo 🤖 Training ML models...
cd notebooks
%PYTHON_CMD% model_training.py
cd ..

if %errorlevel% neq 0 (
    echo ❌ Model training failed
    pause
    exit /b 1
)

echo.
echo ✓ Models trained successfully!
echo.

:start_streamlit
echo 🚀 Starting Streamlit application...
echo.
echo Application will be available at: http://localhost:8501
echo Interactive wine quality prediction dashboard
echo.
echo Press Ctrl+C to stop the application
echo.

%PYTHON_CMD% -m streamlit run app.py

pause
