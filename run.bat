@echo off
setlocal
cd /d "%~dp0"

title Pediatric Disease Risk Stratification

if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

echo Starting Pediatric Disease Risk Stratification interface...
echo Close this window to stop the server.
echo.

"%PY_EXE%" -m streamlit run app.py --browser.gatherUsageStats false
if errorlevel 1 (
    echo.
    echo Failed to launch Streamlit with "%PY_EXE%".
    pause
)
endlocal
