@echo off
setlocal
cd /d "%~dp0"

title yuki.ai - Local Transformer

if not exist ".venv\Scripts\python.exe" (
    echo [yuki.ai] Virtual environment not found at .venv\
    echo Run the setup commands in README.md first:
    echo   python -m venv .venv
    echo   .\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu126
    echo   .\.venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

if not exist "yuki_ai.pt" if not exist "my_ai.pt" (
    echo [yuki.ai] No model checkpoint found ^(yuki_ai.pt or my_ai.pt^).
    echo Train a model first with: .\.venv\Scripts\python.exe train.py
    echo Then export lightweight FP16 weights with: .\.venv\Scripts\python.exe export_weights.py
    echo.
    pause
    exit /b 1
)

echo [yuki.ai] Starting local server at http://127.0.0.1:7860 ...
".venv\Scripts\python.exe" app.py --open %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [yuki.ai] Server exited with code %EXIT_CODE%.
    pause
)

endlocal
