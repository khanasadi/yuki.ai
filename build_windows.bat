@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist build\cpu-wheel\llama_cpp\lib\llama.dll (
    .venv\Scripts\python.exe -m pip install --no-deps --target build/cpu-wheel --only-binary=:all: --index-url https://abetlen.github.io/llama-cpp-python/whl/cpu/ llama-cpp-python==0.3.36 || exit /b 1
)
set "LIB=%CD%\.venv\Lib\site-packages\nvidia"
set "PATH=%LIB%\cublas\bin;%LIB%\cuda_runtime\bin;%PATH%"
".venv\Scripts\python.exe" -m PyInstaller --clean --noconfirm --onedir --noconsole ^
    --icon=yuki.ico --name yuki.ai ^
    --add-data "webui;webui" --add-data "yuki.ico;." ^
    --add-data "build/cpu-wheel/llama_cpp/lib/*.dll;cpu" ^
    --hidden-import app --collect-all llama_cpp --collect-all webview ^
    --exclude-module torch --exclude-module matplotlib --exclude-module transformers ^
    --add-binary "%LIB%\cublas\bin\cublas*64_12.dll;." ^
    --add-binary "%LIB%\cuda_runtime\bin\cudart64_12.dll;." ^
    desktop_app.py
set "result=%errorlevel%"
popd
exit /b %result%
