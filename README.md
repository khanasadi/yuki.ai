# yuki.ai

A local coding and chat assistant. Ask Yuki to debug a function, explain an error, draft an email or carry a conversation across several turns. It runs [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF) in Q4_K_M format through llama-cpp-python. No API key or subscription required.

## Run from source

Use 64-bit Python 3.11 or newer and Git. Leave about 10 GB free for dependencies and the model.

1. Clone the project:

   ```sh
   git clone --depth 1 https://github.com/khanasadi/yuki.ai.git
   cd yuki.ai
   ```

2. Run `launch_yuki.bat` on Windows or `bash launch_yuki.sh` on macOS and Linux. The launcher sets up a virtual environment and opens http://127.0.0.1:7860 in your browser.

The first launch downloads a 4.68 GB file from Hugging Face into `models/`. The progress bar shows downloaded bytes. Retry resumes an interrupted transfer when the server supports it. The app checks SHA-256 before loading. Later launches use local files. You can also put the exact file `qwen2.5-coder-7b-instruct-q4_k_m.gguf` there yourself. The pinned revision and checksum are in `llama_engine.py`.

## Windows desktop

If you have the packaged folder, open `yuki.ai.exe`. Keep `_internal` beside it. You do not need Python. Use a writable folder and the [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/). The desktop app stores its model in `models/` beside the executable. Closing the window shuts down its server and unloads the model. Close the browser server before launching the desktop app since both use port 7860.

To build the NVIDIA version from the project root on Windows x64 with an up-to-date NVIDIA driver:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe bootstrap.py
.\.venv\Scripts\python.exe -m pip install pywebview==6.2.1 pyinstaller==6.22.3
.\build_windows.bat
```

The output is `dist/yuki.ai/yuki.ai.exe`. Copy the whole `dist/yuki.ai` directory, not just the executable. The model is not part of the build.

## Using Yuki

- Press Enter to send or Shift+Enter for another line. Stop keeps the partial answer. Copy Code copies the contents of a code block.
- Open Controls to edit the system prompt, choose a preset, or adjust Temperature, Top-K, Top-P and Max Tokens. Lower temperature for repeatable code suggestions.
- History and preferences live in local browser storage, separately for each browser profile. New chat starts a separate conversation. Delete a chat from the sidebar to remove its saved copy.
- The 8192-token context includes the system prompt and space for a reply. Older turns drop out of the model's input first, not out of saved history. Yuki sees the text you send, not the files on your computer.

## Hardware and network

The launcher selects CUDA on supported NVIDIA systems, Metal on Apple Silicon, or a CPU wheel. GPU mode requests all layers on the GPU. To use CPU only, set `YUKI_CPU=1` before launching. If there is no wheel for your platform, install [llama-cpp-python from source](https://github.com/abetlen/llama-cpp-python#installation) in a virtual environment, run `python -m pip install -r requirements.txt`, then `python app.py --open`.

By default only your own computer can connect. For a phone on trusted home Wi-Fi, run `launch_yuki.bat --lan` or `bash launch_yuki.sh --lan` and open the computer's private IP on port 7860. LAN mode serves plain HTTP without authentication. Anyone who can reach the port can use the model. Do not forward the port to the internet.

## Mobile and PWA

The repository includes a standalone mobile PWA bundle at the project root (`index.html`, `style.css`, `app.js`, `manifest.json`, `sw.js`, `package.json`) and a GitHub Actions workflow at `.github/workflows/build-mobile.yml`.

The workflow runs on pushes to `main` or manual dispatch and uploads two artifacts under `mobile-packages`:

- `build/android/yuki.ai.apk` (unsigned Android package)
- `build/ios/yuki.ai.ipa` (unsigned jailbroken iOS package)

To run the root PWA locally:

```sh
npm start
```

## Checks

With the virtual environment active, run `python -m unittest discover -s tests -p test_yuki.py`. The tests use small local fixtures and do not download the model.

Markdown, sanitization and highlighting run locally with Marked, DOMPurify and highlight.js. Their license files are in `webui/`.
