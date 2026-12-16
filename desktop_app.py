"""Windows desktop host for yuki.ai."""

import ctypes
import multiprocessing
import os
import sys
import threading
from pathlib import Path

HOST = '127.0.0.1'
PORT = 7860
TITLE = 'yuki.ai'


def dark_titlebar(window):
    # Keep the native frame, including Windows snap controls.
    hwnd = ctypes.c_void_p(window.native.Handle.ToInt64())
    enabled = ctypes.c_int(1)
    for attribute in (20, 19):  # Older Windows 10 builds use 19.
        if ctypes.windll.dwmapi.DwmSetWindowAttribute(
            hwnd, attribute, ctypes.byref(enabled), ctypes.sizeof(enabled)
        ) == 0:
            break


def main():
    # Windowed PyInstaller and pythonw leave these streams unset.
    if sys.stdout is None:
        sys.stdout = open(os.devnull, 'w')
    if sys.stderr is None:
        sys.stderr = open(os.devnull, 'w')

    import uvicorn
    import webview

    profile = Path(os.environ['LOCALAPPDATA']) / TITLE / 'WebView2'
    profile.mkdir(parents=True, exist_ok=True)
    server = uvicorn.Server(uvicorn.Config(
        'app:app', host=HOST, port=PORT, lifespan='on',
        log_config=None, access_log=False, timeout_graceful_shutdown=10,
    ))
    worker = threading.Thread(target=server.run, name='yuki-api', daemon=False)
    worker.start()
    try:
        # Never navigate to another process already listening on this port.
        while not server.started:
            worker.join(0.05)
            if not worker.is_alive():
                raise RuntimeError(
                    f'Could not start the local app at {HOST}:{PORT}. '
                    'Check whether yuki.ai is already running or the API failed to load.'
                )

        window = webview.create_window(
            TITLE, f'http://{HOST}:{PORT}/', width=1200, height=820,
            min_size=(720, 520), background_color='#100D18',
        )
        window.events.before_show += lambda: dark_titlebar(window)
        webview.start(
            gui='edgechromium', private_mode=False, storage_path=str(profile),
            icon=str(Path(__file__).with_name('yuki.ico')),
        )
    finally:
        # Let Uvicorn drain connections and await FastAPI lifespan teardown.
        server.should_exit = True
        worker.join()


if __name__ == '__main__':
    multiprocessing.freeze_support()
    try:
        main()
    except Exception as exc:
        ctypes.windll.user32.MessageBoxW(None, str(exc), TITLE, 0x10)
        sys.exit(1)
