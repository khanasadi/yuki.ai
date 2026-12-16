import argparse
import asyncio
import json
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from llama_engine import Engine, SYSTEM

UI = Path(__file__).resolve().parent / 'webui'
engine = Engine()


class Turn(BaseModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=64000)


class Chat(BaseModel):
    messages: list[Turn] = Field(min_length=1, max_length=500)
    system_prompt: str = Field(default=SYSTEM, max_length=16000)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_k: int = Field(default=40, ge=0, le=200)
    top_p: float = Field(default=0.9, ge=0.05, le=1)
    max_tokens: int = Field(default=1024, ge=1, le=4096)


def start_loading():
    engine.status.update(state='loading', error='')
    threading.Thread(target=engine.load, daemon=True).start()


@asynccontextmanager
async def lifespan(app):
    start_loading()
    try:
        yield
    finally:
        engine.close()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.mount('/static', StaticFiles(directory=UI))


@app.middleware('http')
async def local_assets(request: Request, call_next):
    response = await call_next(request)
    response.headers['Content-Security-Policy'] = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'; base-uri 'none'"
    response.headers['Cache-Control'] = 'no-store'
    return response


@app.get('/')
async def home():
    return FileResponse(UI / 'index.html')


@app.get('/api/status')
async def status():
    return engine.status.copy()


@app.post('/api/retry')
async def retry():
    if engine.status['state'] == 'error':
        start_loading()
    return engine.status.copy()


@app.post('/api/chat')
async def chat(req: Chat):
    if engine.status['state'] != 'ready':
        raise HTTPException(503, 'Model not ready')
    if req.messages[-1].role != 'user' or not req.messages[-1].content.strip():
        raise HTTPException(400, 'Expected a user message')

    async def events():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        cancelled = threading.Event()

        def produce():
            def send(item):
                if not cancelled.is_set():
                    loop.call_soon_threadsafe(queue.put_nowait, item)
            try:
                start = time.monotonic()
                count = 0
                for piece in engine.generate(req, cancelled):
                    count += 1
                    elapsed = max(0.001, time.monotonic() - start)
                    send(dict(type='token', text=piece, tokens=count, tok_s=round(count / elapsed, 1)))
                if not cancelled.is_set() and not engine.stop.is_set():
                    send(dict(type='done', tokens=count, tok_s=round(count / max(.001, time.monotonic()-start), 1)))
            except Exception as exc:
                send(dict(type='error', message=str(exc)))
            finally:
                send(None)

        task = loop.run_in_executor(None, produce)
        try:
            while (event := await queue.get()) is not None:
                yield 'data: ' + json.dumps(event) + '\n\n'
        finally:
            cancelled.set()
            task.cancel()

    return StreamingResponse(events(), media_type='text/event-stream')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='yuki.ai')
    parser.add_argument('--lan', action='store_true', help='Allow connections from other devices')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    if args.open:
        threading.Timer(1, webbrowser.open, args=(f'http://127.0.0.1:{args.port}',)).start()
    uvicorn.run(app, host='0.0.0.0' if args.lan else '127.0.0.1', port=args.port, access_log=False)
