import hashlib
import os
import platform
import sys
import threading
import ctypes
from pathlib import Path
from urllib.request import Request, urlopen

NAME = 'qwen2.5-coder-7b-instruct-q4_k_m.gguf'
SIZE = 4683073536
SHA = '509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c'
URL = 'https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/13fb94bfda8c8cf22497dc57b78f391a9acb426a/' + NAME
ROOT = Path(sys.executable if getattr(sys, 'frozen', False) else __file__).resolve().parent
SYSTEM = 'You are Yuki, a fast, helpful AI assistant built for coding, debugging, and everyday chat.'
CONTEXT = 8192

if sys.platform == 'win32' and not getattr(sys, 'frozen', False):
    import sysconfig
    libraries = Path(sysconfig.get_path('purelib')) / 'nvidia'
    paths = [str(d) for d in libraries.glob('*/bin') if d.is_dir()]
    os.environ['PATH'] = os.pathsep.join(paths + [os.environ['PATH']])
    dll_handles = [os.add_dll_directory(d) for d in paths]

if getattr(sys, 'frozen', False) and sys.platform == 'win32':
    bundle = Path(sys._MEIPASS)
    os.environ['PATH'] = str(bundle) + os.pathsep + os.environ['PATH']


def prepare_native():
    # Match the AVX2 CPU kernels to the CUDA build on pre-AVX512 Ryzen systems.
    if sys.platform != 'win32':
        return
    frozen = getattr(sys, 'frozen', False)
    base = Path(sys._MEIPASS) if frozen else libraries.parent
    cpu = base / 'cpu' if frozen else ROOT / 'build/cpu-wheel/llama_cpp/lib'
    gpu = base / 'llama_cpp/lib'
    if not (cpu / 'llama.dll').exists() or not (gpu / 'ggml-cuda.dll').exists():
        return
    try:
        available = ctypes.CDLL('nvcuda.dll').cuInit(0) == 0
    except OSError:
        available = False
    selected = gpu if available and not os.getenv('YUKI_CPU') else cpu
    os.environ['LLAMA_CPP_LIB_PATH'] = str(selected)
    os.environ['PATH'] = str(selected) + os.pathsep + os.environ['PATH']
    global native_handles
    native_handles = [ctypes.CDLL(str(selected / 'ggml-base.dll'))]
    native_handles.append(ctypes.CDLL(str(cpu / 'ggml-cpu.dll')))
    native_handles.append(ctypes.CDLL(str(selected / 'ggml.dll')))
    native_handles.append(ctypes.CDLL(str(selected / 'llama.dll')))


def fetch(folder, update, stopping):
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / NAME
    partial = folder / 'qwen.part'
    if target.exists() and target.stat().st_size != SIZE:
        raise ValueError(f'Unexpected size for {target}. Move it aside and retry.')
    if not target.exists():
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > SIZE:
            offset = 0
        update(state='downloading', downloaded=offset)
        if offset < SIZE:
            headers = {'Range': f'bytes={offset}-'} if offset else {}
            with urlopen(Request(URL, headers=headers), timeout=30) as response:
                if response.status == 200:
                    offset = 0
                elif not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise ValueError('Unexpected download range. Please retry.')
                with partial.open('ab' if offset else 'wb') as out:
                    while chunk := response.read(1024 * 1024):
                        if stopping.is_set():
                            return None
                        offset += out.write(chunk)
                        update(downloaded=offset)
                if offset != SIZE:
                    raise IOError('Incomplete download. Retry to resume.')
    source = target if target.exists() else partial
    update(state='verifying', downloaded=SIZE)
    with source.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != SHA:
        if source == partial:
            partial.unlink()
        raise ValueError(f'Checksum mismatch: {source.name}. Move any invalid model aside and retry.')
    if source == partial:
        partial.replace(target)
    return target


def has_gpu(llama_cpp, apple):
    if os.getenv('YUKI_CPU') or not llama_cpp.llama_supports_gpu_offload():
        return False
    if apple:
        return True
    try:
        driver = ctypes.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1')
        count = ctypes.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except OSError:
        return False


class Engine:
    def __init__(self):
        self.status = dict(state='loading', downloaded=0, total=SIZE, hardware='Detecting',
                           model='Qwen2.5-Coder 7B Instruct', error='', system_prompt=SYSTEM)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.model = None

    def load(self):
        with self.lock:
            try:
                self.status.update(error='', state='loading')
                path = fetch(ROOT / 'models', self.status.update, self.stop)
                if not path or self.stop.is_set():
                    return
                self.status.update(state='loading')
                prepare_native()
                import llama_cpp
                apple = sys.platform == 'darwin' and platform.machine() == 'arm64'
                gpu = has_gpu(llama_cpp, apple)
                threads = max(1, (os.cpu_count() or 2) // 2)
                options = dict(model_path=str(path), n_ctx=CONTEXT, n_batch=512,
                               n_threads=threads, chat_format='chatml', verbose=True)
                if gpu:
                    try:
                        self.model = llama_cpp.Llama(**options, n_gpu_layers=-1)
                    except (RuntimeError, ValueError, MemoryError, OSError):
                        gpu = False
                if not gpu:
                    self.model = llama_cpp.Llama(**options, n_gpu_layers=0)
                hardware = ('Metal' if apple else 'CUDA') if gpu else f'CPU / {threads} threads'
                self.status.update(state='ready', hardware=hardware)
            except Exception as exc:
                self.status.update(state='error', error=str(exc))

    def close(self):
        self.stop.set()
        with self.lock:
            if self.model is not None:
                self.model.close()
                self.model = None

    def generate(self, req, cancel):
        with self.lock:
            if self.stop.is_set() or cancel.is_set():
                return
            messages = [{'role': 'system', 'content': req.system_prompt.strip() or SYSTEM}]
            messages.extend(m.model_dump() for m in req.messages)
            # Keep whole turns when making room for the next answer.
            def cost(m):
                return len(self.model.tokenize(m['content'].encode(), add_bos=False)) + 10
            sizes = list(map(cost, messages))
            budget = CONTEXT - req.max_tokens - 16
            while sum(sizes) > budget and len(messages) > 3:
                del messages[1:3], sizes[1:3]
            if sum(sizes) > budget:
                raise ValueError('Shorten the prompt or lower Max Tokens to fit the 8192 token context.')
            stream = self.model.create_chat_completion(messages=messages, stream=True,
                temperature=req.temperature, top_k=req.top_k, top_p=req.top_p,
                max_tokens=req.max_tokens, stop=['<|im_end|>', '<|im_start|>'])
            try:
                for event in stream:
                    if cancel.is_set() or self.stop.is_set():
                        break
                    text = event['choices'][0]['delta'].get('content')
                    if text:
                        yield text
            finally:
                stream.close()
