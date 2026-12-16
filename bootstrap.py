"""Install a matching llama.cpp wheel once, then allow offline launches."""
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit('Install Python 3.11 or newer.')

root = Path(__file__).resolve().parent
requirements = root / 'requirements.txt'
marker = Path(sys.prefix) / '.yuki-version'
backend = 'cpu'
if sys.platform == 'darwin' and platform.machine() == 'arm64':
    backend = 'metal'
elif shutil.which('nvidia-smi') and not os.getenv('YUKI_CPU'):
    backend = 'cu124'
version = backend + hashlib.sha256(requirements.read_bytes()).hexdigest()
if marker.exists() and marker.read_text() == version:
    sys.exit(0)

pip = [sys.executable, '-m', 'pip', 'install']
for build in dict.fromkeys([backend, 'cpu']):
    index = f'https://abetlen.github.io/llama-cpp-python/whl/{build}/'
    wheel = 'llama-cpp-python==0.3.36' if build == 'cu124' else 'llama-cpp-python==0.3.38'
    if subprocess.call(pip + ['--no-deps', '--force-reinstall', '--only-binary=:all:', '--index-url', index, wheel]) == 0:
        break
else:
    sys.exit('No matching wheel. See README.md for source build instructions.')
subprocess.check_call(pip + ['-r', str(requirements)])
if build == 'cu124' and sys.platform == 'win32':
    subprocess.check_call(pip + [
        '--no-deps', '--upgrade', '--target', str(root / 'build/cpu-wheel'),
        '--only-binary=:all:', '--index-url', 'https://abetlen.github.io/llama-cpp-python/whl/cpu/',
        'llama-cpp-python==0.3.36',
    ])
    subprocess.check_call(pip + ['nvidia-cuda-runtime-cu12==12.6.77', 'nvidia-cublas-cu12==12.6.4.1'])
subprocess.check_call([sys.executable, '-c', 'import llama_engine, llama_cpp, fastapi, uvicorn'])
marker.write_text(version)
