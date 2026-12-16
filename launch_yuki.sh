#!/usr/bin/env bash
# yuki.ai launcher for macOS and Linux.
# Creates the virtual environment on first run, installs dependencies,
# then starts the local web app and opens it in your browser.
set -e
cd "$(dirname "$0")"

PYTHON=""
for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "[yuki.ai] Python 3 not found. Install Python 3.10 or newer first."
    exit 1
fi

if [ ! -d ".venv" ]; then
    echo "[yuki.ai] Creating virtual environment (.venv)..."
    "$PYTHON" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt --quiet

if [ ! -f "yuki_ai.pt" ] && [ ! -f "my_ai.pt" ]; then
    echo "[yuki.ai] No model weights found (yuki_ai.pt or my_ai.pt)."
    echo "Train one first: python setup_data.py && python train.py && python export_weights.py"
    exit 1
fi

echo "[yuki.ai] Starting local server at http://127.0.0.1:7860 ..."
python app.py --open "$@"
