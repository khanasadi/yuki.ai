# yuki.ai

A small, standalone language model that runs entirely on your own computer. No accounts, no API keys, no internet connection needed after setup.

The model is a 43.3M-parameter decoder-only Transformer (RoPE, RMSNorm, SwiGLU, KV-cached generation) trained from scratch in PyTorch on the TinyStories dataset with a custom 4,096-token ByteLevel BPE tokenizer. It writes short, simple stories in the TinyStories style.

## Run it in two steps

Step 1: clone the repo and open the folder.

```
git clone https://github.com/khanasadi/yuki.ai.git
cd yuki.ai
```

Step 2: run the launcher for your system.

Windows: double-click `launch_yuki.bat`, or run it from a terminal.

Mac and Linux:

```
bash launch_yuki.sh
```

The launcher creates a `.venv`, installs the Python dependencies, starts a local server at http://127.0.0.1:7860, and opens the chat in your browser. The app binds to 127.0.0.1 only, so nothing is exposed to your network.

Prefer doing it by hand?

```
python -m venv .venv
.venv\Scripts\activate        (Windows)      source .venv/bin/activate        (Mac/Linux)
pip install -r requirements.txt
python app.py --open
```

## What runs where

The app picks the best device on your machine automatically:

- NVIDIA GPU: uses CUDA with FP16 inference. For the fastest setup, install the CUDA build of PyTorch first:
  `pip install torch --index-url https://download.pytorch.org/whl/cu126`
- Apple Silicon Mac: uses MPS through the standard PyPI `torch` package.
- Everything else: falls back to CPU and converts the FP16 weights to float32 automatically, so it runs on any laptop.

`yuki_ai.pt` (about 86 MB) already ships in this repo, so there is nothing to download or export before your first chat.

## The web app

Dark-mode interface with live token streaming, a tokens-per-second counter, and a stop button.

- Temperature, Top-K, Top-P, and Max Tokens sliders, plus Balanced, Creative, Focused, and Greedy presets.
- New Chat / Reset clears the conversation and the KV cache.
- Model info panel shows the checkpoint, parameter count, device, and validation loss.

A terminal chat is also included:

```
python chat.py
python chat.py --prompt "Once upon a time, there was a little fox." --temp 0.8 --max-tokens 150
```

Inside the REPL: `/temp`, `/topk`, `/topp`, `/maxtokens`, `/continue`, `/reset`, `/settings`, `/quit`.

## Repo layout

| File | Purpose |
| --- | --- |
| `app.py` | Local web app (FastAPI, SSE streaming, KV cache) |
| `launch_yuki.bat` / `launch_yuki.sh` | One-click launchers that set up the venv and start the app |
| `yuki_ai.pt` | Pure FP16 inference weights (optimizer state stripped, under GitHub's 100 MB limit) |
| `tokenizer/tokenizer.json` | Custom ByteLevel BPE tokenizer |
| `chat.py` | Terminal chat and one-shot generation |
| `model.py`, `config.py` | Transformer architecture and configuration |
| `train.py` | FP16/BF16 mixed-precision training loop |
| `setup_data.py` | Downloads TinyStories, trains the tokenizer, builds binary token files |
| `export_weights.py` | Strips `my_ai.pt` down to FP16 `yuki_ai.pt` |
| `tests/test_smoke.py` | Unit and integration smoke tests |

## Train your own model (optional)

If you want to retrain or fine-tune from scratch instead of using the shipped weights:

```
python setup_data.py --max-train-mb 200     # quick start, about 52M tokens
python setup_data.py                        # full TinyStories, about 1.9 GB
python train.py                             # 5000 steps, about 1 hour on an RTX 2070 Super
python export_weights.py                    # rebuilds yuki_ai.pt from my_ai.pt
```

`my_ai.pt` (training checkpoint with optimizer state) is not committed; `data/` downloads and `.venv/` are ignored by `.gitignore`.

## Notes

- `requirements.txt` pins `tokenizers` below 1.0.0 because the 1.0 release removed the trainer API this project uses.
- On Windows with Python 3.15 and torch 2.14.x, `train.py` exits via `os._exit` to sidestep a known wheel teardown crash. Inference scripts are unaffected.
- `torch.compile` is optional. It turns on automatically when Triton and MSVC Build Tools are present, and falls back to eager mode otherwise.
