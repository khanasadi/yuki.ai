from __future__ import annotations

import argparse
import codecs
import sys
from pathlib import Path
from typing import Optional

import torch
from tokenizers import Tokenizer

from config import ModelConfig
from model import TransformerLM


def _build_gpt2_byte_decoder() -> dict[str, int]:
    """Inverse map of Hugging Face ByteLevel pre-tokenizer unicode chars -> raw bytes."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class ByteStreamDecoder:
    """Incremental UTF-8 stream decoder for Byte-Level BPE tokens (no split-char mojibake)."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self._char_to_byte = _build_gpt2_byte_decoder()
        self._utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        self._special_ids = {
            tid
            for tid in (
                tokenizer.token_to_id("<|unk|>"),
                tokenizer.token_to_id("<|pad|>"),
                tokenizer.token_to_id("<|bos|>"),
                tokenizer.token_to_id("<|eos|>"),
            )
            if tid is not None
        }

    def push(self, token_id: int) -> str:
        if token_id in self._special_ids:
            return ""
        piece = self.tokenizer.id_to_token(token_id)
        if not piece:
            return ""
        raw = bytearray()
        for ch in piece:
            b = self._char_to_byte.get(ch)
            if b is not None:
                raw.append(b)
            else:
                raw.extend(ch.encode("utf-8"))
        return self._utf8.decode(bytes(raw), final=False)

    def flush(self) -> str:
        return self._utf8.decode(b"", final=True)


def select_device(requested: str) -> torch.device:
    """Auto-detect the best local device: CUDA, then Apple MPS, then CPU."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
    if requested == "mps" and not (
        getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    ):
        raise RuntimeError("MPS device requested, but it is not available on this machine.")
    return torch.device(requested)


def load_model_and_tokenizer(
    checkpoint_path: Path,
    tokenizer_path: Path,
    device: torch.device,
    use_fp32: bool = False,
) -> tuple[TransformerLM, Tokenizer, dict]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}. Run `python train.py` first."
        )
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Tokenizer not found at {tokenizer_path}. Run `python setup_data.py` first."
        )

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])

    model = TransformerLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    if device.type in ("cpu", "mps"):
        # FP16 inference files (yuki_ai.pt) must run as float32 on CPU and MPS.
        model.float()
    model.eval()

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != model_cfg.vocab_size:
        print(
            f"[warn] Tokenizer vocab ({tokenizer.get_vocab_size()}) != "
            f"checkpoint vocab ({model_cfg.vocab_size})."
        )

    amp_dtype = torch.float32
    if device.type == "cuda" and not use_fp32:
        major, _ = torch.cuda.get_device_capability(device)
        if major >= 8 and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16

    info = {
        "step": ckpt.get("step", "unknown"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "params": model.count_parameters(),
        "amp_dtype": amp_dtype,
        "config": model_cfg,
    }
    return model, tokenizer, info


def generate_from_ids(
    model: TransformerLM,
    tokenizer: Tokenizer,
    input_ids: list[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    stream: bool = True,
) -> tuple[str, list[int]]:
    """Stream autoregressive continuation from token IDs and return (text, full_token_ids)."""
    eos_id = tokenizer.token_to_id("<|eos|>")
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    decoder = ByteStreamDecoder(tokenizer)
    context_ids = list(input_ids)
    pieces: list[str] = []

    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    def on_token(token_id: int) -> bool:
        if eos_id is not None and token_id == eos_id:
            tail = decoder.flush()
            if tail:
                pieces.append(tail)
                if stream:
                    sys.stdout.write(tail)
                    sys.stdout.flush()
            return False

        context_ids.append(token_id)
        text = decoder.push(token_id)
        if text:
            pieces.append(text)
            if stream:
                sys.stdout.write(text)
                sys.stdout.flush()
        return True

    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        output_ids = model.generate(
            input_ids=input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_id,
            on_token=on_token,
        )

    tail = decoder.flush()
    if tail:
        pieces.append(tail)
        if stream:
            sys.stdout.write(tail)
            sys.stdout.flush()

    return "".join(pieces), output_ids[0].tolist()


def generate_text(
    model: TransformerLM,
    tokenizer: Tokenizer,
    prompt: str,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_new_tokens: int,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
    stream: bool = True,
) -> tuple[str, list[int]]:
    bos_id = tokenizer.token_to_id("<|bos|>")
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False).ids if prompt else []
    if bos_id is not None:
        full_ids = [bos_id] + prompt_ids
    elif prompt_ids:
        full_ids = prompt_ids
    else:
        full_ids = [0]

    return generate_from_ids(
        model=model,
        tokenizer=tokenizer,
        input_ids=full_ids,
        device=device,
        amp_dtype=amp_dtype,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        stream=stream,
    )


def print_help() -> None:
    print(
        "\nCommands:\n"
        "  /temp <float>      Set sampling temperature (0.0 = greedy, e.g. 0.8)\n"
        "  /topk <int>        Set top-k sampling (0 = disabled, e.g. 50)\n"
        "  /topp <float>      Set nucleus top-p (1.0 = disabled, e.g. 0.95)\n"
        "  /maxtokens <int>   Set max new tokens per reply (e.g. 200)\n"
        "  /continue          Continue generating from the previous output\n"
        "  /settings          Show current model & sampling settings\n"
        "  /reset             Clear previous generation context\n"
        "  /help              Show this help message\n"
        "  /quit | /exit      Exit chat\n"
        "\nTip: Press Ctrl+C during generation to stop the current reply without exiting.\n"
    )


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Offline local terminal chat / text generation for your trained Transformer."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(base_dir / "my_ai.pt"),
        help="Path to trained checkpoint (default: my_ai.pt).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=str(base_dir / "tokenizer" / "tokenizer.json"),
        help="Path to trained BPE tokenizer JSON.",
    )
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--temp", type=float, default=0.8, help="Sampling temperature.")
    parser.add_argument("--topk", type=int, default=50, help="Top-k filtering (0 = off).")
    parser.add_argument("--topp", type=float, default=0.95, help="Top-p nucleus (1.0 = off).")
    parser.add_argument("--max-tokens", type=int, default=200, help="Max tokens to generate.")
    parser.add_argument("--fp32", action="store_true", help="Run inference in full FP32.")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed.")
    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Run a single non-interactive prompt and exit.",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    device = select_device(args.device)
    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = Path(args.tokenizer)

    model, tokenizer, info = load_model_and_tokenizer(
        checkpoint_path=checkpoint_path,
        tokenizer_path=tokenizer_path,
        device=device,
        use_fp32=args.fp32,
    )

    temperature = max(0.0, args.temp)
    top_k = args.topk if args.topk > 0 else None
    top_p = args.topp if 0.0 < args.topp < 1.0 else None
    max_tokens = max(1, args.max_tokens)

    if args.prompt is not None:
        generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=args.prompt,
            device=device,
            amp_dtype=info["amp_dtype"],
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stream=True,
        )
        print()
        return

    val_loss = info["best_val_loss"]
    loss_str = f"{val_loss:.4f}" if isinstance(val_loss, (int, float)) else "n/a"
    dtype_str = str(info["amp_dtype"]).replace("torch.", "")

    print("=" * 74)
    print("Local Transformer AI (100% Offline)")
    print(
        f"Checkpoint: {checkpoint_path.name} | step {info['step']} | "
        f"val_loss {loss_str} | {info['params'] / 1e6:.2f}M params"
    )
    print(
        f"Device: {device} ({dtype_str}) | "
        f"temp={temperature} | top_k={top_k or 'off'} | "
        f"top_p={top_p or 'off'} | max_tokens={max_tokens}"
    )
    print("Type a story prompt or /help for commands. /quit to exit.")
    print("=" * 74)

    last_context_ids: Optional[list[int]] = None

    while True:
        try:
            user_input = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            parts = user_input.split()
            cmd = parts[0].lower()

            if cmd in ("/quit", "/exit", "/q"):
                print("Exiting.")
                break
            if cmd == "/help":
                print_help()
                continue
            if cmd == "/reset":
                last_context_ids = None
                print("Context cleared.")
                continue
            if cmd == "/settings":
                print(
                    f"temp={temperature} | top_k={top_k or 'off'} | "
                    f"top_p={top_p or 'off'} | max_tokens={max_tokens} | "
                    f"has_context={last_context_ids is not None}"
                )
                continue
            if cmd == "/temp" and len(parts) == 2:
                try:
                    temperature = max(0.0, float(parts[1]))
                    print(f"temperature = {temperature}")
                except ValueError:
                    print("Usage: /temp <float> (e.g. /temp 0.7)")
                continue
            if cmd == "/topk" and len(parts) == 2:
                try:
                    val = int(parts[1])
                    top_k = val if val > 0 else None
                    print(f"top_k = {top_k or 'off'}")
                except ValueError:
                    print("Usage: /topk <int> (e.g. /topk 40, or /topk 0 to disable)")
                continue
            if cmd == "/topp" and len(parts) == 2:
                try:
                    val = float(parts[1])
                    top_p = val if 0.0 < val < 1.0 else None
                    print(f"top_p = {top_p or 'off'}")
                except ValueError:
                    print("Usage: /topp <float> (e.g. /topp 0.95, or /topp 1.0 to disable)")
                continue
            if cmd == "/maxtokens" and len(parts) == 2:
                try:
                    max_tokens = max(1, int(parts[1]))
                    print(f"max_tokens = {max_tokens}")
                except ValueError:
                    print("Usage: /maxtokens <int> (e.g. /maxtokens 250)")
                continue
            if cmd == "/continue":
                if last_context_ids is None:
                    print("Nothing to continue yet. Enter a prompt first.")
                    continue
                print("AI> ", end="", flush=True)
                try:
                    _, last_context_ids = generate_from_ids(
                        model=model,
                        tokenizer=tokenizer,
                        input_ids=last_context_ids,
                        device=device,
                        amp_dtype=info["amp_dtype"],
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        stream=True,
                    )
                except KeyboardInterrupt:
                    print("\n[generation stopped]")
                print()
                continue

            print(f"Unknown command: {cmd}. Type /help for available commands.")
            continue

        print("AI> ", end="", flush=True)
        try:
            _, out_ids = generate_text(
                model=model,
                tokenizer=tokenizer,
                prompt=user_input,
                device=device,
                amp_dtype=info["amp_dtype"],
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                stream=True,
            )
            last_context_ids = out_ids
        except KeyboardInterrupt:
            print("\n[generation stopped]")
        print()


if __name__ == "__main__":
    main()
