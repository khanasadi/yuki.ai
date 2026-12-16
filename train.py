from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import ModelConfig, TrainConfig
from model import TransformerLM


def select_precision(
    requested: str, device: torch.device
) -> tuple[torch.dtype, bool, str]:
    """
    Choose optimal mixed precision for the active GPU.

    On Turing GPUs (RTX 2070 Super, sm_75), FP16 + GradScaler runs on Tensor Cores
    while BF16 lacks native Tensor Core support and falls back to slower emulation.
    """
    req = requested.lower()
    if device.type != "cuda":
        if req != "auto":
            print(f"[warn] Precision '{req}' requested on CPU; using fp32.")
        return torch.float32, False, "fp32"

    major, minor = torch.cuda.get_device_capability(device)
    bf16_ok = major >= 8 and torch.cuda.is_bf16_supported()

    if req == "auto":
        if bf16_ok:
            return torch.bfloat16, False, "bf16"
        return torch.float16, True, "fp16"
    if req == "bf16":
        if not bf16_ok:
            print(
                f"[warn] BF16 requested on sm_{major}{minor} (no native BF16 Tensor Cores); "
                "consider --precision fp16 for faster training on RTX 2070 Super."
            )
        return torch.bfloat16, False, "bf16"
    if req == "fp16":
        return torch.float16, True, "fp16"
    if req == "fp32":
        return torch.float32, False, "fp32"

    raise ValueError(f"Unsupported precision: {requested}")


def check_torch_compile_ready() -> tuple[bool, str]:
    """Verify whether torch.compile / Triton / Inductor prerequisites exist on this host."""
    if platform.system() == "Windows":
        if importlib.util.find_spec("triton") is None:
            return (
                False,
                "triton-windows is not installed (run: pip install triton-windows)",
            )
        has_msvc = shutil.which("cl") is not None
        if not has_msvc:
            # Check common Visual Studio Build Tools installation paths via vswhere
            vswhere = Path(
                os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
            ) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            if vswhere.exists():
                has_msvc = True
        if not has_msvc:
            return (
                False,
                "MSVC Build Tools (cl.exe) not found; install Visual Studio C++ Build Tools for Triton",
            )
    return True, "ready"


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Linear warmup followed by cosine decay to min_lr."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * float(step + 1) / float(max(1, cfg.warmup_steps))
    if step >= cfg.max_steps:
        return cfg.min_lr
    decay_ratio = float(step - cfg.warmup_steps) / float(
        max(1, cfg.max_steps - cfg.warmup_steps)
    )
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


def configure_optimizer(
    model: TransformerLM, cfg: TrainConfig, device: torch.device
) -> torch.optim.AdamW:
    """Create decoupled AdamW with weight decay applied only to 2D+ projection matrices."""
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []

    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]

    use_fused = device.type == "cuda" and "fused" in torch.optim.AdamW.__init__.__code__.co_varnames
    return torch.optim.AdamW(
        groups,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
        fused=use_fused,
    )


class MemmapTokenDataset:
    """Zero-copy memory-mapped random batch sampler for uint16/uint32 token streams."""

    def __init__(self, bin_path: Path, dtype: np.dtype) -> None:
        self.bin_path = bin_path
        self.dtype = dtype
        self._data = np.memmap(bin_path, dtype=dtype, mode="r")
        if len(self._data) < 2:
            raise ValueError(f"Token file {bin_path} is too small ({len(self._data)} tokens).")

    def __len__(self) -> int:
        return int(len(self._data))

    def get_batch(
        self,
        batch_size: int,
        block_size: int,
        device: torch.device,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self._data) - block_size - 1
        if max_start <= 0:
            raise ValueError(
                f"Dataset {self.bin_path} ({len(self._data)} tokens) is shorter than block_size ({block_size})."
            )
        ix = torch.randint(0, max_start, (batch_size,), generator=generator)
        x = torch.stack(
            [torch.from_numpy(self._data[i : i + block_size].astype(np.int64)) for i in ix.tolist()]
        )
        y = torch.stack(
            [
                torch.from_numpy(self._data[i + 1 : i + 1 + block_size].astype(np.int64))
                for i in ix.tolist()
            ]
        )
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
            y = y.to(device)
        return x, y


@torch.no_grad()
def estimate_loss(
    model: TransformerLM,
    train_data: MemmapTokenDataset,
    val_data: MemmapTokenDataset,
    batch_size: int,
    block_size: int,
    eval_steps: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    generator: torch.Generator,
) -> dict[str, float]:
    """Estimate mean train and validation cross-entropy loss over eval_steps batches."""
    model.eval()
    results: dict[str, float] = {}
    for split_name, dataset in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_steps, dtype=torch.float64)
        for k in range(eval_steps):
            x, y = dataset.get_batch(batch_size, block_size, device, generator)
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                _, loss, _ = model(x, targets=y)
            assert loss is not None
            losses[k] = float(loss.item())
        results[split_name] = float(losses.mean().item())
    model.train()
    return results


def save_checkpoint(
    path: Path,
    raw_model: TransformerLM,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    step: int,
    best_val_loss: float,
    train_cfg: TrainConfig,
    precision_name: str,
) -> None:
    """Atomically save model, config, and optimizer state to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload: dict[str, Any] = {
        "model_state_dict": raw_model.state_dict(),
        "model_config": raw_model.config.to_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "precision": precision_name,
        "train_config": {
            "batch_size": train_cfg.batch_size,
            "grad_accum_steps": train_cfg.grad_accum_steps,
            "max_steps": train_cfg.max_steps,
            "learning_rate": train_cfg.learning_rate,
        },
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def format_duration(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "--"
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, sec = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{sec:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def parse_args() -> argparse.Namespace:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Train a standalone ~43M parameter Llama-style Transformer on your GPU."
    )
    parser.add_argument("--data-dir", type=str, default=defaults.data_dir)
    parser.add_argument("--out", type=str, default=defaults.out_path, help="Output checkpoint file.")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Micro-batch size.")
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=defaults.grad_accum_steps,
        help="Gradient accumulation steps per optimizer update.",
    )
    parser.add_argument("--max-steps", type=int, default=defaults.max_steps)
    parser.add_argument("--block-size", type=int, default=512, help="Context window length.")
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--min-lr", type=float, default=defaults.min_lr)
    parser.add_argument("--warmup-steps", type=int, default=defaults.warmup_steps)
    parser.add_argument("--eval-interval", type=int, default=defaults.eval_interval)
    parser.add_argument("--eval-steps", type=int, default=defaults.eval_steps)
    parser.add_argument("--log-interval", type=int, default=defaults.log_interval)
    parser.add_argument(
        "--precision",
        choices=["auto", "fp16", "bf16", "fp32"],
        default=defaults.precision,
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=defaults.compile_model,
        help="Enable/disable torch.compile (auto-falls back if Triton/MSVC unavailable).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from --out checkpoint.")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(__file__).resolve().parent

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = base_dir / data_dir
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = base_dir / out_path

    meta_path = data_dir / "meta.json"
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"

    if not train_bin.exists() or not val_bin.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Prepared dataset not found in {data_dir}. Run `python setup_data.py` first."
        )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    token_dtype = np.dtype(meta.get("dtype", "uint16"))

    train_cfg = TrainConfig(
        data_dir=str(data_dir),
        out_path=str(out_path),
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        eval_steps=args.eval_steps,
        log_interval=args.log_interval,
        seed=args.seed,
        compile_model=args.compile,
        precision=args.precision,
        resume=args.resume,
    )

    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.cuda.manual_seed_all(train_cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    amp_dtype, use_scaler, precision_name = select_precision(train_cfg.precision, device)
    use_amp = device.type == "cuda" and amp_dtype != torch.float32

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    gpu_cc = torch.cuda.get_device_capability(device) if device.type == "cuda" else (0, 0)
    vram_total_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if device.type == "cuda"
        else 0.0
    )

    model_cfg = ModelConfig(
        vocab_size=int(meta["vocab_size"]),
        block_size=args.block_size,
        n_layers=8,
        n_heads=10,
        d_model=640,
        ffn_hidden=1792,
        dropout=0.0,
        tie_weights=True,
    )

    model = TransformerLM(model_cfg).to(device)
    raw_model = model

    optimizer = configure_optimizer(raw_model, train_cfg, device)
    scaler = torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu", enabled=use_scaler)

    start_step = 0
    best_val_loss = float("inf")

    if train_cfg.resume and out_path.exists():
        ckpt = torch.load(out_path, map_location=device, weights_only=True)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt and use_scaler:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(
            f"[resume] Loaded checkpoint {out_path} at step {start_step} "
            f"(best_val_loss={best_val_loss:.4f})"
        )

    compiled_active = False
    if train_cfg.compile_model and device.type == "cuda":
        ready, reason = check_torch_compile_ready()
        if ready:
            try:
                model = torch.compile(raw_model)
                compiled_active = True
            except Exception as exc:
                print(f"[warn] torch.compile setup failed ({exc}); running in eager mode.")
                model = raw_model
        else:
            print(f"[info] torch.compile skipped: {reason}. Running in eager mode.")

    train_data = MemmapTokenDataset(train_bin, dtype=token_dtype)
    val_data = MemmapTokenDataset(val_bin, dtype=token_dtype)

    tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum_steps * model_cfg.block_size
    n_params = raw_model.count_parameters()

    print("=" * 78)
    print(f"Model:       Decoder-Only Transformer (RoPE + RMSNorm + SwiGLU + SDPA)")
    print(f"Parameters:  {n_params:,} ({n_params / 1e6:.2f}M) | vocab={model_cfg.vocab_size} | ctx={model_cfg.block_size}")
    print(f"Device:      {gpu_name} (sm_{gpu_cc[0]}{gpu_cc[1]}, {vram_total_gb:.2f} GB VRAM)")
    print(f"Precision:   {precision_name} (GradScaler={'on' if use_scaler else 'off'}) | compile={'on' if compiled_active else 'off'}")
    print(
        f"Batching:    micro_batch={train_cfg.batch_size} x grad_accum={train_cfg.grad_accum_steps} "
        f"= {tokens_per_step:,} tokens/step"
    )
    print(f"Dataset:     train={len(train_data):,} tok | val={len(val_data):,} tok | steps={start_step}->{train_cfg.max_steps}")
    print(f"Checkpoint:  {out_path}")
    print("=" * 78)

    train_gen = torch.Generator().manual_seed(train_cfg.seed + start_step)
    eval_gen = torch.Generator().manual_seed(train_cfg.seed + 9999)

    def forward_backward_step(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            _, loss, _ = model(x, targets=y)
            assert loss is not None
            scaled = loss / train_cfg.grad_accum_steps
        return scaled

    # Optional safe runtime probe for torch.compile: tests both forward & backward compile paths.
    if compiled_active:
        try:
            probe_x, probe_y = train_data.get_batch(
                train_cfg.batch_size, model_cfg.block_size, device, train_gen
            )
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                _, probe_loss, _ = model(probe_x, targets=probe_y)
            assert probe_loss is not None
            probe_loss.backward()
            optimizer.zero_grad(set_to_none=True)
            del probe_x, probe_y, probe_loss
        except Exception as exc:
            print(
                f"[warn] torch.compile failed during first kernel compile ({exc}). "
                "Switching to eager mode and continuing."
            )
            model = raw_model
            compiled_active = False
            optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    train_start_time = time.perf_counter()
    interval_start = train_start_time
    interval_loss_sum = 0.0
    interval_steps = 0
    tokens_seen_session = 0

    try:
        for step in range(start_step, train_cfg.max_steps):
            lr = get_lr(step, train_cfg)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0

            for _ in range(train_cfg.grad_accum_steps):
                x, y = train_data.get_batch(
                    train_cfg.batch_size, model_cfg.block_size, device, train_gen
                )
                scaled_loss = forward_backward_step(x, y)
                step_loss += float(scaled_loss.item())
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                raw_model.parameters(), train_cfg.grad_clip
            )

            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            optimizer.zero_grad(set_to_none=True)
            interval_loss_sum += step_loss
            interval_steps += 1
            tokens_seen_session += tokens_per_step

            completed = step + 1
            is_first = completed == start_step + 1
            is_log = is_first or (completed % train_cfg.log_interval == 0)
            is_eval = (
                completed % train_cfg.eval_interval == 0
                or completed == train_cfg.max_steps
            )

            if is_log or is_eval:
                now = time.perf_counter()
                elapsed = max(now - interval_start, 1e-6)
                tok_per_sec = (interval_steps * tokens_per_step) / elapsed
                ms_per_step = (elapsed / max(interval_steps, 1)) * 1000.0
                avg_loss = interval_loss_sum / max(interval_steps, 1)

                steps_left = train_cfg.max_steps - completed
                eta_sec = (steps_left * (elapsed / max(interval_steps, 1)))
                grad_val = float(grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm)

                if device.type == "cuda":
                    vram_cur = torch.cuda.memory_allocated(device) / (1024**3)
                    vram_peak = torch.cuda.max_memory_allocated(device) / (1024**3)
                    vram_str = f"vram {vram_cur:.2f}/{vram_total_gb:.1f}GB (peak {vram_peak:.2f}GB)"
                else:
                    vram_str = "cpu"

                print(
                    f"step {completed:5d}/{train_cfg.max_steps} | "
                    f"loss {avg_loss:.4f} | "
                    f"lr {lr:.2e} | "
                    f"gnorm {grad_val:.2f} | "
                    f"{tok_per_sec:,.0f} tok/s | "
                    f"{ms_per_step:6.1f} ms/step | "
                    f"{vram_str} | "
                    f"eta {format_duration(eta_sec)}",
                    flush=True,
                )

                interval_start = now
                interval_loss_sum = 0.0
                interval_steps = 0

            if is_eval:
                eval_metrics = estimate_loss(
                    raw_model,
                    train_data,
                    val_data,
                    train_cfg.batch_size,
                    model_cfg.block_size,
                    train_cfg.eval_steps,
                    device,
                    amp_dtype,
                    use_amp,
                    eval_gen,
                )
                val_loss = eval_metrics["val"]
                val_ppl = math.exp(min(val_loss, 20.0))
                is_best = val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss

                # Always save on eval checkpoints so my_ai.pt stays fresh; tag best updates.
                if is_best or completed == train_cfg.max_steps or completed % (train_cfg.eval_interval * 2) == 0:
                    save_checkpoint(
                        out_path,
                        raw_model,
                        optimizer,
                        scaler,
                        completed,
                        best_val_loss,
                        train_cfg,
                        precision_name,
                    )

                tag = f"saved -> {out_path.name} (new best)" if is_best else f"best={best_val_loss:.4f}"
                print(
                    f"  [eval] step {completed:5d} | "
                    f"train {eval_metrics['train']:.4f} | "
                    f"val {val_loss:.4f} | "
                    f"ppl {val_ppl:.2f} | {tag}",
                    flush=True,
                )
                interval_start = time.perf_counter()

    except KeyboardInterrupt:
        print("\n[interrupt] KeyboardInterrupt caught. Saving checkpoint before exit...")
        save_checkpoint(
            out_path,
            raw_model,
            optimizer,
            scaler,
            step,
            best_val_loss,
            train_cfg,
            precision_name,
        )
        print(f"[ok] Saved checkpoint to {out_path} at step {step}. Resume with: python train.py --resume")
        return

    # Ensure final checkpoint exists even if last eval wasn't a new best.
    save_checkpoint(
        out_path,
        raw_model,
        optimizer,
        scaler,
        train_cfg.max_steps,
        best_val_loss,
        train_cfg,
        precision_name,
    )

    total_sec = time.perf_counter() - train_start_time
    avg_tok_s = tokens_seen_session / max(total_sec, 1e-6)
    print("=" * 78)
    print(
        f"Training complete in {format_duration(total_sec)} "
        f"({tokens_seen_session:,} tokens, avg {avg_tok_s:,.0f} tok/s)"
    )
    print(f"Best val loss: {best_val_loss:.4f} (ppl {math.exp(min(best_val_loss, 20.0)):.2f})")
    print(f"Checkpoint saved to: {out_path}")
    print(f"Start chatting offline: python chat.py")
    print("=" * 78)


if __name__ == "__main__":
    main()
    # torch 2.14.1 cp315 Windows wheels segfault during interpreter shutdown after
    # autograd has run (teardown bug in the wheel, not in this code). All checkpoints
    # and prints are already flushed by main(); exit hard to report a clean exit code.
    if platform.system() == "Windows":
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
