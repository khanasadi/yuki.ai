from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from config import ModelConfig


def export_fp16_weights(src_path: Path, dst_path: Path) -> None:
    """Strip optimizer/scaler state and export an inference-only FP16 checkpoint."""
    if not src_path.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {src_path}")

    print(f"[export] Loading checkpoint: {src_path} ({src_path.stat().st_size / (1024 * 1024):.1f} MB)")
    ckpt = torch.load(src_path, map_location="cpu", weights_only=True)

    raw_sd = ckpt["model_state_dict"]
    model_cfg = ModelConfig.from_dict(ckpt["model_config"])

    fp16_sd: dict[str, torch.Tensor] = {}
    for key, tensor in raw_sd.items():
        if not torch.is_tensor(tensor):
            continue
        t = tensor.detach().cpu()
        fp16_sd[key] = t.half() if t.is_floating_point() else t

    # Preserve weight tying so tok_emb and lm_head share storage in the exported file.
    if (
        model_cfg.tie_weights
        and "tok_emb.weight" in fp16_sd
        and "lm_head.weight" in fp16_sd
    ):
        fp16_sd["lm_head.weight"] = fp16_sd["tok_emb.weight"]

    export_payload = {
        "format": "yuki.ai-fp16",
        "model_state_dict": fp16_sd,
        "model_config": model_cfg.to_dict(),
        "step": ckpt.get("step"),
        "best_val_loss": ckpt.get("best_val_loss"),
        "precision": "fp16",
    }

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    torch.save(export_payload, tmp_path)
    os.replace(tmp_path, dst_path)

    size_bytes = dst_path.stat().st_size
    size_mb = size_bytes / (1024 * 1024)
    size_dec_mb = size_bytes / 1_000_000
    n_params = sum(
        fp16_sd[k].numel()
        for k in fp16_sd
        if not (model_cfg.tie_weights and k == "lm_head.weight")
    )

    print(f"[ok] Exported FP16 inference weights: {dst_path}")
    print(f"     Parameters: {n_params:,} ({n_params / 1e6:.2f}M)")
    print(f"     File size:  {size_mb:.2f} MiB ({size_dec_mb:.2f} MB decimal)")
    if size_dec_mb >= 90.0:
        print("[warn] Exported file is >= 90 MB; check model size or weight tying.")
    else:
        print("     Status:     Under 90 MB (ready for GitHub <100 MB limit)")


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Strip optimizer states and export yuki_ai.pt as an inference-only FP16 model."
    )
    parser.add_argument(
        "--src",
        type=str,
        default=str(base_dir / "my_ai.pt"),
        help="Source training checkpoint (default: my_ai.pt).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(base_dir / "yuki_ai.pt"),
        help="Destination FP16 inference checkpoint (default: yuki_ai.pt).",
    )
    args = parser.parse_args()

    src = Path(args.src)
    if not src.is_absolute():
        src = base_dir / src
    dst = Path(args.out)
    if not dst.is_absolute():
        dst = base_dir / dst

    export_fp16_weights(src, dst)


if __name__ == "__main__":
    main()
