from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chat import ByteStreamDecoder  # noqa: E402
from config import ModelConfig  # noqa: E402
from model import RMSNorm, TransformerLM, apply_rotary_pos_emb, rotate_half  # noqa: E402
from train import configure_optimizer, get_lr, save_checkpoint, select_precision  # noqa: E402
from config import TrainConfig  # noqa: E402


def test_default_param_budget() -> None:
    cfg = ModelConfig()
    model = TransformerLM(cfg)
    n_params = model.count_parameters()
    assert 30_000_000 <= n_params <= 50_000_000, f"Expected 30M-50M params, got {n_params:,}"
    print(f"[pass] param_count: {n_params:,} ({n_params / 1e6:.2f}M)")


def test_forward_backward_and_grad() -> None:
    cfg = ModelConfig(
        vocab_size=512, block_size=64, n_layers=2, n_heads=4, d_model=128, ffn_hidden=384
    )
    model = TransformerLM(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 32))
    y = torch.randint(0, cfg.vocab_size, (2, 32))
    logits, loss, _ = model(x, targets=y)
    assert logits.shape == (2, 32, cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad, "No gradients flowed to parameters."
    print("[pass] forward_backward")


def test_kv_cache_equivalence() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=256, block_size=64, n_layers=2, n_heads=4, d_model=128, ffn_hidden=384, dropout=0.0
    )
    model = TransformerLM(cfg).eval()
    tokens = torch.randint(0, cfg.vocab_size, (1, 12))

    with torch.inference_mode():
        full_logits, _, _ = model(tokens, use_cache=False)

        # Prefill first 5 tokens, then decode 7 tokens one-by-one with KV cache
        logits, _, past = model(tokens[:, :5], use_cache=True)
        step_logits = [logits]
        for pos in range(5, 12):
            logits, _, past = model(tokens[:, pos : pos + 1], past_kvs=past, use_cache=True)
            step_logits.append(logits)
        cached_logits = torch.cat(step_logits, dim=1)

    max_diff = (full_logits - cached_logits).abs().max().item()
    assert max_diff < 1e-4, f"KV cache mismatch: max_diff={max_diff}"
    print(f"[pass] kv_cache_equivalence (max_diff={max_diff:.2e})")


def test_generation_sampling_modes() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=256, block_size=32, n_layers=2, n_heads=4, d_model=128, ffn_hidden=384
    )
    model = TransformerLM(cfg).eval()
    prompt = torch.tensor([[2, 10, 20]])

    out_greedy = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    assert out_greedy.shape == (1, 13)

    out_sampled = model.generate(
        prompt, max_new_tokens=10, temperature=0.8, top_k=20, top_p=0.9
    )
    assert out_sampled.shape == (1, 13)
    print("[pass] generation_sampling_modes")


def test_checkpoint_roundtrip() -> None:
    cfg = ModelConfig(
        vocab_size=256, block_size=32, n_layers=2, n_heads=4, d_model=128, ffn_hidden=384
    )
    model = TransformerLM(cfg)
    tcfg = TrainConfig(max_steps=10, warmup_steps=2)
    opt = configure_optimizer(model, tcfg, torch.device("cpu"))
    scaler = torch.amp.GradScaler("cpu", enabled=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "my_ai.pt"
        save_checkpoint(ckpt_path, model, opt, scaler, 5, 3.14, tcfg, "fp16")
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        rebuilt = TransformerLM(ModelConfig.from_dict(loaded["model_config"]))
        rebuilt.load_state_dict(loaded["model_state_dict"])
        assert loaded["step"] == 5
        assert abs(loaded["best_val_loss"] - 3.14) < 1e-6
    print("[pass] checkpoint_roundtrip (weights_only=True)")


def test_schedule_and_norms() -> None:
    tcfg = TrainConfig(max_steps=100, warmup_steps=10, learning_rate=6e-4, min_lr=6e-5)
    assert abs(get_lr(0, tcfg) - 6e-5) < 1e-9
    assert abs(get_lr(10, tcfg) - 6e-4) < 1e-9
    assert abs(get_lr(100, tcfg) - 6e-5) < 1e-9

    norm = RMSNorm(16)
    x = torch.randn(2, 4, 16)
    y = norm(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    print("[pass] lr_schedule_and_rmsnorm")


def test_byte_stream_decoder_utf8() -> None:
    class DummyTokenizer:
        def __init__(self) -> None:
            self._map = {
                0: "<|bos|>",
                1: "<|eos|>",
                2: "Hello",
                3: "Ġworld",
                # Split multi-byte UTF-8 euro sign (E2 82 AC) across three tokens
                4: "â",
                5: "Ĥ",
                6: "¬",
            }
            self._inv = {v: k for k, v in self._map.items()}

        def token_to_id(self, tok: str):
            return self._inv.get(tok)

        def id_to_token(self, tid: int):
            return self._map.get(tid)

    dec = ByteStreamDecoder(DummyTokenizer())  # type: ignore[arg-type]
    out = "".join(dec.push(t) for t in [0, 2, 3, 4, 5, 6, 1]) + dec.flush()
    assert out == "Hello world€", f"Unexpected decoded stream: {out!r}"
    print("[pass] byte_stream_decoder_utf8")


if __name__ == "__main__":
    test_default_param_budget()
    test_forward_backward_and_grad()
    test_kv_cache_equivalence()
    test_generation_sampling_modes()
    test_checkpoint_roundtrip()
    test_schedule_and_norms()
    test_byte_stream_decoder_utf8()
    print("All smoke tests passed.")
    # torch 2.14.1 cp315 Windows wheels segfault during interpreter shutdown after
    # autograd has run; all tests already passed and printed, so exit hard cleanly.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
