from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class ModelConfig:
    """Decoder-only Transformer architecture configuration (~43.3M params by default)."""

    vocab_size: int = 4096
    block_size: int = 512
    n_layers: int = 8
    n_heads: int = 10
    d_model: int = 640
    ffn_hidden: int = 1792
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be even for RoPE rotary pairs."
            )
        if self.block_size < 2:
            raise ValueError(f"block_size ({self.block_size}) must be >= 2.")
        if self.vocab_size < 256:
            raise ValueError(f"vocab_size ({self.vocab_size}) must be >= 256.")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


@dataclass
class TrainConfig:
    """Training hyperparameters tuned for an 8GB RTX 2070 Super + Ryzen 5 3600X."""

    data_dir: str = "data"
    tokenizer_path: str = "tokenizer/tokenizer.json"
    out_path: str = "my_ai.pt"
    batch_size: int = 16
    grad_accum_steps: int = 4
    max_steps: int = 5000
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_steps: int = 40
    log_interval: int = 10
    seed: int = 1337
    compile_model: bool = True
    precision: str = "auto"
    num_workers: int = 0
    resume: bool = False
