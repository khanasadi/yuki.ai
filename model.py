from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ModelConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in FP32 for FP16 stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(orig_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE) with dynamic cache extension."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        inv_freq = self.inv_freq.to(device=device)
        freqs = torch.outer(t, inv_freq)  # (seq_len, head_dim // 2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
        self.register_buffer(
            "cos_cached", emb.cos()[None, None, :, :], persistent=False
        )
        self.register_buffer(
            "sin_cached", emb.sin()[None, None, :, :], persistent=False
        )

    def get_cos_sin(
        self, offset: int, seq_len: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        required_len = offset + seq_len
        if required_len > self.cos_cached.shape[2] or self.cos_cached.device != device:
            new_limit = max(required_len, self.cos_cached.shape[2])
            self._build_cache(new_limit, device=device)
        return (
            self.cos_cached[:, :, offset:required_len, :],
            self.sin_cached[:, :, offset:required_len, :],
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_fp32 = q.float()
    k_fp32 = k.float()
    q_rot = (q_fp32 * cos) + (rotate_half(q_fp32) * sin)
    k_rot = (k_fp32 * cos) + (rotate_half(k_fp32) * sin)
    return q_rot.to(q.dtype), k_rot.to(k.dtype)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE, fused QKV, SDPA, and KV caching."""

    def __init__(self, config: ModelConfig, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        self.d_model = config.d_model
        self.dropout = config.dropout
        self.rope = rope

        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.resid_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = x.shape

        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        past_len = past_kv[0].shape[2] if past_kv is not None else 0
        cos, sin = self.rope.get_cos_sin(past_len, seq_len, device=x.device)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)

        present_kv = (k, v) if use_cache else None

        dropout_p = self.dropout if self.training else 0.0
        if past_kv is None:
            # Pure causal self-attention: dispatches directly to Flash / Mem-Efficient SDPA.
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=True
            )
        elif seq_len == 1:
            # Single-token decode with KV cache: attends to all cached + current keys.
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False
            )
        else:
            # Multi-token prefill with non-empty KV cache.
            total_k = k.shape[2]
            q_pos = torch.arange(seq_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= (past_len + q_pos)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        out = self.resid_dropout(self.o_proj(out))
        return out, present_kv


class SwiGLU(nn.Module):
    """Gated Linear Unit with SiLU activation (Llama-style feed-forward network)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(config.d_model, 2 * config.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(config.ffn_hidden, config.d_model, bias=False)
        self.dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.dropout(self.down_proj(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    """Pre-norm decoder block with RMSNorm, RoPE attention, and SwiGLU MLP."""

    def __init__(self, config: ModelConfig, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config, rope)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLU(config)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present_kv = self.attn(
            self.attn_norm(x), past_kv=past_kv, use_cache=use_cache
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, present_kv


class TransformerLM(nn.Module):
    """Standalone decoder-only Transformer language model."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = (
            nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        )
        self.rope = RotaryEmbedding(
            head_dim=config.head_dim,
            max_seq_len=config.block_size,
            theta=config.rope_theta,
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, self.rope) for _ in range(config.n_layers)]
        )
        self.norm_f = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        self.apply(self._init_weights)
        # Scale residual projections by 1 / sqrt(2 * n_layers) for stable gradient flow.
        resid_std = 0.02 / math.sqrt(2.0 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=resid_std)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        # Avoid double-counting tied embedding / lm_head weights.
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[list[tuple[torch.Tensor, torch.Tensor]]]]:
        x = self.emb_dropout(self.tok_emb(input_ids))

        new_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = (
            [] if use_cache else None
        )
        for idx, block in enumerate(self.blocks):
            layer_past = past_kvs[idx] if past_kvs is not None else None
            x, present = block(x, past_kv=layer_past, use_cache=use_cache)
            if use_cache and new_kvs is not None and present is not None:
                new_kvs.append(present)

        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss, new_kvs

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float,
        top_k: Optional[int],
        top_p: Optional[float],
    ) -> torch.Tensor:
        # logits: (B, vocab_size)
        if temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        logits = logits / temperature

        if top_k is not None and top_k > 0:
            k = min(top_k, logits.size(-1))
            top_vals, _ = torch.topk(logits, k, dim=-1)
            threshold = top_vals[:, -1].unsqueeze(-1)
            logits = logits.masked_fill(logits < threshold, float("-inf"))

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)

            sorted_remove = cum_probs > top_p
            # Shift right so the first token crossing top_p is always retained.
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()
            sorted_remove[..., 0] = False

            remove_mask = torch.zeros_like(sorted_remove)
            remove_mask.scatter_(dim=-1, index=sorted_indices, src=sorted_remove)
            logits = logits.masked_fill(remove_mask, float("-inf"))

        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 200,
        temperature: float = 0.8,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.95,
        eos_token_id: Optional[int] = None,
        on_token: Optional[Callable[[int], bool]] = None,
    ) -> torch.Tensor:
        """
        Autoregressive token generation with KV caching.

        Args:
            input_ids: Prompt token IDs of shape (1, seq_len) or (seq_len,).
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0.0 = greedy argmax).
            top_k: Top-k truncation (None or <=0 disables).
            top_p: Nucleus sampling threshold (None or >=1.0 disables).
            eos_token_id: Optional stop token ID.
            on_token: Optional callback(token_id) -> bool. Returning False stops generation.
        """
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)

        if input_ids.size(1) == 0:
            raise ValueError("input_ids must contain at least one token.")

        if max_new_tokens <= 0:
            return input_ids

        # Keep room inside block_size for generation while preserving at least 1 prompt token.
        max_prompt_len = max(1, self.config.block_size - max_new_tokens)
        if input_ids.size(1) > max_prompt_len:
            input_ids = input_ids[:, -max_prompt_len:]

        generated = input_ids
        past_kvs: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None
        cur_input = input_ids
        finished = False

        for _ in range(max_new_tokens):
            logits, _, past_kvs = self.forward(
                cur_input, past_kvs=past_kvs, use_cache=True
            )
            next_token = self._sample_next_token(
                logits[:, -1, :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
            generated = torch.cat((generated, next_token), dim=1)
            cur_input = next_token

            token_id = int(next_token.item())
            if on_token is not None:
                should_continue = on_token(token_id)
                if not should_continue:
                    finished = True
                    break

            if eos_token_id is not None and token_id == eos_token_id:
                finished = True
                break

            if generated.size(1) >= self.config.block_size:
                break

        if finished:
            return generated
        return generated
