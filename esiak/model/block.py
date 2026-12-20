"""Pre-norm 트랜스포머 블록 (RMSNorm -> Attention / MoE -> residual)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import ModelConfig
from .attention import Attention
from .layers import RMSNorm
from .moe import MoE


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = MoE(cfg)

    def forward(self, x: torch.Tensor, memory_delta: dict[str, torch.Tensor] | None = None, rope=None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), rope)
        x = x + self.ffn(self.ffn_norm(x), memory_delta)
        return x
