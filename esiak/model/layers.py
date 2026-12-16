"""기본 레이어: RMSNorm, RoPE, SwiGLU."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, detach_weight: bool = False) -> torch.Tensor:
        w = self.weight.detach() if detach_weight else self.weight
        return rms_norm(x, w, self.eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # 정규화 통계는 fp32 로 계산해 bf16 autocast 에서도 안정적으로 동작하도록 한다.
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (x * weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    """RoPE (rotate-half 방식). cos/sin 테이블을 버퍼로 캐시한다."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build(max_seq_len)

    def _build(self, seq_len: int) -> None:
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)          # (T, hd/2)
        emb = torch.cat([freqs, freqs], dim=-1)         # (T, hd)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)
        self.max_seq_len = seq_len

    def forward(self, q: torch.Tensor, k: torch.Tensor, offset: int = 0):
        """q, k: (B, H, T, hd)."""
        T = q.shape[-2]
        if offset + T > self.max_seq_len:
            self._build(max(offset + T, 2 * self.max_seq_len))
        cos = self.cos[offset:offset + T].to(q.dtype)
        sin = self.sin[offset:offset + T].to(q.dtype)
        return _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


class SwiGLU(nn.Module):
    """FFN(x) = W2( SiLU(W1 x) * W3 x ).  W1/W3 를 분리해 Muon 이 각각 직교화하도록 한다."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)  # gate
        self.w3 = nn.Linear(dim, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, dim, bias=False)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
