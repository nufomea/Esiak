"""양방향 Multi-Head Attention (PyTorch SDPA, 마스크 없음).

위치 정보는 게임 모델이 담당한다: 패치 위치는 학습된 임베딩, 시간(몇 결정 전인지)은 학습된 임베딩 또는
시간 축 RoPE (rope=(cos, sin) 가 주어지면 q/k 의 앞쪽 일부 차원만 시간에 따라 회전, 나머지 차원은 그대로).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        d = cfg.d_model
        # q/k/v 를 분리된 행렬로 두어 Muon 이 각각 직교화하도록 한다.
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = apply_rope(q, rope), apply_rope(k, rope)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # SDPA 는 GPU/dtype 조건이 맞으면 FlashAttention / memory-efficient 커널을 사용한다.
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(y)


def apply_rope(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """x (B, H, T, hd) 의 앞 2*F 차원을 (짝, 홀) 쌍으로 회전.  cos/sin: (T, F).  각도 0 인 토큰은 그대로."""
    cos, sin = rope
    f = cos.shape[-1]
    rot, rest = x[..., :2 * f], x[..., 2 * f:]
    x1, x2 = rot[..., 0::2], rot[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)
    return torch.cat([out, rest], dim=-1)
