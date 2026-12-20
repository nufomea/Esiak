"""일반 ViT 정책·가치 모델 (기억 층 없음).

입력: 최근 프레임 K 장 (흑백 S×S, 마지막이 현재) + 최근 행동 A 개 (마지막이 직전에 누른 키).
토큰: [프레임 패치 K×P][행동 A][CLS], 서로 모두 볼 수 있는 일반 트랜스포머 (마스크 없음).
  프레임 패치 = 패치 펼침 선형 투영 + 패치 위치 임베딩(프레임끼리 공유) + 시간 임베딩 + 종류 임베딩
  행동       = 키 임베딩(없음/상/하/시작) + 시간 임베딩 + 종류 임베딩
  시간 = 몇 결정 전인가.  프레임 k(0..K−1): K−1−k,  행동 j(0..A−1): A−j  (프레임 t−i 를 보고 누른 키 a_{t−i} 는 같은 시간 i).
출력: CLS → 정책 로짓 (3 키), 가치.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

N_KEYS = 3
START = N_KEYS


@dataclass
class ViTConfig:
    size: int = 32
    patch: int = 16
    frames: int = 4
    actions: int = 4
    d_model: int = 64
    n_layers: int = 3
    n_heads: int = 4
    mlp_mult: int = 4

    def to_dict(self) -> dict:
        return asdict(self)


class Block(nn.Module):
    def __init__(self, d: int, h: int, mult: int):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, mult * d), nn.GELU(), nn.Linear(mult * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(o.transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))


class ViTPolicy(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        assert cfg.size % cfg.patch == 0
        self.g = cfg.size // cfg.patch
        self.n_patch = self.g * self.g
        self.patch_in = nn.Linear(cfg.patch * cfg.patch, D)
        self.pos = nn.Parameter(torch.randn(self.n_patch, D) * 0.02)
        self.time = nn.Embedding(max(cfg.frames, cfg.actions + 1), D)
        self.kind = nn.Embedding(3, D)  # 0 프레임, 1 행동, 2 CLS
        self.key = nn.Embedding(N_KEYS + 1, D)
        self.blocks = nn.ModuleList(Block(D, cfg.n_heads, cfg.mlp_mult) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(D)
        self.policy = nn.Linear(D, N_KEYS)
        self.value = nn.Linear(D, 1)
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        k = torch.arange(cfg.frames)
        j = torch.arange(cfg.actions)
        self.register_buffer("frame_time", cfg.frames - 1 - k, persistent=False)
        self.register_buffer("action_time", cfg.actions - j, persistent=False)

    def forward(self, frames: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """frames (B, K, S, S) 0/1, actions (B, A) → 로짓 (B, 3), 가치 (B,)."""
        c, g, p = self.cfg, self.g, self.cfg.patch
        B, K = frames.shape[:2]
        x = frames.float().view(B, K, g, p, g, p).permute(0, 1, 2, 4, 3, 5).reshape(B, K, g * g, p * p)
        x = self.patch_in(x) + self.pos + self.time(self.frame_time)[:, None] + self.kind.weight[0]
        a = self.key(actions) + self.time(self.action_time) + self.kind.weight[1]
        cls = self.kind.weight[2].expand(B, 1, -1)
        h = torch.cat([x.reshape(B, K * g * g, -1), a, cls], 1)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h[:, -1])
        return self.policy(h), self.value(h).squeeze(-1)
