"""미로 모델 (기억 신경망 없음 = 비교 기준선): 시야 토큰 16개 + 행동 토큰 16개 = 32 토큰.

시야 토큰: 9×9 시야 하나 = 토큰 하나 (벽·탈출점·지나온 길·막다른 길·탈출로 5채널 펼침 405 + "기록 없음" 1 → MLP).
행동 토큰: 상·하·좌·우 원핫 + "기록 없음" 1 → 선형 투영.
시간 임베딩: 시야 o_{t−i} 는 시간 i (i = 0…15), 그 시야를 보고 누른 키 a_{t−i} 도 시간 i (i = 1…16).
종류 임베딩(시야/행동).  마스크 없는 트랜스포머.  출력은 현재 시야 토큰(시간 0)에서:
  정책 (키 4개 중 하나), 가치, predict_view(h, 키) = 그 키를 눌렀을 때의 다음 시야 예측 (보조 손실).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .maze import N_ACTIONS, VIEW_DIM

OBS_DIM = VIEW_DIM + 1
ACT_DIM = N_ACTIONS + 1


@dataclass
class MazeModelConfig:
    frames: int = 16
    actions: int = 16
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
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))
        return x + self.mlp(self.n2(x))


class MazeNet(nn.Module):
    def __init__(self, cfg: MazeModelConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.obs_in = nn.Sequential(nn.Linear(OBS_DIM, D), nn.GELU(), nn.Linear(D, D))
        self.act_in = nn.Linear(ACT_DIM, D)
        self.time = nn.Embedding(max(cfg.frames, cfg.actions + 1), D)
        self.kind = nn.Embedding(2, D)
        self.blocks = nn.ModuleList(Block(D, cfg.n_heads, cfg.mlp_mult) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(D)
        self.policy = nn.Linear(D, N_ACTIONS)
        self.value = nn.Linear(D, 1)
        self.key_next = nn.Embedding(N_ACTIONS, D)
        self.view_out = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, VIEW_DIM))
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        self.register_buffer("obs_time", torch.arange(cfg.frames - 1, -1, -1), persistent=False)
        self.register_buffer("act_time", torch.arange(cfg.actions, 0, -1), persistent=False)

    def forward(self, obs: torch.Tensor, acts: torch.Tensor):
        """obs (B, 16, 406), acts (B, 16, 5) (오래된 것 → 최근) → (로짓 (B, 4), 가치 (B,), 은닉 (B, D))."""
        o = self.obs_in(obs.float()) + self.time(self.obs_time) + self.kind.weight[0]
        a = self.act_in(acts.float()) + self.time(self.act_time) + self.kind.weight[1]
        h = torch.cat([o, a], 1)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h[:, self.cfg.frames - 1])   # 현재 시야 토큰
        return self.policy(h), self.value(h).squeeze(-1), h

    def predict_view(self, h: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        return self.view_out(h + self.key_next(keys))
