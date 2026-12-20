"""일반 ViT (기억 신경망 없음): 프레임 2개 + 행동 8개 → 행동 하나(정책)·가치·다음 프레임 하나.

입력
  frames  (B, 2, 32, 32): 잔상 중첩 프레임 [한 결정 전, 현재].  중첩 = max(현재 화면, decay × 직전 중첩).
  actions (B, 8, 6): 최근 행동 8개 (오래된 것 → 직전).  각 행동 = 5개 키(상·하·좌·우·특수) 0/1 + "기록 없음" 표시 1칸.
토큰: [프레임 패치 2×P][행동 8][CLS], 마스크 없는 일반 트랜스포머.
  프레임 패치 = 패치 선형 투영 + 패치 위치 임베딩(프레임끼리 공유) + 시간 임베딩 + 종류 임베딩
  행동       = 키 벡터 선형 투영 + 시간 임베딩 + 종류 임베딩
  시간 = 몇 결정 전인가: 프레임 [1, 0], 행동 [8, 7, …, 1]  (프레임 t−i 와 그것을 보고 누른 키 a_{t−i} 는 같은 시간 i)
출력 (CLS)
  policy: 키 5개 각각의 누름 로짓 (독립 베르누이; 모두 꺼지면 "없음")
  value
  predict_frame(h, keys): 누른 키를 반영한 다음 화면(32×32) 로짓
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

N_KEYS = 5
ACTION_DIM = N_KEYS + 1   # + "기록 없음"


@dataclass
class ViTConfig:
    size: int = 32
    patch: int = 8
    frames: int = 2
    actions: int = 8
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


class ViT(nn.Module):
    def __init__(self, cfg: ViTConfig):
        super().__init__()
        self.cfg = cfg
        D, p = cfg.d_model, cfg.patch
        assert cfg.size % p == 0
        self.g = cfg.size // p
        self.patch_in = nn.Linear(p * p, D)
        self.pos = nn.Parameter(torch.randn(self.g * self.g, D) * 0.02)
        self.time = nn.Embedding(max(cfg.frames, cfg.actions + 1), D)
        self.kind = nn.Embedding(3, D)  # 0 프레임, 1 행동, 2 CLS
        self.action_in = nn.Linear(ACTION_DIM, D)
        self.blocks = nn.ModuleList(Block(D, cfg.n_heads, cfg.mlp_mult) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(D)
        self.policy = nn.Linear(D, N_KEYS)
        self.value = nn.Linear(D, 1)
        self.key_next = nn.Linear(N_KEYS, D)
        self.frame_out = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, cfg.size * cfg.size))
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        self.register_buffer("frame_time", torch.arange(cfg.frames - 1, -1, -1), persistent=False)
        self.register_buffer("action_time", torch.arange(cfg.actions, 0, -1), persistent=False)

    def forward(self, frames: torch.Tensor, actions: torch.Tensor):
        """→ (로짓 (B, 5), 가치 (B,), CLS 은닉 (B, D))."""
        g, p = self.g, self.cfg.patch
        B, K = frames.shape[:2]
        x = frames.float().view(B, K, g, p, g, p).permute(0, 1, 2, 4, 3, 5).reshape(B, K, g * g, p * p)
        x = self.patch_in(x) + self.pos + self.time(self.frame_time)[:, None] + self.kind.weight[0]
        a = self.action_in(actions.float()) + self.time(self.action_time) + self.kind.weight[1]
        h = torch.cat([x.reshape(B, K * g * g, -1), a, self.kind.weight[2].expand(B, 1, -1)], 1)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h[:, -1])
        return self.policy(h), self.value(h).squeeze(-1), h

    def predict_frame(self, h: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        return self.frame_out(h + self.key_next(keys.float()))
