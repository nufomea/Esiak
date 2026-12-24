"""미로 모델 (기준선 및 세션 내 가소성 기억): 시야 토큰 16개 + 행동 토큰 16개 = 32 토큰.

시야 토큰: 9×9 시야 하나 = 토큰 하나 (벽·탈출점·지나온 길·탈출로 4채널 펼침 324 + "기록 없음" 1 → MLP).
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
from .model import LinearMemory, ModelConfig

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
    memory_mode: str = "none"  # none: 기준선, anp: 읽기/기록, frozen: 기록 없음
    memory_dim: int = 32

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
        if cfg.memory_mode not in ("none", "anp", "frozen"):
            raise ValueError("memory_mode: none, anp, frozen")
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
        self.memory = None
        if cfg.memory_mode != "none":
            if cfg.memory_dim <= 0 or cfg.memory_dim % cfg.n_heads:
                raise ValueError("memory_dim 은 n_heads 의 양의 배수여야 합니다.")
            self.memory_in = nn.Linear(D, cfg.memory_dim)
            self.memory = LinearMemory(ModelConfig(d_model=cfg.memory_dim, n_heads=cfg.n_heads,
                                                   chunk=1, momentum=0.0))
            self.memory_out = nn.Linear(cfg.memory_dim, D, bias=False)
        self.register_buffer("obs_time", torch.arange(cfg.frames - 1, -1, -1), persistent=False)
        self.register_buffer("act_time", torch.arange(cfg.actions, 0, -1), persistent=False)

    def encode(self, obs: torch.Tensor, acts: torch.Tensor) -> torch.Tensor:
        """obs (B, 16, 325), acts (B, 16, 5) (오래된 것 → 최근) → 현재 은닉 (B, D)."""
        o = self.obs_in(obs.float()) + self.time(self.obs_time) + self.kind.weight[0]
        a = self.act_in(acts.float()) + self.time(self.act_time) + self.kind.weight[1]
        h = torch.cat([o, a], 1)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h[:, self.cfg.frames - 1])   # 현재 시야 토큰

    def _remember(self, h: torch.Tensor, state: torch.Tensor | None = None):
        """h (B, T, D) 를 시간 순서대로 읽고 기록. 내부 상태는 (B, H, dk, dk)."""
        if self.memory is None:
            return h, None
        o, state = self.memory(self.memory_in(h), write=self.cfg.memory_mode == "anp",
                               M=state, return_state=True)
        return h + self.memory_out(o), state

    def reset_state(self, state: torch.Tensor | None, done: torch.Tensor):
        """종료된 환경만 학습된 초기 기억으로 되돌린다."""
        if state is None:
            return None
        return torch.where(done[:, None, None, None], self.memory.M0.detach(), state)

    def step(self, obs: torch.Tensor, acts: torch.Tensor, state: torch.Tensor | None = None):
        """한 결정: 현재 관측을 이전 기억으로 읽은 후 1회 기록한다."""
        h, state = self._remember(self.encode(obs, acts)[:, None], state)
        h = h[:, 0]
        return self.policy(h), self.value(h).squeeze(-1), h, state

    def forward(self, obs: torch.Tensor, acts: torch.Tensor):
        """독립 관측(기준선 또는 새 세션 첫 결정)."""
        return self.step(obs, acts)[:3]

    def replay(self, obs: torch.Tensor, acts: torch.Tensor, valid: torch.Tensor):
        """한 세션씩 시간 순서로 재현하고 모든 실제 프레임만 반환한다.
        obs (B, T, F, OBS_DIM), acts (B, T, A, ACT_DIM), valid (B, T).
        패딩은 세션 끝에만 있으며 다른 세션의 기억에는 영향이 없다.
        """
        h = self.encode(obs[valid], acts[valid])
        if self.memory is not None:
            seq = h.new_zeros((*valid.shape, h.shape[-1]))
            seq[valid] = h
            seq, _ = self._remember(seq)
            h = seq[valid]
        return self.policy(h), self.value(h).squeeze(-1), h

    def predict_view(self, h: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        return self.view_out(h + self.key_next(keys))
