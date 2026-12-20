"""시퀀스 모델: 결정 하나 = 토큰 하나.  블록 = 짧은 창 어텐션 → 기억 층(TTT/Titans 계열) → MLP.

토큰 t = 화면 t (흑백 S×S 를 펼쳐 선형 투영) + 직전 키 a_{t−1} 임베딩.
출력: 키 a_t 예측(정책), 가치, 다음 화면 예측(h_t + a_t 임베딩 → 화면 t+1).

기억 층 (선형 기억, 머리마다 행렬 M ∈ R^{dv×dk}):
  q, k = 정규화된 투영, v = 투영.  읽기 o_t = M q_t.
  내부 손실 ½ Σ η_t ‖M k_t − v_t‖²  (η_t = η_max·σ(w_η·x_t): 입력 의존 기록 세기).
  청크(C 토큰)마다 한 번에 갱신:  M ← (1 − ᾱ)·M − (1/C) Σ η_t (M k_t − v_t) k_tᵀ   (ᾱ: 입력 의존 망각 게이트의 청크 평균)
  청크 안의 토큰은 청크 시작 시점의 M 을 읽는다 (청크 안의 정보는 어텐션 창이 맡음).
  M 의 초기값 M0 와 모든 투영은 바깥 학습이 갱신을 거슬러 역전파로 배운다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

N_KEYS = 3
START = N_KEYS  # 첫 토큰의 "직전 키"


@dataclass
class ModelConfig:
    size: int = 32           # 화면 한 변
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    mlp_mult: int = 4
    window: int = 8          # 어텐션 창 (토큰 수, 자기 포함).  0 이면 전체(인과) 어텐션
    memory: bool = True      # 기억 층 사용
    memory_layers: str = "all"   # "all" 또는 "0,2" 처럼 층 번호
    chunk: int = 8           # 기억 갱신 단위 (토큰)
    eta_max: float = 1.0     # 기록 세기 상한
    alpha_max: float = 0.1   # 망각 상한 (청크당)
    momentum: float = 0.0    # >0 이면 Titans 식 모멘텀(놀람 누적)
    rope_base: float = 1000.0

    def layer_has_memory(self, i: int) -> bool:
        if not self.memory:
            return False
        if self.memory_layers == "all":
            return True
        return i in {int(s) for s in self.memory_layers.split(",") if s.strip()}

    def to_dict(self) -> dict:
        return asdict(self)


def rope_tables(T: int, dim: int, base: float, device) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    ang = torch.arange(T, device=device).float()[:, None] * inv[None]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).flatten(-2)


class WindowAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h, self.dh, self.window = cfg.n_heads, cfg.d_model // cfg.n_heads, cfg.window
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.base = cfg.rope_base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        cos, sin = rope_tables(T, self.dh, self.base, x.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        i = torch.arange(T, device=x.device)
        rel = i[:, None] - i[None, :]
        mask = rel >= 0
        if self.window > 0:
            mask = mask & (rel < self.window)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(o.transpose(1, 2).reshape(B, T, D))


class LinearMemory(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        D, H = cfg.d_model, cfg.n_heads
        self.h, self.dk = H, D // H
        self.C, self.eta_max, self.alpha_max, self.beta = cfg.chunk, cfg.eta_max, cfg.alpha_max, cfg.momentum
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.gate = nn.Linear(D, D)
        self.eta = nn.Linear(D, H)
        self.alpha = nn.Linear(D, H)
        self.out = nn.Linear(D, D, bias=False)
        self.norm = nn.RMSNorm(self.dk)
        self.M0 = nn.Parameter(torch.zeros(H, self.dk, self.dk))
        nn.init.zeros_(self.eta.weight)
        nn.init.zeros_(self.alpha.weight)
        nn.init.constant_(self.alpha.bias, -3.0)

    def forward(self, x: torch.Tensor, write: bool = True, M: torch.Tensor | None = None,
                return_state: bool = False):
        B, T, D = x.shape
        H, dk, C = self.h, self.dk, self.C
        pad = (-T) % C
        q, k, v = self.qkv(x).view(B, T, 3, H, dk).permute(2, 0, 3, 1, 4)  # (B, H, T, dk)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        eta = self.eta_max * torch.sigmoid(self.eta(x)).transpose(1, 2)        # (B, H, T)
        alpha = self.alpha_max * torch.sigmoid(self.alpha(x)).transpose(1, 2)
        if pad:
            q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
            eta, alpha = F.pad(eta, (0, pad)), F.pad(alpha, (0, pad))   # 채운 자리는 η=0 → 기록 없음
        N = (T + pad) // C
        q, k, v = (t.view(B, H, N, C, dk) for t in (q, k, v))
        eta, alpha = eta.view(B, H, N, C), alpha.view(B, H, N, C)
        if M is None:
            M = self.M0.expand(B, H, dk, dk)
        S = torch.zeros_like(M) if self.beta > 0 else None
        outs = []
        for n in range(N):
            kn, vn = k[:, :, n], v[:, :, n]
            outs.append(q[:, :, n] @ M.transpose(-1, -2))                     # (B, H, C, dv)
            if not write:
                continue
            err = kn @ M.transpose(-1, -2) - vn                               # (B, H, C, dv)
            G = (eta[:, :, n, :, None] * err).transpose(-1, -2) @ kn / C      # (B, H, dv, dk)
            a = alpha[:, :, n].mean(-1)[..., None, None]
            if S is not None:
                S = self.beta * S - G
                M = (1 - a) * M + S
            else:
                M = (1 - a) * M - G
        o = torch.stack(outs, 2).view(B, H, N * C, dk)[:, :, :T]
        o = self.norm(o).transpose(1, 2).reshape(B, T, D)
        o = self.out(o * torch.sigmoid(self.gate(x)))
        return (o, M) if return_state else o


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, memory: bool):
        super().__init__()
        D = cfg.d_model
        self.n1, self.attn = nn.RMSNorm(D), WindowAttention(cfg)
        self.n2, self.mem = (nn.RMSNorm(D), LinearMemory(cfg)) if memory else (None, None)
        self.n3 = nn.RMSNorm(D)
        self.mlp = nn.Sequential(nn.Linear(D, cfg.mlp_mult * D), nn.GELU(), nn.Linear(cfg.mlp_mult * D, D))

    def forward(self, x: torch.Tensor, write: bool = True) -> torch.Tensor:
        x = x + self.attn(self.n1(x))
        if self.mem is not None:
            x = x + self.mem(self.n2(x), write=write)
        return x + self.mlp(self.n3(x))


class PongModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        D, P = cfg.d_model, cfg.size * cfg.size
        self.frame_in = nn.Linear(P, D)
        self.key_in = nn.Embedding(N_KEYS + 1, D)
        self.blocks = nn.ModuleList(Block(cfg, cfg.layer_has_memory(i)) for i in range(cfg.n_layers))
        self.norm = nn.RMSNorm(D)
        self.policy = nn.Linear(D, N_KEYS)
        self.value = nn.Linear(D, 1)
        self.key_next = nn.Embedding(N_KEYS, D)
        self.frame_out = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, P))

    def forward(self, frames: torch.Tensor, prev_keys: torch.Tensor, write: bool = True) -> dict:
        """frames (B, T, S, S) 0/1, prev_keys (B, T) (첫 칸은 START)."""
        B, T = prev_keys.shape
        x = self.frame_in(frames.reshape(B, T, -1).float()) + self.key_in(prev_keys)
        for blk in self.blocks:
            x = blk(x, write=write)
        h = self.norm(x)
        return {"h": h, "logits": self.policy(h), "value": self.value(h).squeeze(-1)}

    def predict_frame(self, h: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        """h_t 와 누른 키 a_t → 다음 화면 로짓 (B, T, S*S)."""
        return self.frame_out(h + self.key_next(keys))


def shift_keys(keys: torch.Tensor) -> torch.Tensor:
    """(B, T) 누른 키 → 각 토큰의 직전 키 (첫 칸 START)."""
    return torch.cat([torch.full_like(keys[:, :1], START), keys[:, :-1]], 1)
