"""게임 모델: 최근 K 프레임(RGBA 64x64)을 패치 토큰으로 보는 트랜스포머 + 정책·가치·다음 프레임 예측 헤드.

* 프레임을 8x8 패치 64 개 토큰으로 자르고, 최근 K 프레임 토큰 + 읽기(readout) 토큰 1 개를 양방향 어텐션으로 본다.
* 각 프레임 토큰에는 그 프레임 직후에 실행된 행동(마지막 프레임은 '아직 모름')의 임베딩을 더한다.
* 블록은 pre-norm Block (양방향 어텐션 + MoE/zero expert).  use_memory=True 이면 공유 전문가 자리가 기억 신경망,
  False 이면 같은 크기의 일반 SwiGLU 공유 전문가 (비교 모델).
* 출력: 정책 logits (6 키), 가치, 다음 프레임 예측 (행동 조건부, RGBA 64x64).
* 기억 기록 (use_memory): 전이 (최근 K 프레임, 행동 → 다음 프레임) 을 모아
    프레임 임베딩 → 1번 레이어 어텐션(고정) → [RMSNorm → 기억_l → 잔차] x L → 최종 norm·이미지 헤드(고정)
  로 다음 프레임을 예측하는 MSE 로 Δ 만 기억 전용 Adam 으로 갱신한다 (NTP 와 같은 방식).
  1번 레이어 어텐션 출력은 기억과 무관하므로, 행동을 고를 때의 순전파에서 그대로 받아 다시 계산하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from ..games.base import N_ACTIONS, SCREEN
from ..model.layers import RMSNorm
from ..model.memory import MemoryAdam, MemoryGradScaler, MemoryState, fp16_autocast_active, write_memory
from ..model.moe import ZeroExpertRouter
from ..model.block import Block

UNKNOWN_ACTION = N_ACTIONS  # 아직 실행되지 않은 행동 자리


@dataclass
class VisionConfig:
    frames: int = 4       # 어텐션이 보는 최근 프레임 수 (K)
    patch: int = 8        # 패치 크기 (64/8 = 8x8 = 64 패치)
    channels: int = 4     # RGBA


class GameModel(nn.Module):
    def __init__(self, cfg: ModelConfig, vcfg: VisionConfig):
        super().__init__()
        self.cfg, self.vcfg = cfg, vcfg
        d = cfg.d_model
        self.grid = SCREEN // vcfg.patch
        self.n_patches = self.grid * self.grid
        self.patch_dim = vcfg.channels * vcfg.patch * vcfg.patch
        self.seq_len = vcfg.frames * self.n_patches + 1

        self.patch_embed = nn.Linear(self.patch_dim, d)
        self.pos_emb = nn.Parameter(torch.zeros(self.seq_len, d))
        self.readout_emb = nn.Parameter(torch.zeros(1, d))
        self.action_emb = nn.Embedding(N_ACTIONS + 1, d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(d, cfg.norm_eps)
        self.policy_head = nn.Linear(d, N_ACTIONS)
        self.value_head = nn.Linear(d, 1)
        self.image_head1 = nn.Linear(d, d)
        self.image_head2 = nn.Linear(d, self.patch_dim)

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.readout_emb, std=0.02)
        nn.init.normal_(self.policy_head.weight, std=0.001)  # 처음엔 거의 균등한 정책
        nn.init.zeros_(self.value_head.weight)
        self.memory_optimizer = (
            MemoryAdam(cfg.memory_lr, cfg.memory_betas, cfg.memory_eps, cfg.memory_weight_decay)
            if cfg.use_memory else None
        )
        self.memory_scaler = MemoryGradScaler()

    # ------------------------------------------------------------------ 입력/출력 변환
    def patchify(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, K, C, 64, 64) → (B, K, 64, C*p*p)"""
        B, K, C, H, W = frames.shape
        p, g = self.vcfg.patch, self.grid
        x = frames.view(B, K, C, g, p, g, p).permute(0, 1, 3, 5, 2, 4, 6)
        return x.reshape(B, K, g * g, C * p * p)

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """(B, 64, C*p*p) → (B, C, 64, 64)"""
        B = patches.shape[0]
        p, g, C = self.vcfg.patch, self.grid, self.vcfg.channels
        x = patches.view(B, g, g, C, p, p).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, C, g * p, g * p)

    def embed(self, frames: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """frames (B, K, 4, 64, 64), actions (B, K) → 토큰 (B, K*64+1, d)"""
        B, K = actions.shape
        x = self.patch_embed(self.patchify(frames))                     # (B, K, 64, d)
        x = x + self.action_emb(actions)[:, :, None, :]
        x = x.reshape(B, K * self.n_patches, -1)
        x = torch.cat([x, self.readout_emb.expand(B, 1, -1).to(x.dtype)], dim=1)
        return x + self.pos_emb

    # ------------------------------------------------------------------ 순전파
    def forward(self, frames: torch.Tensor, actions: torch.Tensor, memory: MemoryState | None = None,
                return_write_input: bool = False):
        """반환: logits (B, 6), value (B,), patch_h (B, 64, d) 최근 프레임 패치의 최종 표현
        [, write_x (B, 64, d): 기억 기록 입력 = 1번 레이어 어텐션 직후의 최근 프레임 패치 토큰 (분리됨)]."""
        x = self.embed(frames, actions)
        write_x = None
        for i, block in enumerate(self.blocks):
            delta = None
            if memory is not None:
                delta = {k: v.detach() for k, v in memory.deltas[i].items()}
            if i == 0 and return_write_input:
                x = x + block.attn(block.attn_norm(x))
                write_x = x[:, -1 - self.n_patches:-1].detach()
                x = x + block.ffn(block.ffn_norm(x), delta)
            else:
                x = block(x, delta)
        x = self.norm(x)
        readout = x[:, -1]
        patch_h = x[:, -1 - self.n_patches:-1]
        out = (self.policy_head(readout).float(), self.value_head(readout).float().squeeze(-1), patch_h)
        return out + (write_x,) if return_write_input else out

    def predict_next(self, patch_h: torch.Tensor, action: torch.Tensor, detach_head: bool = False) -> torch.Tensor:
        """최근 프레임 패치 표현 + 실행한 행동 → 다음 프레임 (B, 4, 64, 64), [0, 1]."""
        h = patch_h + self.action_emb(action)[:, None, :].to(patch_h.dtype)
        if detach_head:
            h = F.linear(h, self.image_head1.weight.detach(), self.image_head1.bias.detach())
            h = F.linear(F.silu(h), self.image_head2.weight.detach(), self.image_head2.bias.detach())
        else:
            h = self.image_head2(F.silu(self.image_head1(h)))
        return torch.sigmoid(self.unpatchify(h.float()))

    # ------------------------------------------------------------------ 기억 신경망
    def init_memory_state(self, batch_size: int, device=None) -> MemoryState:
        assert self.cfg.use_memory, "use_memory=False 인 모델(비교 모델)입니다."
        device = device or self.pos_emb.device
        return MemoryState.zeros([b.ffn.memory.shapes() for b in self.blocks], batch_size, device)

    @torch.no_grad()
    def write_input(self, frames: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """기억 기록 입력만 계산: frames (B, K, 4, 64, 64), actions (B, K) → (B, 64, d)."""
        b0 = self.blocks[0]
        x = self.embed(frames, actions)
        x = x + b0.attn(b0.attn_norm(x))
        return x[:, -1 - self.n_patches:-1]

    def memory_write(self, state: MemoryState, write_x: torch.Tensor, executed: torch.Tensor,
                     next_frames: torch.Tensor, valid: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """환경마다 W 개 전이를 기억에 기록한다 (다음 프레임 예측, NTP 와 같은 방식).

        write_x (B, W, 64, d): 각 전이의 기록 입력 (forward(return_write_input=True) 또는 write_input()),
        executed (B, W), next_frames (B, W, 4, 64, 64),
        valid (B, W) bool: 현재 세션에 속한 전이만 True (세션이 바뀌기 전 전이는 쓰지 않는다).
        반환: 환경별 예측 로스 (B,)
        """
        B, W = executed.shape
        steps = steps or self.cfg.memory_steps_per_write
        # 기억 모델은 토큰별로만 동작하므로 전이들의 패치 토큰을 환경별로 이어 붙인다
        x = write_x.reshape(B, W * self.n_patches, -1).detach()
        act = executed.reshape(B * W)
        target = next_frames.reshape(B * W, *next_frames.shape[2:])
        weight = valid.float()
        denom = weight.sum(1).clamp(min=1)
        def predict_loss(h: torch.Tensor) -> torch.Tensor:
            h = self.norm(h, detach_weight=True).reshape(B * W, self.n_patches, -1)
            pred = self.predict_next(h, act, detach_head=True)
            mse = (pred - target).pow(2).flatten(1).mean(1).view(B, W)
            return (mse * weight).sum(1) / denom

        scaler = self.memory_scaler if fp16_autocast_active(x.device.type) else None
        return write_memory(self.blocks, state, x, predict_loss, self.memory_optimizer, scaler, steps,
                            active=valid.any(1))

    # ------------------------------------------------------------------ MoE 균형 / 파라미터
    @torch.no_grad()
    def update_router_biases(self) -> dict[str, float]:
        stats = [m.update_bias() for m in self.modules() if isinstance(m, ZeroExpertRouter)]
        stats = [s for s in stats if s]
        if not stats:
            return {}
        return {k: sum(s[k] for s in stats) / len(stats) for k in stats[0]}

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
