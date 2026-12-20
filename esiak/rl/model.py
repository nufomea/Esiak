"""게임 모델: 최근 K 프레임(RGB 64x64)을 패치 토큰으로 보는 트랜스포머 + 정책·가치·다음 프레임 예측 헤드.

* 토큰: [최근 K 프레임의 패치 토큰][지난 M 개 행동 토큰][읽기(readout) 토큰][연습 토큰], 마스크 없는 양방향 어텐션.
  - 패치 토큰 = 패치 임베딩 + 패치 위치 임베딩 (+ 시간 임베딩)
  - 행동 토큰 = 실행된 키 임베딩 (교과서 플레이면 교과서가 누른 키, 기록이 없으면 '모름') (+ 시간 임베딩)
  - 시간 = 몇 결정 전인지.  ago 프레임과, 그 프레임 직후에 실행된 행동이 같은 시간값을 가진다.
    time_encoding="emb": 학습된 시간 임베딩을 더한다.  "rope": 시간 축 RoPE (q/k 의 앞쪽 rope_frac 차원만 회전,
    읽기·연습 토큰은 회전 없음 = 현재 시점).  패치 위치는 어느 쪽이든 학습된 임베딩.
  - 연습 토큰: 연습 구간(교과서 플레이를 보는 중)이면 '연습', 아니면 '실전' 임베딩.
* 다음 프레임 예측의 행동 조건은 따로 둔 임베딩(next_action_emb)을 쓴다 (공유하지 않음).
* 블록은 pre-norm Block (양방향 어텐션 + MoE/zero expert).  use_memory=True 이면 공유 전문가 자리가 기억 신경망,
  False 이면 같은 크기의 일반 SwiGLU 공유 전문가 (비교 모델).
* 출력: 정책 logits (6 키), 가치, 다음 프레임 예측 (행동 조건부, RGB 64x64).

기억 (use_memory): 기억 가중치 = W0 + Δ_장기 (모든 레이어) + Δ_단기 (앞쪽 레이어만).  둘 다 세션마다 0 으로 초기화.
  기록 로스 = 다음 프레임 MSE × frame_coef + 다음 행동 CE(정책 헤드 logits vs 실행된 키) × 행동 가중치
  * 단기 기록 (매 스텝): 앞쪽 n 개 레이어만 가동 (라우팅 전문가 포함, 고정) → 최종 norm → 헤드.  Δ_단기 만 갱신.
  * 장기 기록 (모아서): 모델 전체 가동 (라우팅 전문가 포함, 고정).  Δ_장기 만 갱신.
  1번 레이어 어텐션 출력은 기억과 무관하므로, 행동을 고를 때의 순전파에서 그대로 받아(attn0) 다시 계산하지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from ..games.base import N_ACTIONS, SCREEN
from ..model.layers import RMSNorm
from ..model.memory import MemoryAdam, MemoryGradScaler, MemoryState, fp16_autocast_active, update_memory
from ..model.moe import ZeroExpertRouter
from ..model.block import Block

UNKNOWN_ACTION = N_ACTIONS  # 아직 실행되지 않은 행동 자리

Deltas = list  # 레이어별 {w1, w3, w2} -> (B, out, in) 또는 None


@dataclass
class VisionConfig:
    frames: int = 4       # 어텐션이 보는 최근 프레임 수 (K)
    patch: int = 8        # 패치 크기 (64/8 = 8x8 = 64 패치)
    channels: int = 3     # RGB
    actions: int = 8      # 행동 토큰 수 (지난 M 번의 결정에서 실행된 키)
    time_encoding: str = "emb"   # emb (학습된 시간 임베딩) | rope (시간 축 RoPE)
    rope_frac: float = 0.5       # rope: 머리 차원 중 회전할 비율
    rope_base: float = 100.0     # rope: 주파수 밑


def combine_deltas(long: Deltas | None, short: Deltas | None, n_layers: int) -> Deltas | None:
    """레이어별 Δ = Δ_장기 + Δ_단기 (단기는 앞쪽 레이어에만 있다)."""
    if long is None and short is None:
        return None
    out = []
    for i in range(n_layers):
        d = long[i] if long is not None else None
        s = short[i] if short is not None and i < len(short) else None
        if d is not None and s is not None:
            d = {k: d[k] + s[k] for k in d}
        out.append(d if d is not None else s)
    return out


class GameModel(nn.Module):
    def __init__(self, cfg: ModelConfig, vcfg: VisionConfig):
        super().__init__()
        self.cfg, self.vcfg = cfg, vcfg
        d = cfg.d_model
        self.grid = SCREEN // vcfg.patch
        self.n_patches = self.grid * self.grid
        self.patch_dim = vcfg.channels * vcfg.patch * vcfg.patch
        self.n_frame_tokens = vcfg.frames * self.n_patches
        self.n_action_tokens = vcfg.actions
        self.readout_idx = self.n_frame_tokens + self.n_action_tokens
        self.seq_len = self.readout_idx + 2              # + 읽기 토큰 + 연습 토큰
        assert vcfg.time_encoding in ("emb", "rope"), vcfg.time_encoding

        self.patch_embed = nn.Linear(self.patch_dim, d)
        self.pos_emb = nn.Parameter(torch.zeros(self.n_patches, d))   # 패치 위치 (프레임 공통)
        n_time = max(vcfg.frames, vcfg.actions + 1)
        self.time_emb = nn.Embedding(n_time, d) if vcfg.time_encoding == "emb" else None
        self.readout_emb = nn.Parameter(torch.zeros(1, d))
        self.phase_emb = nn.Embedding(2, d)              # 0 실전, 1 연습
        self.action_emb = nn.Embedding(N_ACTIONS + 1, d)  # 행동 토큰: 실행된 키 (N_ACTIONS = 모름)
        # 토큰별 시간값 (몇 결정 전): 프레임 K-1..0, 행동 M..1, 읽기·연습 0
        frame_t = torch.arange(vcfg.frames - 1, -1, -1).repeat_interleave(self.n_patches)
        action_t = torch.arange(vcfg.actions, 0, -1)
        self.register_buffer("token_time", torch.cat([frame_t, action_t, torch.zeros(2, dtype=torch.long)]),
                             persistent=False)
        if vcfg.time_encoding == "rope":
            n_freq = max(1, int(cfg.head_dim * vcfg.rope_frac) // 2)
            inv = vcfg.rope_base ** (-torch.arange(n_freq).float() / n_freq)
            ang = self.token_time.float()[:, None] * inv[None]            # (S, F)
            self.register_buffer("rope_cos", ang.cos(), persistent=False)
            self.register_buffer("rope_sin", ang.sin(), persistent=False)
        self.next_action_emb = nn.Embedding(N_ACTIONS, d)  # 다음 프레임 예측의 행동 조건 (따로 둠)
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
        mem = (cfg.memory_lr, cfg.memory_betas, cfg.memory_eps, cfg.memory_weight_decay)
        self.memory_optimizer = MemoryAdam(*mem) if cfg.use_memory else None        # 장기
        self.short_memory_optimizer = MemoryAdam(*mem) if cfg.use_memory else None  # 단기
        self.memory_scaler = MemoryGradScaler()
        self.short_memory_scaler = MemoryGradScaler()

    # ------------------------------------------------------------------ 입력/출력 변환
    def patchify(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, K, C, 64, 64) → (B, K, P, C*p*p)"""
        B, K, C, H, W = frames.shape
        p, g = self.vcfg.patch, self.grid
        x = frames.reshape(B, K, C, g, p, g, p).permute(0, 1, 3, 5, 2, 4, 6)
        return x.reshape(B, K, g * g, C * p * p)

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        """(B, P, C*p*p) → (B, C, 64, 64)"""
        B = patches.shape[0]
        p, g, C = self.vcfg.patch, self.grid, self.vcfg.channels
        x = patches.view(B, g, g, C, p, p).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, C, g * p, g * p)

    @property
    def rope(self):
        return (self.rope_cos, self.rope_sin) if self.vcfg.time_encoding == "rope" else None

    def embed(self, frames: torch.Tensor, actions: torch.Tensor, practice: torch.Tensor) -> torch.Tensor:
        """frames (B, K, 3, 64, 64), actions (B, M) 오래된 것부터, practice (B,) bool → 토큰 (B, K*P+M+2, d)"""
        B, K = frames.shape[:2]
        x = self.patch_embed(self.patchify(frames)) + self.pos_emb      # (B, K, P, d)
        x = x.reshape(B, K * self.n_patches, -1)
        a = self.action_emb(actions).to(x.dtype)                         # (B, M, d)
        extra = torch.stack([self.readout_emb[0].expand(B, -1), self.phase_emb(practice.long())], 1)
        x = torch.cat([x, a, extra.to(x.dtype)], dim=1)
        if self.time_emb is not None:                                    # 읽기·연습 토큰에는 시간 없음
            t = self.time_emb(self.token_time[:self.readout_idx]).to(x.dtype)
            x = x + F.pad(t, (0, 0, 0, 2))
        return x

    def _outputs(self, x: torch.Tensor):
        """마지막 블록 출력 → (logits, value, patch_h).  patch_h: 최근 프레임 패치의 최종 표현 (B, P, d)."""
        x = self.norm(x)
        readout = x[:, self.readout_idx]
        patch_h = x[:, self.n_frame_tokens - self.n_patches:self.n_frame_tokens]
        return self.policy_head(readout).float(), self.value_head(readout).float().squeeze(-1), patch_h

    # ------------------------------------------------------------------ 순전파
    def forward(self, frames: torch.Tensor, actions: torch.Tensor, practice: torch.Tensor,
                deltas: Deltas | None = None, return_attn0: bool = False):
        """반환: logits (B, 6), value (B,), patch_h (B, P, d)
        [, attn0 (B, S, d): 1번 레이어 어텐션 직후 토큰 (분리됨, 기억 기록 입력)].
        deltas: 레이어별 기억 Δ (combine_deltas 결과) 또는 None (기본값 W0)."""
        x = self.embed(frames, actions, practice)
        attn0 = None
        rope = self.rope
        for i, block in enumerate(self.blocks):
            delta = deltas[i] if deltas is not None else None
            if i == 0 and return_attn0:
                x = x + block.attn(block.attn_norm(x), rope)
                attn0 = x.detach()
                x = x + block.ffn(block.ffn_norm(x), delta)
            else:
                x = block(x, delta, rope)
        out = self._outputs(x)
        return out + (attn0,) if return_attn0 else out

    def predict_next(self, patch_h: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """최근 프레임 패치 표현 + 실행한 키 → 다음 프레임 (B, 3, 64, 64), [0, 1]."""
        h = patch_h + self.next_action_emb(action)[:, None, :].to(patch_h.dtype)
        h = self.image_head2(F.silu(self.image_head1(h)))
        return torch.sigmoid(self.unpatchify(h.float()))

    # ------------------------------------------------------------------ 기억 신경망
    def memory_shapes(self, n_layers: int | None = None) -> list[dict]:
        return [b.ffn.memory.shapes() for b in self.blocks[:n_layers or len(self.blocks)]]

    def init_memory_state(self, batch_size: int, device=None, n_layers: int | None = None) -> MemoryState:
        """기억 상태 (Δ=0).  n_layers 가 주어지면 앞쪽 그 개수 레이어만 (단기 기억)."""
        assert self.cfg.use_memory, "use_memory=False 인 모델(비교 모델)입니다."
        device = device or self.pos_emb.device
        return MemoryState.zeros(self.memory_shapes(n_layers), batch_size, device)

    def memory_loss(self, attn0: torch.Tensor, deltas: Deltas, n_blocks: int, executed: torch.Tensor,
                    target: torch.Tensor, action_w: torch.Tensor, frame_coef: float = 1.0) -> torch.Tensor:
        """기억 기록 로스 (샘플별, (B,)).  attn0 에서 시작해 앞쪽 n_blocks 개 블록(라우팅 전문가 포함)을 가동하고
        최종 norm → 정책 헤드(다음 행동 CE) + 이미지 헤드(다음 프레임 MSE).  메인 파라미터는 호출자가 고정한다."""
        x = attn0
        for i in range(n_blocks):
            blk = self.blocks[i]
            if i > 0:
                x = x + blk.attn(blk.attn_norm(x), self.rope)
            x = x + blk.ffn(blk.ffn_norm(x), deltas[i])
        logits, _, patch_h = self._outputs(x)
        pred = self.predict_next(patch_h, executed)
        mse = (pred - target.float()).pow(2).flatten(1).mean(1)
        ce = F.cross_entropy(logits, executed, reduction="none")
        return frame_coef * mse + action_w * ce

    def _scaler(self, which: MemoryGradScaler, device_type: str):
        return which if fp16_autocast_active(device_type) else None

    def write_short(self, short: MemoryState, long: MemoryState | None, attn0: torch.Tensor, executed: torch.Tensor,
                    target: torch.Tensor, action_w: torch.Tensor, valid: torch.Tensor, frame_coef: float = 1.0,
                    steps: int | None = None) -> torch.Tensor:
        """단기 기록: 환경마다 방금 전이 1 개 (attn0 (B, S, d), executed (B,), target (B, 3, 64, 64)).
        앞쪽 len(short.deltas) 개 레이어만 가동하고 Δ_단기 만 갱신한다.  valid (B,) 가 False 인 행은 그대로."""
        n = len(short.deltas)
        long_d = [{k: v.detach() for k, v in layer.items()} for layer in long.deltas[:n]] if long is not None else None
        w = valid.float()

        def loss_fn(sd):
            per = self.memory_loss(attn0, combine_deltas(long_d, sd, n), n, executed, target, action_w, frame_coef)
            return per * w

        scaler = self._scaler(self.short_memory_scaler, attn0.device.type)
        return update_memory(short, loss_fn, self.short_memory_optimizer, scaler,
                             steps or self.cfg.memory_steps_per_write, active=valid)

    def write_long(self, long: MemoryState, short_deltas: Deltas | None, attn0: torch.Tensor, executed: torch.Tensor,
                   target: torch.Tensor, action_w: torch.Tensor, valid: torch.Tensor, frame_coef: float = 1.0,
                   steps: int | None = None) -> torch.Tensor:
        """장기 기록: 환경마다 W 개 전이.  attn0 (B, W, S, d), executed (B, W), target (B, W, 3, 64, 64),
        action_w (B, W), valid (B, W) bool (현재 세션의 전이만 True),
        short_deltas: 각 전이 당시의 Δ_단기 (레이어별 (B, W, out, in), 고정) 또는 None.
        모델 전체를 가동하고 Δ_장기 만 갱신한다.  반환: 환경별 로스 (B,)."""
        B, W = executed.shape
        L = len(self.blocks)
        flat = lambda t: t.reshape(B * W, *t.shape[2:])
        short_f = [{k: flat(v).detach() for k, v in layer.items()} for layer in short_deltas] if short_deltas else None
        weight = valid.float()
        denom = weight.sum(1).clamp(min=1)
        x, exe, tgt, aw = flat(attn0), flat(executed), flat(target), flat(action_w)

        def loss_fn(ld):
            ld = [{k: v.repeat_interleave(W, 0) for k, v in layer.items()} for layer in ld]
            per = self.memory_loss(x, combine_deltas(ld, short_f, L), L, exe, tgt, aw, frame_coef).view(B, W)
            return (per * weight).sum(1) / denom

        scaler = self._scaler(self.memory_scaler, attn0.device.type)
        return update_memory(long, loss_fn, self.memory_optimizer, scaler,
                             steps or self.cfg.memory_steps_per_write, active=valid.any(1))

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
