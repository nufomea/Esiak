"""기억 신경망 (Test-Time Training memory).

개념
----
* 각 레이어 MoE 의 공유 전문가(항상 활성) 자리에 들어가는 SwiGLU 이다.  구조는 일반 FFN 과 같다.
* 가중치 = **학습되는 초기값 W0** (메인 파라미터) + **시퀀스별 변화량 Δ** (MemoryState).
  - 세션(시퀀스)이 시작되면 Δ = 0, 즉 모든 시퀀스가 같은 기본값 W0 에서 출발한다.
  - 배치 안의 시퀀스마다 Δ 를 따로 가지므로 컨텍스트가 다르면 기억도 달라진다.
* 기록(write): 1번 레이어 어텐션을 거친 토큰 → 기억_1 → ... → 기억_L (각 레이어의 FFN 앞 RMSNorm 과
  잔차 연결을 공유) → 최종 norm → lm_head 로 이루어진 "작은 기억 모델" 로 다음 토큰 예측(NTP) 을 하고,
  그 로스로 Δ 만 별도의 Adam(MemoryAdam) 으로 갱신한다.  메인 파라미터는 기록 중 고정된다.
  청크 단위로 순서대로 갱신하므로 Δ 가 RNN 의 은닉 상태처럼 동작한다.
* 읽기(read): 메인 모델의 forward 에서 기억은 W0 + Δ.detach() 로 쓰인다.  Δ 로는 기울기가 흐르지 않고
  (프리즈), W0 에는 1차 근사(FOMAML) 기울기가 흘러 "좋은 기본값" 이 학습된다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

MEMORY_KEYS = ("w1", "w3", "w2")


class MemoryNet(nn.Module):
    """SwiGLU 기억 신경망.  forward(x, delta) 에서 delta 가 주어지면 시퀀스별 가중치 W0 + Δ 를 쓴다."""

    def __init__(self, dim: int, hidden: int, n_layers: int):
        super().__init__()
        self.dim, self.hidden = dim, hidden
        self.w1 = nn.Parameter(torch.empty(hidden, dim))  # gate
        self.w3 = nn.Parameter(torch.empty(hidden, dim))  # up
        self.w2 = nn.Parameter(torch.empty(dim, hidden))  # down
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w3, std=0.02)
        nn.init.normal_(self.w2, std=0.02 / math.sqrt(2 * n_layers))

    def shapes(self) -> dict[str, tuple[int, int]]:
        return {k: tuple(getattr(self, k).shape) for k in MEMORY_KEYS}

    def forward(
        self, x: torch.Tensor, delta: dict[str, torch.Tensor] | None = None, detach_base: bool = False
    ) -> torch.Tensor:
        base = {k: getattr(self, k) for k in MEMORY_KEYS}
        if detach_base:
            base = {k: v.detach() for k, v in base.items()}
        if delta is None:
            return F.linear(F.silu(F.linear(x, base["w1"])) * F.linear(x, base["w3"]), base["w2"])
        # x: (B, T, D), delta[k]: (B, out, in)
        w = {k: base[k] + delta[k] for k in MEMORY_KEYS}
        h = F.silu(torch.einsum("btd,bhd->bth", x, w["w1"])) * torch.einsum("btd,bhd->bth", x, w["w3"])
        return torch.einsum("bth,bdh->btd", h, w["w2"])


@dataclass
class MemoryState:
    """한 배치의 기억 상태: 레이어별 Δ 와 기억 전용 Adam 상태.  모두 fp32, 배치 차원 B 를 가진다.
    배치의 각 행(시퀀스 / 게임 환경)은 독립된 기억이며 Adam 스텝 수도 행마다 따로 센다."""

    deltas: list[dict[str, torch.Tensor]]
    exp_avg: list[dict[str, torch.Tensor]]
    exp_avg_sq: list[dict[str, torch.Tensor]]
    steps: torch.Tensor  # (B,) 행별 Adam 스텝 수
    write_losses: list[float] = field(default_factory=list)

    @classmethod
    def zeros(cls, shapes: list[dict[str, tuple[int, int]]], batch_size: int, device) -> "MemoryState":
        def make():
            return [{k: torch.zeros(batch_size, *s, device=device) for k, s in layer.items()} for layer in shapes]

        return cls(deltas=make(), exp_avg=make(), exp_avg_sq=make(),
                   steps=torch.zeros(batch_size, device=device))

    @property
    def batch_size(self) -> int:
        return next(iter(self.deltas[0].values())).shape[0]

    @property
    def step(self) -> int:
        """가장 많이 갱신된 행의 스텝 수 (모든 행이 함께 갱신되는 언어 모델에서는 곧 공통 스텝 수)."""
        return int(self.steps.max().item()) if self.steps.numel() else 0

    def reset(self) -> None:
        """새 세션: 기본값(Δ=0)과 빈 옵티마이저 상태로 초기화."""
        for group in (self.deltas, self.exp_avg, self.exp_avg_sq):
            for layer in group:
                for t in layer.values():
                    t.zero_()
        self.steps.zero_()
        self.write_losses.clear()

    @torch.no_grad()
    def reset_rows(self, mask: torch.Tensor) -> None:
        """mask (B,) bool 인 행만 새 세션으로 초기화 (예: 세션이 끝난 게임 환경)."""
        if not bool(mask.any()):
            return
        mask = mask.to(self.steps.device)
        for group in (self.deltas, self.exp_avg, self.exp_avg_sq):
            for layer in group:
                for t in layer.values():
                    t[mask] = 0
        self.steps[mask] = 0

    def tensors(self) -> list[torch.Tensor]:
        return [layer[k] for layer in self.deltas for k in MEMORY_KEYS]


class MemoryAdam:
    """기억 전용 Adam.  원소별 연산이라 배치의 행마다 독립적으로 동작한다."""

    def __init__(self, lr: float, betas: tuple[float, float], eps: float, weight_decay: float = 0.0):
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay

    @torch.no_grad()
    def step(self, state: MemoryState, grads: list[torch.Tensor], active: torch.Tensor | None = None) -> None:
        """active (B,) bool 이 주어지면 그 행만 갱신한다 (나머지 행은 Δ·Adam 상태·스텝 수 그대로)."""
        if active is None:
            active = torch.ones_like(state.steps, dtype=torch.bool)
        active = active.to(state.steps.device)
        if not bool(active.any()):
            return
        state.steps += active.float()
        b1, b2 = self.betas
        t = state.steps.clamp(min=1).view(-1, 1, 1)
        bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
        keep = active.view(-1, 1, 1)
        it = iter(grads)
        for d_l, m_l, v_l in zip(state.deltas, state.exp_avg, state.exp_avg_sq):
            for k in MEMORY_KEYS:
                g = next(it).float()
                d, m, v = d_l[k], m_l[k], v_l[k]
                m_new = m * b1 + g * (1 - b1)
                v_new = v * b2 + g * g * (1 - b2)
                d_new = d * (1 - self.lr * self.weight_decay) if self.weight_decay else d
                d_new = d_new - self.lr * (m_new / bc1) / ((v_new / bc2).sqrt() + self.eps)
                m.copy_(torch.where(keep, m_new, m))
                v.copy_(torch.where(keep, v_new, v))
                d.copy_(torch.where(keep, d_new, d))


def write_memory(blocks, state: MemoryState, x: torch.Tensor, loss_fn, optimizer: MemoryAdam,
                 scaler: "MemoryGradScaler | None", steps: int = 1, active: torch.Tensor | None = None) -> torch.Tensor:
    """기억 기록 공용 루틴 (언어 모델·게임 모델 공통).

    x: (B, T, D) 1번 레이어 어텐션을 거친 입력 (메인 파라미터와 분리됨).
    작은 기억 모델 = [RMSNorm_l → 기억_l → 잔차] x L 를 통과시킨 h 에 대해 loss_fn(h) -> (B,) 행별 로스를 구하고,
    Δ 만 기억 전용 Adam 으로 갱신한다.  메인 파라미터(정규화·출력층 포함)는 모두 고정.
    fp16 autocast 이면 scaler 로 동적 로스 스케일링을 하고, 넘침이 생기면 그 갱신을 건너뛴다.
    반환: 마지막 갱신 직전의 행별 로스 (B,).
    """
    per_sample = None
    for _ in range(steps):
        leaves = [t.detach().requires_grad_(True) for t in state.tensors()]
        it = iter(leaves)
        deltas = [{k: next(it) for k in MEMORY_KEYS} for _ in blocks]
        with torch.enable_grad():
            h = x
            for block, d in zip(blocks, deltas):
                h = h + block.ffn.memory(block.ffn_norm(h, detach_weight=True), d, detach_base=True).to(h.dtype)
            per_sample = loss_fn(h)
            # 합의 기울기 = 행별 로스의 기울기 (각 Δ 는 자기 행에만 영향)
            total = per_sample.sum()
            if scaler is not None:
                total = total * scaler.scale
            grads = torch.autograd.grad(total, leaves)
        if scaler is not None:
            grads = [g.float() / scaler.scale for g in grads]
            finite = bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())
            scaler.update(finite)
            if not finite:
                continue  # 넘침(overflow): 이번 갱신은 건너뛰고 더 작은 scale 로 다음 스텝
        optimizer.step(state, list(grads), active)
    per_sample = per_sample.detach()
    state.write_losses.append(per_sample.mean().item())
    return per_sample


def fp16_autocast_active(device_type: str) -> bool:
    """현재 device_type 에서 float16 autocast 가 켜져 있는지."""
    try:
        return torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) == torch.float16
    except (TypeError, AttributeError):  # 구버전 PyTorch
        return device_type == "cuda" and torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == torch.float16


class MemoryGradScaler:
    """fp16 에서 기억 기록 기울기가 0 으로 사라지지(underflow) 않도록 하는 동적 로스 스케일러.

    로스에 scale 을 곱해 미분하고 기울기를 다시 나눈다.  inf/nan 이 나오면 그 갱신을 건너뛰고 scale 을 절반으로,
    growth_interval 번 연속 정상이면 2 배로 키운다 (torch.amp.GradScaler 와 같은 규칙).
    """

    def __init__(self, init_scale: float = 2.0 ** 16, growth_interval: int = 200):
        self.scale = init_scale
        self.growth_interval = growth_interval
        self._good = 0
        self.skipped = 0

    def update(self, finite: bool) -> None:
        if finite:
            self._good += 1
            if self._good >= self.growth_interval:
                self.scale = min(self.scale * 2.0, 2.0 ** 24)
                self._good = 0
        else:
            self.scale = max(self.scale * 0.5, 1.0)
            self._good = 0
            self.skipped += 1
