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
    """한 세션(배치)의 기억 상태: 레이어별 Δ 와 기억 전용 Adam 상태.  모두 fp32, 배치 차원 B 를 가진다."""

    deltas: list[dict[str, torch.Tensor]]
    exp_avg: list[dict[str, torch.Tensor]]
    exp_avg_sq: list[dict[str, torch.Tensor]]
    step: int = 0
    write_losses: list[float] = field(default_factory=list)

    @classmethod
    def zeros(cls, shapes: list[dict[str, tuple[int, int]]], batch_size: int, device) -> "MemoryState":
        def make():
            return [{k: torch.zeros(batch_size, *s, device=device) for k, s in layer.items()} for layer in shapes]

        return cls(deltas=make(), exp_avg=make(), exp_avg_sq=make())

    @property
    def batch_size(self) -> int:
        return next(iter(self.deltas[0].values())).shape[0]

    def reset(self) -> None:
        """새 세션: 기본값(Δ=0)과 빈 옵티마이저 상태로 초기화."""
        for group in (self.deltas, self.exp_avg, self.exp_avg_sq):
            for layer in group:
                for t in layer.values():
                    t.zero_()
        self.step = 0
        self.write_losses.clear()

    def tensors(self) -> list[torch.Tensor]:
        return [layer[k] for layer in self.deltas for k in MEMORY_KEYS]


class MemoryAdam:
    """기억 전용 Adam.  원소별 연산이라 배치(시퀀스)마다 독립적으로 동작한다."""

    def __init__(self, lr: float, betas: tuple[float, float], eps: float, weight_decay: float = 0.0):
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay

    @torch.no_grad()
    def step(self, state: MemoryState, grads: list[torch.Tensor]) -> None:
        state.step += 1
        b1, b2 = self.betas
        bc1 = 1 - b1 ** state.step
        bc2 = 1 - b2 ** state.step
        it = iter(grads)
        for d_l, m_l, v_l in zip(state.deltas, state.exp_avg, state.exp_avg_sq):
            for k in MEMORY_KEYS:
                g = next(it).float()
                d, m, v = d_l[k], m_l[k], v_l[k]
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                if self.weight_decay:
                    d.mul_(1 - self.lr * self.weight_decay)
                denom = (v / bc2).sqrt_().add_(self.eps)
                d.addcdiv_(m, denom, value=-self.lr / bc1)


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
