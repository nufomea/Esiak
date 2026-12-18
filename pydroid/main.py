"""Esiak 단일 실행 파일 (Pydroid 3 등 휴대폰 파이썬용) — 기억 신경망 게임 강화학습.

자동 생성 파일입니다. 직접 고치지 말고 저장소에서 `python scripts/build_single.py` 로 다시 만드세요.

준비 (Pydroid 3): 메뉴 → Pip 에서 torch, numpy, pillow 설치.
실행: 이 파일을 열고 실행 버튼 → 명령어 입력 (help 로 목록).
  train memory 1        기억 모델 1시간 학습 (정지 버튼을 누르면 저장 후 멈춤)
  train baseline 1      비교 모델(기억 없음) 학습
  status                학습 기록 요약
  eval memory 100       평가 (메인 고정, 기억만 갱신)
  video memory fps=2    한 세션 플레이 영상 (GIF)
체크포인트·결과는 이 파일 옆 esiak_runs/ 폴더에 저장됩니다.
Kaggle 에서 학습한 rl/memory/ckpt.pt 를 esiak_runs/memory/ 에 복사하면 이어서 쓸 수 있습니다.
"""
from __future__ import annotations


# ====================================================================================================
# esiak/config.py
# ====================================================================================================
"""모델 설정 (게임 모델의 트랜스포머 블록: 어텐션 + Zero Expert MoE + 기억 신경망)."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    norm_eps: float = 1e-6
    dropout: float = 0.0

    # ---- MoE (MoE++ 스타일 zero expert + aux-loss-free bias balancing) ----
    n_experts: int = 4            # 실제(연산하는) 라우팅 전문가 수
    n_zero_experts: int = 2       # 출력이 0인 zero expert 슬롯 수 (>= top_k 이면 실제 전문가 0개 선택 가능)
    top_k: int = 2                # 토큰당 선택하는 슬롯 수 (실제 + zero)
    n_shared_experts: int = 1     # 항상 활성화되는 공유 전문가 수 (use_memory=True 이면 무시: 기억 신경망이 공유 전문가)
    expert_hidden: int = 256      # 각 전문가 SwiGLU 은닉 차원
    # zero expert 목표 선택 비율 (top_k 슬롯 중 zero 로 가는 비율). None 이면 zero bias 고정(라우터가 자유롭게 학습).
    # 0.25, top_k=2 -> 토큰당 평균 실제 전문가 1.5개
    target_zero_ratio: float | None = 0.25
    bias_update_rate: float = 1e-3       # 실제 전문가 균형 bias 갱신 속도 (gamma)
    zero_bias_update_rate: float = 1e-3  # zero expert bias 갱신 속도

    # ---- 기억 신경망 (TTT): MoE 의 공유 전문가 자리에 들어가는 SwiGLU, 플레이 중에도 학습 ----
    use_memory: bool = True              # False: 같은 크기의 일반 SwiGLU 공유 전문가 (비교 모델)
    memory_hidden: int = 256             # 기억 신경망 SwiGLU 은닉 차원
    memory_steps_per_write: int = 1      # 기록 한 번당 Adam 갱신 횟수
    memory_lr: float = 1e-3              # 기억 전용 Adam 학습률
    memory_betas: tuple[float, float] = (0.9, 0.999)
    memory_eps: float = 1e-8
    memory_weight_decay: float = 0.0     # >0 이면 갱신마다 Δ 를 초기값 쪽으로 감쇠 (망각)

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


# ====================================================================================================
# esiak/utils.py
# ====================================================================================================
"""공용 유틸."""

import os


def ensure_dir(path: str) -> str:
    """디렉터리를 만든다. path(또는 상위 경로)가 아직 대상이 없는 심볼릭 링크여도(예: Google Drive 링크)
    링크가 가리키는 실제 경로를 만들어 FileExistsError 가 나지 않게 한다."""
    path = path or "."
    os.makedirs(os.path.realpath(path), exist_ok=True)
    return path


# ====================================================================================================
# esiak/model/layers.py
# ====================================================================================================
"""기본 레이어: RMSNorm, SwiGLU."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, detach_weight: bool = False) -> torch.Tensor:
        w = self.weight.detach() if detach_weight else self.weight
        return rms_norm(x, w, self.eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # 정규화 통계는 fp32 로 계산해 bf16 autocast 에서도 안정적으로 동작하도록 한다.
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (x * weight.float()).to(dtype)


class SwiGLU(nn.Module):
    """FFN(x) = W2( SiLU(W1 x) * W3 x ).  W1/W3 를 분리해 Muon 이 각각 직교화하도록 한다."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)  # gate
        self.w3 = nn.Linear(dim, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, dim, bias=False)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ====================================================================================================
# esiak/model/attention.py
# ====================================================================================================
"""양방향 Multi-Head Attention (PyTorch SDPA).  위치 정보는 게임 모델의 학습된 위치 임베딩이 담당한다."""

import torch
import torch.nn as nn
import torch.nn.functional as F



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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # SDPA 는 GPU/dtype 조건이 맞으면 FlashAttention / memory-efficient 커널을 사용한다.
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.wo(y)


# ====================================================================================================
# esiak/model/memory.py
# ====================================================================================================
"""기억 신경망 (Test-Time Training memory).

개념
----
* 각 레이어 MoE 의 공유 전문가(항상 활성) 자리에 들어가는 SwiGLU 이다.  구조는 일반 FFN 과 같다.
* 가중치 = **학습되는 초기값 W0** (메인 파라미터) + **환경별 변화량 Δ** (MemoryState).
  - 세션이 시작되면 Δ = 0, 즉 모든 환경이 같은 기본값 W0 에서 출발한다.
  - 배치의 환경(게임)마다 Δ 를 따로 가지므로 겪은 일이 다르면 기억도 달라진다.
* 기록(write): 1번 레이어 어텐션을 거친 토큰 → 기억_1 → ... → 기억_L (각 레이어의 FFN 앞 RMSNorm 과
  잔차 연결을 공유) → 최종 norm → 출력 헤드로 이루어진 "작은 기억 모델" 로 예측 과제(게임 모델: 다음 화면
  예측) 를 풀고, 그 로스로 Δ 만 별도의 Adam(MemoryAdam) 으로 갱신한다.  메인 파라미터는 기록 중 고정된다.
  플레이하면서 순서대로 갱신하므로 Δ 가 RNN 의 은닉 상태처럼 동작한다.
* 읽기(read): 메인 모델의 forward 에서 기억은 W0 + Δ.detach() 로 쓰인다.  Δ 로는 기울기가 흐르지 않고
  (프리즈), W0 에는 1차 근사(FOMAML) 기울기가 흘러 "좋은 기본값" 이 학습된다.
"""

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
    배치의 각 행(게임 환경)은 독립된 기억이며 Adam 스텝 수도 행마다 따로 센다."""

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
        """가장 많이 갱신된 행의 스텝 수."""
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
    """기억 기록 루틴.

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


# ====================================================================================================
# esiak/model/moe.py
# ====================================================================================================
"""MoE++ 스타일 Zero Expert + 보조 로스 없는(aux-loss-free) bias 균형 조정.

구성
----
* 라우팅 슬롯 = 실제 전문가 E 개 + zero expert Z 개.  각 토큰은 top-k 슬롯을 선택한다.
  zero expert 는 출력이 0 이므로(연산 없음), zero 가 뽑힌 수만큼 실제 연산 전문가 수가 줄어든다.
  Z >= k 이면 토큰당 실제 전문가를 0 ~ k 개까지 활성화할 수 있다.
* 공유 전문가(shared expert)는 항상 활성화된다.  use_memory=True 이면 기억 신경망(memory.py)이 그 역할을 한다.
* 점수: sigmoid(router logits).  선택에는 `점수 + bias` 를, 게이트 가중치에는 bias 없는 점수를
  선택된 k 개(zero 포함) 안에서 정규화하여 사용한다 (DeepSeek-V3 방식).
* 균형 조정 (로스 없음, optimizer step 이후 `update_bias()` 호출):
    - 실제 전문가 bias: 평균보다 적게 뽑힌 전문가는 +gamma, 많이 뽑힌 전문가는 -gamma.
      이후 평균을 0 으로 맞춰(centering) 실제 전문가끼리의 상대적 균형만 담당하게 한다.
    - zero bias (모든 zero 슬롯이 공유하는 스칼라): 실제 zero 선택 비율이 target_zero_ratio 보다
      낮으면 +gamma_z, 높으면 -gamma_z.  즉 평균 활성 전문가 수(희소도)를 통계적으로 목표에 맞춘다.
      target_zero_ratio 가 None 이면 zero bias 는 0 으로 고정되고 라우터가 자유롭게 학습한다.
"""

import torch
import torch.distributed as dist
import torch.nn as nn



class ZeroExpertRouter(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.n_zero = cfg.n_zero_experts
        self.top_k = cfg.top_k
        self.n_slots = cfg.n_experts + cfg.n_zero_experts
        assert 1 <= self.top_k <= self.n_slots
        self.target_zero_ratio = cfg.target_zero_ratio
        self.gamma = cfg.bias_update_rate
        self.gamma_zero = cfg.zero_bias_update_rate

        self.gate = nn.Linear(cfg.d_model, self.n_slots, bias=False)

        # 균형 조정용 bias (gradient 없음, state_dict 에 저장됨)
        self.register_buffer("expert_bias", torch.zeros(self.n_experts))
        self.register_buffer("zero_bias", torch.zeros(()))
        # 다음 bias 갱신까지 누적되는 선택 통계 (한 업데이트 구간 전체)
        self.register_buffer("expert_counts", torch.zeros(self.n_experts), persistent=False)
        self.register_buffer("zero_count", torch.zeros(()), persistent=False)
        self.register_buffer("slot_count", torch.zeros(()), persistent=False)
        self.last_stats: dict[str, float] = {}

    def full_bias(self) -> torch.Tensor:
        return torch.cat([self.expert_bias, self.zero_bias.expand(self.n_zero)])

    def forward(self, x: torch.Tensor):
        """x: (N, D) -> (topk_idx (N,k) long, topk_weight (N,k) fp32).  idx >= n_experts 는 zero expert."""
        logits = self.gate(x).float()
        scores = torch.sigmoid(logits)
        with torch.no_grad():
            biased = scores + self.full_bias()
            topk_idx = biased.topk(self.top_k, dim=-1).indices
        topk_scores = scores.gather(-1, topk_idx)
        topk_weight = topk_scores / (topk_scores.sum(-1, keepdim=True) + 1e-9)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(topk_idx.flatten(), minlength=self.n_slots).float()
                self.expert_counts += counts[: self.n_experts]
                self.zero_count += counts[self.n_experts:].sum()
                self.slot_count += topk_idx.numel()
        return topk_idx, topk_weight

    @torch.no_grad()
    def update_bias(self) -> dict[str, float]:
        """optimizer step 직후 호출. 누적된 선택 통계로 bias 를 갱신하고 통계를 초기화한다."""
        counts = torch.cat([self.expert_counts, self.zero_count.view(1), self.slot_count.view(1)])
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts)
        expert_counts, zero_count, slot_count = counts[: self.n_experts], counts[-2], counts[-1]
        if slot_count.item() == 0:
            return {}

        real_total = expert_counts.sum()
        stats: dict[str, float] = {}
        if real_total > 0:
            mean_load = real_total / self.n_experts
            self.expert_bias += self.gamma * torch.sign(mean_load - expert_counts)
            self.expert_bias -= self.expert_bias.mean()
            stats["max_load_ratio"] = (expert_counts.max() / mean_load).item()  # 1.0 이 완벽한 균형
        zero_ratio = (zero_count / slot_count).item()
        if self.target_zero_ratio is not None:
            self.zero_bias += self.gamma_zero * float(
                (self.target_zero_ratio > zero_ratio) - (self.target_zero_ratio < zero_ratio)
            )
        n_tokens = slot_count / self.top_k
        stats["zero_ratio"] = zero_ratio
        stats["active_experts"] = (real_total / n_tokens).item()  # 토큰당 평균 실제 전문가 수
        stats["zero_bias"] = self.zero_bias.item()

        self.expert_counts.zero_()
        self.zero_count.zero_()
        self.slot_count.zero_()
        self.last_stats = stats
        return stats


class MoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_experts = cfg.n_experts
        self.router = ZeroExpertRouter(cfg)
        self.experts = nn.ModuleList(SwiGLU(cfg.d_model, cfg.expert_hidden) for _ in range(cfg.n_experts))
        # 공유 전문가: use_memory 이면 기억 신경망(TTT), 아니면 일반 SwiGLU
        self.memory = MemoryNet(cfg.d_model, cfg.memory_hidden, cfg.n_layers) if cfg.use_memory else None
        self.shared = (
            SwiGLU(cfg.d_model, cfg.expert_hidden * cfg.n_shared_experts)
            if (not cfg.use_memory and cfg.n_shared_experts > 0) else None
        )

    def forward(self, x: torch.Tensor, memory_delta: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        """x: (B, T, D).  memory_delta: 이 레이어 기억의 시퀀스별 Δ (B, ...) 또는 None(기본값 W0)."""
        mem_out = self.memory(x, memory_delta) if self.memory is not None else None
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        topk_idx, topk_weight = self.router(x)

        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            token_idx, slot = torch.where(topk_idx == e)
            if token_idx.numel() == 0:
                continue
            y = expert(x[token_idx]) * topk_weight[token_idx, slot, None]
            out.index_add_(0, token_idx, y.to(out.dtype))
        # topk_idx >= n_experts 인 슬롯(zero expert)은 아무것도 더하지 않는다.

        if self.shared is not None:
            out = out + self.shared(x).to(out.dtype)
        out = out.view(shape)
        if mem_out is not None:
            out = out + mem_out.to(out.dtype)
        return out


# ====================================================================================================
# esiak/model/block.py
# ====================================================================================================
"""Pre-norm 트랜스포머 블록 (RMSNorm -> Attention / MoE -> residual)."""

import torch
import torch.nn as nn



class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = MoE(cfg)

    def forward(self, x: torch.Tensor, memory_delta: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x), memory_delta)
        return x


# ====================================================================================================
# esiak/optim/muon.py
# ====================================================================================================
"""Muon: MomentUm Orthogonalized by Newton-Schulz.

은닉층의 2D 가중치 행렬 전용. 모멘텀(Nesterov) 업데이트를 Newton-Schulz 반복으로 근사 직교화한 뒤 적용한다.
참고: Keller Jordan, "Muon: An optimizer for hidden layers in neural networks" (2024).
"""

import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """G 의 직교 성분(UV^T)을 5차 Newton-Schulz 반복으로 근사한다. bf16 으로 계산."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - mom)
                update = g.lerp(buf, mom) if group["nesterov"] else buf
                if update.ndim > 2:  # conv 등은 2D 로 펼침
                    update = update.view(update.size(0), -1)
                update = zeropower_via_newtonschulz5(update, steps=group["ns_steps"])
                # 직사각 행렬의 업데이트 RMS 를 형태와 무관하게 맞추기 위한 스케일
                scale = max(1.0, p.size(0) / update.size(-1)) ** 0.5
                if wd != 0:
                    p.mul_(1 - lr * wd)
                p.add_(update.view_as(p).to(p.dtype), alpha=-lr * scale)
        return loss


# ====================================================================================================
# esiak/optim/builder.py
# ====================================================================================================
"""Muon + AdamW 파라미터 분배, warmup + cosine 스케줄러."""

import math

import torch
import torch.nn as nn


# 2D 이지만 관례상 AdamW 로 학습하는 파라미터 (이름 일부 일치)
ADAMW_2D_KEYWORDS = ("router.gate", "patch_embed", "pos_emb", "readout_emb", "action_emb", "_head")


def split_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter], list[str], list[str]]:
    """(muon_params, adamw_params, muon_names, adamw_names). 묶인(tied) 파라미터는 한 번만 포함된다."""
    muon, adamw, muon_names, adamw_names = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and not any(k in name for k in ADAMW_2D_KEYWORDS):
            muon.append(p)
            muon_names.append(name)
        else:
            adamw.append(p)
            adamw_names.append(name)
    return muon, adamw, muon_names, adamw_names


class OptimizerBundle:
    """여러 옵티마이저를 하나처럼 다루는 래퍼 (step / zero_grad / state_dict / lr 스케줄)."""

    def __init__(self, optimizers: dict[str, torch.optim.Optimizer]):
        self.optimizers = optimizers
        for opt in optimizers.values():
            for g in opt.param_groups:
                g["initial_lr"] = g["lr"]

    def step(self) -> None:
        for opt in self.optimizers.values():
            opt.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float) -> None:
        for opt in self.optimizers.values():
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * scale

    def lrs(self) -> dict[str, float]:
        return {k: opt.param_groups[0]["lr"] for k, opt in self.optimizers.items()}

    def state_dict(self) -> dict:
        return {k: opt.state_dict() for k, opt in self.optimizers.items()}

    def load_state_dict(self, sd: dict) -> None:
        for k, opt in self.optimizers.items():
            opt.load_state_dict(sd[k])
            for g in opt.param_groups:  # 설정 변경을 반영하도록 initial_lr 은 현재 설정을 유지
                g.setdefault("initial_lr", g["lr"])


def build_optimizer(model: nn.Module, cfg, device_type: str = "cuda") -> OptimizerBundle:
    """cfg: muon_* / adamw_* 필드를 가진 학습 설정 (RLTrainConfig)."""
    muon_params, adamw_params, _, _ = split_params(model)
    muon = Muon(
        muon_params,
        lr=cfg.muon_lr,
        momentum=cfg.muon_momentum,
        ns_steps=cfg.muon_ns_steps,
        weight_decay=cfg.muon_weight_decay,
    )
    adamw = torch.optim.AdamW(
        adamw_params,
        lr=cfg.adamw_lr,
        betas=cfg.adamw_betas,
        eps=cfg.adamw_eps,
        weight_decay=cfg.adamw_weight_decay,
        fused=(device_type == "cuda"),
    )
    return OptimizerBundle({"muon": muon, "adamw": adamw})


def lr_scale(step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float) -> float:
    """선형 warmup 후 cosine 감쇠. peak 대비 배율을 반환한다 (1.0 -> min_lr_ratio)."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


# ====================================================================================================
# esiak/games/base.py
# ====================================================================================================
"""게임 공통 정의.

* 논리 격자 G x G (G=32) 위에서 게임이 진행되고, 한 칸을 2x2 픽셀로 그려 64x64 화면을 만든다.
* 게임은 "정준(canonical)" 좌표에서만 동작한다.  화면 반전·회전, 조작 반전·축 교환은 세션(rules.py)이 씌운다.
* 행동(모델 출력 키): 0 없음, 1 상, 2 하, 3 좌, 4 우, 5 결정 키.
"""

import numpy as np

G = 32          # 논리 격자 크기
CELL = 2        # 한 칸의 픽셀 크기
SCREEN = G * CELL  # 64

# 화면 요소의 역할 (팔레트 인덱스)
BG, PLAYER, HAZARD, GOAL, WALL = range(5)
N_ROLES = 5

# 행동 키
NOOP, UP, DOWN, LEFT, RIGHT, DECIDE = range(6)
N_ACTIONS = 6
KEY_NAMES = ["없음", "상", "하", "좌", "우", "결정"]
# 방향 키 → (dy, dx)
KEY_VEC = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
VEC_KEY = {v: k for k, v in KEY_VEC.items()}

# 게임 이벤트: 클리어 / 실패 / 중간 목표 달성(득점·먹이·코인)
CLEAR, FAIL, POINT = "clear", "fail", "point"


class Game:
    """정준 좌표의 게임.  move 는 (dy, dx) 또는 None, decide 는 결정 키(게임별 기능)."""

    name = "base"
    FEATURES: tuple[str, ...] = ()  # 세션마다 무작위로 켜지는 추가 기능
    GOALS: tuple[int, ...] = (1,)   # 커리큘럼 단계별 클리어 조건 (마지막이 원래 조건)

    def __init__(self, rng: np.random.Generator, features: dict[str, bool] | None = None, goal_level: int = -1):
        self.rng = rng
        self.goal = self.GOALS[min(goal_level, len(self.GOALS) - 1)]  # 클리어에 필요한 득점·먹이·코인 수
        self.features = {f: False for f in self.FEATURES}
        if features:
            self.features.update(features)
        self.reset()

    def reset(self) -> None:
        raise NotImplementedError

    def step(self, move: tuple[int, int] | None, decide: bool) -> str | None:
        """한 프레임 진행. 반환: CLEAR / FAIL / POINT(중간 목표) / None."""
        raise NotImplementedError

    @property
    def progress(self) -> int:
        """지금까지 달성한 득점·먹이·코인 수."""
        raise NotImplementedError

    def roles(self) -> np.ndarray:
        """(G, G) uint8 역할 지도."""
        raise NotImplementedError

    def demo_action(self) -> tuple[int, int] | None:
        """교과서(미리 코딩된) 플레이의 이동. 결정 키는 쓰지 않는다 (반투명 구간에서 결정 키 = 스킵)."""
        raise NotImplementedError


def blank(fill: int = BG) -> np.ndarray:
    return np.full((G, G), fill, dtype=np.uint8)


def border(grid: np.ndarray) -> np.ndarray:
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = WALL
    return grid


# ====================================================================================================
# esiak/games/pong.py
# ====================================================================================================
"""퐁: 오른쪽 패들(플레이어) vs 왼쪽 패들(스크립트 상대).

* 공을 상대 뒤로 보내면 1점, goal 점(기본 3)이면 클리어.  공을 놓치면 실패.
* 패들 가장자리로 받으면 공이 비스듬히(vy=±1) 튄다.  상대는 3 프레임에 1 칸만 움직여 비스듬한 공을 놓친다.
* 기능 (세션마다 무작위):
    horizontal — 좌/우 키로 패들이 앞뒤(x)로도 움직인다 (오른쪽 절반 안에서).
    dash       — 결정 키: 패들이 공 쪽으로 3 칸 순간 이동 (재사용 대기 8 프레임).
"""

import numpy as np


PADDLE_H = 6
PLAYER_X = G - 3
OPP_X = 2
MIN_PLAYER_X = G // 2 + 2
OPP_PERIOD = 3
DASH_DIST, DASH_COOLDOWN = 3, 8


class Pong(Game):
    name = "pong"
    FEATURES = ("horizontal", "dash")
    GOALS = (1, 2, 3)

    def reset(self) -> None:
        self.score = 0
        self.player_y = G // 2 - PADDLE_H // 2
        self.player_x = PLAYER_X
        self.opp_y = G // 2 - PADDLE_H // 2
        self.t = 0
        self.dash_cd = 0
        self._serve()

    def _serve(self) -> None:
        self.by, self.bx = int(self.rng.integers(G // 2 - 6, G // 2 + 6)), G // 2
        self.vx = 1  # 항상 플레이어 쪽으로 서브
        self.vy = int(self.rng.choice([-1, 0, 1]))

    @staticmethod
    def _clamp_paddle(y: int) -> int:
        return int(np.clip(y, 1, G - 1 - PADDLE_H))

    def step(self, move, decide):
        self.t += 1
        self.dash_cd = max(0, self.dash_cd - 1)
        if move is not None:
            dy, dx = move
            self.player_y = self._clamp_paddle(self.player_y + dy)
            if self.features["horizontal"]:
                self.player_x = int(np.clip(self.player_x + dx, MIN_PLAYER_X, PLAYER_X))
        if decide and self.features["dash"] and self.dash_cd == 0:
            center = self.player_y + PADDLE_H // 2
            self.player_y = self._clamp_paddle(self.player_y + int(np.sign(self.by - center)) * DASH_DIST)
            self.dash_cd = DASH_COOLDOWN

        # 상대: 공을 느리게 따라간다
        if self.t % OPP_PERIOD == 0:
            center = self.opp_y + PADDLE_H // 2
            self.opp_y = self._clamp_paddle(self.opp_y + int(np.sign(self.by - center)))

        # 공 이동 (벽 반사)
        ny = self.by + self.vy
        if ny <= 0 or ny >= G - 1:
            self.vy = -self.vy
            ny = self.by + self.vy
        nx = self.bx + self.vx
        # 패들 충돌
        if self.vx > 0 and nx == self.player_x and self.player_y <= ny < self.player_y + PADDLE_H:
            self.vx = -1
            self.vy = self._deflect(ny - self.player_y)
            nx = self.bx + self.vx
        elif self.vx < 0 and nx == OPP_X and self.opp_y <= ny < self.opp_y + PADDLE_H:
            self.vx = 1
            self.vy = int(self.rng.choice([-1, 0, 1]))  # 상대의 리턴 각도는 무작위 (반복 랠리 방지)
            nx = self.bx + self.vx
        self.by, self.bx = int(np.clip(ny, 1, G - 2)), nx

        if self.bx <= 0:
            self.score += 1
            if self.score >= self.goal:
                return CLEAR
            self._serve()
            return POINT
        elif self.bx >= G - 1:
            return FAIL
        return None

    @staticmethod
    def _deflect(offset: int) -> int:
        if offset <= 1:
            return -1
        if offset >= PADDLE_H - 2:
            return 1
        return 0

    @property
    def progress(self) -> int:
        return self.score

    def roles(self):
        g = blank()
        g[0, :] = g[-1, :] = WALL
        g[self.player_y:self.player_y + PADDLE_H, self.player_x] = PLAYER
        g[self.opp_y:self.opp_y + PADDLE_H, OPP_X] = HAZARD
        g[self.by, self.bx] = GOAL
        return g

    # ---------------------------------------------------------------- 교과서 플레이
    def _intercept_y(self) -> int:
        """공이 플레이어 x 에 도달할 때의 y (벽 반사 포함)."""
        y, x, vy = self.by, self.bx, self.vy
        while x < self.player_x:
            ny = y + vy
            if ny <= 0 or ny >= G - 1:
                vy = -vy
                ny = y + vy
            y, x = ny, x + 1
        return y

    def demo_action(self):
        if self.vx > 0:
            target = self._intercept_y()
            # 상대 패들 반대쪽으로 꺾이도록 가장자리로 받는다
            opp_center = self.opp_y + PADDLE_H // 2
            offset = PADDLE_H - 1 if opp_center < G // 2 else 0
            desired = self._clamp_paddle(target - offset)
        else:
            desired = self._clamp_paddle(G // 2 - PADDLE_H // 2)
        if desired < self.player_y:
            return (-1, 0)
        if desired > self.player_y:
            return (1, 0)
        return None


# ====================================================================================================
# esiak/games/snake.py
# ====================================================================================================
"""스네이크: 먹이 goal 개(기본 5)를 먹으면 클리어, 벽이나 몸에 부딪히면 실패.

* 머리 = PLAYER, 몸통 = HAZARD, 먹이 = GOAL, 벽 = WALL.
* 반대 방향 키는 무시된다.  키를 누르지 않으면 현재 방향으로 계속 간다.
* 기능 (세션마다 무작위):
    wait — 결정 키: 이번 프레임은 움직이지 않고 멈춘다 (재사용 대기 3 프레임).
"""

from collections import deque

import numpy as np


START_LEN = 3
WAIT_COOLDOWN = 3
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Snake(Game):
    name = "snake"
    FEATURES = ("wait",)
    GOALS = (1, 3, 5)

    def reset(self) -> None:
        cy, cx = G // 2, G // 2
        self.body = deque([(cy, cx - i) for i in range(START_LEN)])  # 0 번이 머리
        self.dir = (0, 1)
        self.eaten = 0
        self.wait_cd = 0
        self._place_food()

    def _place_food(self) -> None:
        occupied = set(self.body)
        while True:
            p = (int(self.rng.integers(1, G - 1)), int(self.rng.integers(1, G - 1)))
            if p not in occupied:
                self.food = p
                return

    def step(self, move, decide):
        self.wait_cd = max(0, self.wait_cd - 1)
        if move is not None and (move[0] != -self.dir[0] or move[1] != -self.dir[1]):
            self.dir = move
        if decide and self.features["wait"] and self.wait_cd == 0:
            self.wait_cd = WAIT_COOLDOWN
            return None
        hy, hx = self.body[0]
        head = (hy + self.dir[0], hx + self.dir[1])
        grow = head == self.food
        body_after = list(self.body) if grow else list(self.body)[:-1]
        if not (0 < head[0] < G - 1 and 0 < head[1] < G - 1) or head in body_after:
            return FAIL
        self.body.appendleft(head)
        if grow:
            self.eaten += 1
            if self.eaten >= self.goal:
                return CLEAR
            self._place_food()
            return POINT
        else:
            self.body.pop()
        return None

    @property
    def progress(self) -> int:
        return self.eaten

    def roles(self):
        g = border(blank())
        for y, x in list(self.body)[1:]:
            g[y, x] = HAZARD
        hy, hx = self.body[0]
        g[hy, hx] = PLAYER
        g[self.food] = GOAL
        return g

    # ---------------------------------------------------------------- 교과서 플레이 (BFS 최단 경로)
    def demo_action(self):
        blocked = set(list(self.body)[:-1])  # 꼬리는 이번 프레임에 빠진다
        start = self.body[0]
        prev = {start: None}
        q = deque([start])
        while q:
            cur = q.popleft()
            if cur == self.food:
                break
            for d in DIRS:
                nxt = (cur[0] + d[0], cur[1] + d[1])
                if nxt in prev or nxt in blocked or not (0 < nxt[0] < G - 1 and 0 < nxt[1] < G - 1):
                    continue
                if cur == start and d == (-self.dir[0], -self.dir[1]):
                    continue
                prev[nxt] = cur
                q.append(nxt)
        if self.food in prev:
            cur = self.food
            while prev[cur] != start:
                cur = prev[cur]
            move = (cur[0] - start[0], cur[1] - start[1])
        else:  # 경로가 없으면 안전한 아무 방향
            move = self.dir
            for d in DIRS:
                nxt = (start[0] + d[0], start[1] + d[1])
                if d != (-self.dir[0], -self.dir[1]) and nxt not in blocked and 0 < nxt[0] < G - 1 and 0 < nxt[1] < G - 1:
                    move = d
                    break
        return None if move == self.dir else move


# ====================================================================================================
# esiak/games/dodge.py
# ====================================================================================================
"""탄막 피하기: 위에서 쏟아지는 탄을 피하며 코인 goal 개(기본 5)를 모으면 클리어, 탄에 맞으면 실패.

* 플레이어 = 2x2 PLAYER, 탄 = HAZARD, 코인 = GOAL, 벽 = WALL.
* 기능 (세션마다 무작위):
    slow — 결정 키: 24 프레임 동안 탄이 절반 속도로 움직인다 (재사용 대기 60 프레임).
"""

import numpy as np


SPAWN_PROB = 0.3
AIMED_PROB = 0.25
SLOW_FRAMES, SLOW_COOLDOWN = 24, 60
P = 2  # 플레이어 크기


class Dodge(Game):
    name = "dodge"
    FEATURES = ("slow",)
    GOALS = (1, 3, 5)

    def reset(self) -> None:
        self.py, self.px = G - 6, G // 2 - 1
        self.bullets: list[list[int]] = []  # [y, x, vy, vx]
        self.coins = 0
        self.t = 0
        self.slow_left = 0
        self.slow_cd = 0
        self._place_coin()

    def _place_coin(self) -> None:
        while True:
            y, x = int(self.rng.integers(G // 3, G - 2)), int(self.rng.integers(1, G - 1))
            if not (self.py <= y < self.py + P and self.px <= x < self.px + P):
                self.coin = (y, x)
                return

    def _hit(self, py: int, px: int, bullets) -> bool:
        return any(py <= b[0] < py + P and px <= b[1] < px + P for b in bullets)

    @staticmethod
    def _advance(bullets):
        out = []
        for y, x, vy, vx in bullets:
            ny, nx = y + vy, x + vx
            if nx <= 0 or nx >= G - 1:  # 옆벽 반사
                vx = -vx
                nx = x + vx
            if 0 < ny < G - 1:
                out.append([ny, nx, vy, vx])
        return out

    def step(self, move, decide):
        self.t += 1
        self.slow_cd = max(0, self.slow_cd - 1)
        if decide and self.features["slow"] and self.slow_cd == 0:
            self.slow_left, self.slow_cd = SLOW_FRAMES, SLOW_COOLDOWN
        if move is not None:
            self.py = int(np.clip(self.py + move[0], 1, G - 1 - P))
            self.px = int(np.clip(self.px + move[1], 1, G - 1 - P))
        if self._hit(self.py, self.px, self.bullets):
            return FAIL
        slow = self.slow_left > 0
        self.slow_left = max(0, self.slow_left - 1)
        if not slow or self.t % 2 == 0:
            self.bullets = self._advance(self.bullets)
            if self.rng.random() < SPAWN_PROB:
                x = int(self.rng.integers(1, G - 1))
                if self.rng.random() < AIMED_PROB:
                    vx = int(np.sign(self.px - x))
                else:
                    vx = int(self.rng.choice([-1, 0, 0, 1]))
                self.bullets.append([1, x, 1, vx])
        if self._hit(self.py, self.px, self.bullets):
            return FAIL
        cy, cx = self.coin
        if self.py <= cy < self.py + P and self.px <= cx < self.px + P:
            self.coins += 1
            if self.coins >= self.goal:
                return CLEAR
            self._place_coin()
            return POINT
        return None

    @property
    def progress(self) -> int:
        return self.coins

    def roles(self):
        g = border(blank())
        g[self.coin] = GOAL
        for y, x, _, _ in self.bullets:
            g[y, x] = HAZARD
        g[self.py:self.py + P, self.px:self.px + P] = PLAYER
        return g

    # ---------------------------------------------------------------- 교과서 플레이 (2 스텝 앞 안전 검사 + 코인 추적)
    def demo_action(self):
        future1 = self._advance(self.bullets)
        future2 = self._advance(future1)
        cy, cx = self.coin
        best, best_score = None, None
        for move in [None, (-1, 0), (1, 0), (0, -1), (0, 1)]:
            dy, dx = move or (0, 0)
            ny = int(np.clip(self.py + dy, 1, G - 1 - P))
            nx = int(np.clip(self.px + dx, 1, G - 1 - P))
            danger = self._hit(ny, nx, self.bullets) * 100 + self._hit(ny, nx, future1) * 100 \
                + self._hit(ny, nx, future2) * 10
            dist = abs(ny + 0.5 - cy) + abs(nx + 0.5 - cx)
            score = danger + dist
            if best_score is None or score < best_score:
                best, best_score = move, score
        return best


# ====================================================================================================
# esiak/games/session.py
# ====================================================================================================
"""세션: 게임 + 규칙 변형 + 화면 신호(검정/흰색/반투명) 상태 기계, 그리고 여러 환경을 묶은 VecEnv.

한 세션의 흐름
--------------
  검은 화면(black_frames) ─ 새 게임·새 규칙 시작, 기억은 기본값으로 초기화
  → 반투명(알파 0.5) 연습 구간 (practice_frames 까지)
        교과서 플레이(demo): 미리 코딩된 플레이를 보여준다. 모델의 방향키는 무시.
        테스트 플레이(test): 모델이 직접 조작한다.
        결정 키 = 실전으로 스킵.  실패하면 흰 화면 후 재시작.
  → 실전(알파 1.0, real_frames 제한)
        득점·먹이·코인 → point_reward.
        클리어 → 보상 + 다음 세션(검은 화면).  실패 → 흰 화면 후 재시작 (시간은 계속 흐름).
        제한 시간 초과 → 실패로 기록하고 다음 세션.
  클리어 시간 = 연습 프레임 + 실전 프레임 (연습을 오래 볼수록 불리).  클리어 보상은 빠를수록 크다:
        clear_reward × (1 + speed_bonus × (1 − 클리어 시간 / (practice_frames + real_frames)))

관측: (4, 64, 64) float32 RGBA, [0, 1].
행동(모델 키): 0 없음, 1 상, 2 하, 3 좌, 4 우, 5 결정.
"""

import dataclasses
from dataclasses import dataclass, field

import numpy as np


GAMES = {"pong": Pong, "snake": Snake, "dodge": Dodge}

DEFAULT_PALETTE = np.array([
    [0.12, 0.12, 0.18],  # BG
    [0.20, 0.80, 0.30],  # PLAYER
    [0.90, 0.25, 0.25],  # HAZARD
    [0.95, 0.85, 0.20],  # GOAL
    [0.40, 0.50, 0.90],  # WALL
], dtype=np.float32)


@dataclass
class EnvConfig:
    games: tuple[str, ...] = ("pong", "snake", "dodge")
    black_frames: int = 2
    white_frames: int = 2
    practice_frames: int = 128     # 반투명 연습 구간 최대 길이
    real_frames: int = 600         # 실전 제한 시간
    demo_prob: float = 0.5         # 연습 구간이 교과서 플레이일 확률 (나머지는 테스트 플레이)
    practice_alpha: float = 0.5
    # 규칙 변형: 각 항목이 켜져 있으면 세션마다 rule_prob 확률로 적용
    rule_input_flip: bool = True   # 화면 상하/좌우 반전
    rule_output_flip: bool = True  # 조작 상하/좌우 반전
    rule_color: bool = True        # 색 팔레트 변경
    rule_axis_swap: bool = True    # 키 축 교환(상하↔좌우) + 화면 90도 회전
    rule_features: bool = True     # 게임별 추가 기능 (퐁 좌우 이동·대시, 스네이크 대기, 탄막 슬로우)
    rule_prob: float = 0.5
    # 클리어 조건 단계 (0: 퐁 1점·먹이 1·코인 1, 1: 2·3·3, 2: 3·5·5 = 원래 조건). 학습 중엔 커리큘럼이 바꾼다.
    goal_level: int = 2
    # 보상
    step_penalty: float = -0.001
    point_reward: float = 0.2      # 득점·먹이·코인 (실전에서만)
    clear_reward: float = 1.0
    speed_bonus: float = 1.0       # 즉시 클리어하면 clear_reward × (1 + speed_bonus)
    fail_penalty: float = -0.2


@dataclass
class Rules:
    in_flip_ud: bool = False
    in_flip_lr: bool = False
    in_rot90: int = 0                       # 화면 반시계 90도 회전 횟수
    key_matrix: np.ndarray = field(default_factory=lambda: np.eye(2, dtype=int))  # 모델 키 벡터 → 정준 이동
    palette: np.ndarray = field(default_factory=lambda: DEFAULT_PALETTE.copy())
    features: dict = field(default_factory=dict)

    def describe(self) -> str:
        parts = []
        if self.in_flip_ud: parts.append("화면상하")
        if self.in_flip_lr: parts.append("화면좌우")
        if self.in_rot90: parts.append(f"화면회전{self.in_rot90 * 90}")
        if not np.array_equal(self.key_matrix, np.eye(2, dtype=int)): parts.append(f"키{self.key_matrix.tolist()}")
        if not np.allclose(self.palette, DEFAULT_PALETTE): parts.append("색")
        parts += [f for f, on in self.features.items() if on]
        return ",".join(parts) or "기본"


def random_palette(rng: np.random.Generator, min_dist: float = 0.35) -> np.ndarray:
    """완전한 검정/흰색과 구분되고 서로 충분히 다른 색 5 개."""
    while True:
        pal = rng.uniform(0.08, 0.92, size=(N_ROLES, 3)).astype(np.float32)
        d = np.linalg.norm(pal[:, None] - pal[None], axis=-1)
        if d[np.triu_indices(N_ROLES, 1)].min() >= min_dist:
            return pal


def sample_rules(rng: np.random.Generator, cfg: EnvConfig, game_cls) -> Rules:
    p = cfg.rule_prob
    r = Rules()
    if cfg.rule_input_flip:
        r.in_flip_ud, r.in_flip_lr = bool(rng.random() < p), bool(rng.random() < p)
    m = np.eye(2, dtype=int)
    if cfg.rule_output_flip:
        if rng.random() < p:
            m = np.diag([-1, 1]) @ m  # 상↔하
        if rng.random() < p:
            m = np.diag([1, -1]) @ m  # 좌↔우
    if cfg.rule_axis_swap:
        if rng.random() < p:
            m = np.array([[0, 1], [1, 0]]) @ m  # 상하 키 ↔ 좌우 키
        if rng.random() < p:
            r.in_rot90 = int(rng.choice([1, 3]))
    r.key_matrix = m
    if cfg.rule_color and rng.random() < p:
        r.palette = random_palette(rng)
    r.features = {f: bool(cfg.rule_features and rng.random() < p) for f in game_cls.FEATURES}
    return r


class SessionEnv:
    def __init__(self, cfg: EnvConfig, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._black = np.zeros((4, SCREEN, SCREEN), np.float32)
        self._black[3] = 1.0
        self._white = np.ones((4, SCREEN, SCREEN), np.float32)
        self.game = None
        self.rules = Rules()
        self._begin_black()

    # ------------------------------------------------------------------ 상태 전환
    def _begin_black(self) -> None:
        self.phase, self.left = "black", self.cfg.black_frames

    def _begin_session(self) -> None:
        name = self.cfg.games[int(self.rng.integers(len(self.cfg.games)))]
        cls = GAMES[name]
        self.rules = sample_rules(self.rng, self.cfg, cls)
        self.game = cls(self.rng, self.rules.features, self.cfg.goal_level)
        self.mode = "demo" if self.rng.random() < self.cfg.demo_prob else "test"
        self.practice_t = self.real_t = self.fails = 0
        self.skipped = False
        self.phase = "practice" if self.cfg.practice_frames > 0 else "real"

    def _begin_white(self, then: str) -> None:
        self.phase, self.left, self.after_white = "white", self.cfg.white_frames, then

    def _begin_real(self) -> None:
        self.phase = "real"
        self.game.reset()

    def _record(self, cleared: bool) -> dict:
        total = self.practice_t + self.real_t
        return {"game": self.game.name, "cleared": cleared, "clear_time": total if cleared else None,
                "real_time": self.real_t if cleared else None,
                "real_frames": self.real_t, "practice_frames": self.practice_t, "practice_mode": self.mode,
                "skipped": self.skipped, "fails": self.fails, "rules": self.rules.describe(),
                "goal_level": self.cfg.goal_level, "rule_prob": self.cfg.rule_prob}

    def clear_bonus(self) -> float:
        """빠를수록 큰 클리어 보상 (연습 프레임도 시간에 포함)."""
        cfg = self.cfg
        frac = (self.practice_t + self.real_t) / max(1, cfg.practice_frames + cfg.real_frames)
        return cfg.clear_reward * (1.0 + cfg.speed_bonus * max(0.0, 1.0 - frac))

    # ------------------------------------------------------------------ 키 변환
    def canonical_move(self, key: int):
        if key not in KEY_VEC:
            return None
        v = self.rules.key_matrix @ np.array(KEY_VEC[key])
        return int(v[0]), int(v[1])

    def key_for(self, move) -> int:
        """정준 이동 → 이 규칙에서 그 이동을 만드는 모델 키 (교과서 플레이의 실제 입력 키)."""
        if move is None:
            return NOOP
        v = self.rules.key_matrix.T @ np.array(move)  # 직교 행렬의 역 = 전치
        return VEC_KEY[(int(v[0]), int(v[1]))]

    # ------------------------------------------------------------------ 렌더
    def render(self) -> np.ndarray:
        if self.phase == "black":
            return self._black
        if self.phase == "white":
            return self._white
        rgb = self.rules.palette[self.game.roles()]                    # (G, G, 3)
        rgb = rgb.repeat(CELL, axis=0).repeat(CELL, axis=1)            # (64, 64, 3)
        if self.rules.in_flip_ud:
            rgb = rgb[::-1]
        if self.rules.in_flip_lr:
            rgb = rgb[:, ::-1]
        if self.rules.in_rot90:
            rgb = np.rot90(rgb, self.rules.in_rot90)
        alpha = self.cfg.practice_alpha if self.phase == "practice" else 1.0
        out = np.empty((4, SCREEN, SCREEN), np.float32)
        out[:3] = rgb.transpose(2, 0, 1)
        out[3] = alpha
        return out

    # ------------------------------------------------------------------ 진행
    def step(self, key: int):
        """반환: (관측, 보상, 실제로 실행된 키, 새 세션 시작 여부, 세션 기록 또는 None)"""
        cfg = self.cfg
        reward, executed, new_session, record = cfg.step_penalty, int(key), False, None
        if self.phase == "black":
            self.left -= 1
            if self.left <= 0:
                self._begin_session()
        elif self.phase == "white":
            self.left -= 1
            if self.after_white == "real":
                self.real_t += 1
            if self.left <= 0:
                self.phase = self.after_white
                self.game.reset()
            if self.after_white == "real" and self.real_t >= cfg.real_frames:
                record = self._record(False)
        elif self.phase == "practice":
            self.practice_t += 1
            if key == DECIDE:
                self.skipped = True
                self._begin_real()
            else:
                if self.mode == "demo":
                    move = self.game.demo_action()
                    executed = self.key_for(move)
                else:
                    move = self.canonical_move(key)
                event = self.game.step(move, False)
                if event == FAIL:
                    self._begin_white("practice")
                elif event == CLEAR:
                    self.game.reset()
                if self.phase == "practice" and self.practice_t >= cfg.practice_frames:
                    self._begin_real()
        else:  # real
            self.real_t += 1
            event = self.game.step(self.canonical_move(key), key == DECIDE)
            if event == CLEAR:
                reward += self.clear_bonus()
                record = self._record(True)
            elif event == POINT:
                reward += cfg.point_reward
            elif event == FAIL:
                reward += cfg.fail_penalty
                self.fails += 1
                self._begin_white("real")
            if record is None and self.real_t >= cfg.real_frames:
                record = self._record(False)
        if record is not None:
            self._begin_black()
            new_session = True
        return self.render(), reward, executed, new_session, record


class VecEnv:
    """SessionEnv n 개를 묶어 배치로 진행한다 (환경마다 독립된 게임·규칙·세션)."""

    def __init__(self, n: int, cfg: EnvConfig, seed: int = 0):
        self.cfg = dataclasses.replace(cfg)  # 커리큘럼이 바꿔도 원래 설정은 그대로
        self.envs = [SessionEnv(self.cfg, seed * 100_003 + i) for i in range(n)]
        self.n = n

    def set_stage(self, goal_level: int, rule_prob: float) -> None:
        """다음에 시작하는 세션부터 클리어 조건 단계와 규칙 변형 확률을 바꾼다."""
        self.cfg.goal_level, self.cfg.rule_prob = goal_level, rule_prob

    def observe(self) -> np.ndarray:
        return np.stack([e.render() for e in self.envs])

    def step(self, keys):
        obs, rew, exe, new, records = [], [], [], [], []
        for e, k in zip(self.envs, keys):
            o, r, x, ns, rec = e.step(int(k))
            obs.append(o), rew.append(r), exe.append(x), new.append(ns)
            if rec is not None:
                records.append(rec)
        return (np.stack(obs), np.asarray(rew, np.float32), np.asarray(exe, np.int64),
                np.asarray(new, bool), records)


# ====================================================================================================
# esiak/rl/model.py
# ====================================================================================================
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

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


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


# ====================================================================================================
# esiak/rl/config.py
# ====================================================================================================
"""게임 강화학습 설정 (모델 / 비전 / 환경 / 학습).  JSON 저장·불러오기와 `--key value` 덮어쓰기 지원."""

import argparse
import copy
import dataclasses
import json
from dataclasses import dataclass, field



@dataclass
class RLTrainConfig:
    out_dir: str = "checkpoints/rl/memory"
    n_envs: int = 32
    rollout_len: int = 8            # A2C n-step 길이 (이 구간의 계산 그래프로 바로 학습)
    memory_write_every: int = 8     # 기억 기록 주기 (프레임). 이만큼 모인 전이를 한 번에 기록
    total_updates: int = 200_000
    warmup_updates: int = 500
    min_lr_ratio: float = 0.1
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    aux_coef: float = 1.0           # 다음 프레임 예측 보조 로스
    # 옵티마이저: Muon (블록 2D 행렬) + AdamW (1D, 임베딩, 헤드, 라우터)
    muon_lr: float = 0.005
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.0
    muon_ns_steps: int = 5
    adamw_lr: float = 3e-4
    adamw_betas: tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    adamw_weight_decay: float = 0.0
    grad_clip: float = 1.0
    dtype: str = "auto"             # auto (bf16 하드웨어 지원 GPU: bf16, 그 밖의 GPU: fp16, CPU: fp32) | bfloat16 | float16 | float32
    device: str = "auto"            # auto | cuda | cpu
    threads: int = 0                # CPU 연산 스레드 수 (0: PyTorch 기본값)
    # 커리큘럼: 클리어 조건 단계(goal_level)를 0 → env.goal_level 까지 올린 뒤 규칙 변형 확률을
    # env.rule_prob 의 절반 → env.rule_prob 로 올린다.  각 단계에서 curriculum_window 세션의 클리어율이
    # curriculum_threshold 이상이면 다음 단계로.
    curriculum: bool = True
    curriculum_threshold: float = 0.7
    curriculum_window: int = 200
    seed: int = 0
    log_interval: int = 50
    save_interval: int = 1000
    metrics_window: int = 300       # 최근 몇 세션으로 클리어율/시간을 집계할지
    time_limit_hours: float = 0.0
    resume: bool = True


@dataclass
class RLConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    train: RLTrainConfig = field(default_factory=RLTrainConfig)

    SECTIONS = ("model", "vision", "env", "train")

    def to_dict(self) -> dict:
        return {s: dataclasses.asdict(getattr(self, s)) for s in self.SECTIONS}

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "RLConfig":
        cfg = cls()
        for s in cls.SECTIONS:
            sec = getattr(cfg, s)
            for k, v in d.get(s, {}).items():
                if not hasattr(sec, k):
                    print(f"[config] 알 수 없는 설정 무시: {s}.{k}")
                    continue
                cur = getattr(sec, k)
                setattr(sec, k, tuple(v) if isinstance(cur, tuple) else v)
        return cfg

    @classmethod
    def load(cls, path: str) -> "RLConfig":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def _parse(field_: dataclasses.Field, current, raw: str):
    if raw.lower() in ("none", "null"):
        return None
    if isinstance(current, bool):
        return raw.lower() in ("1", "true", "yes", "y")
    if isinstance(current, tuple):
        return tuple(type(current[0])(v) if current else v for v in raw.split(","))
    if isinstance(current, int):
        return int(float(raw))
    if isinstance(current, float) or (current is None and "float" in str(field_.type)):
        return float(raw)
    return raw


def cpu_config() -> RLConfig:
    """CPU 용 작은 설정 (configs/rl_cpu.json 과 같음).  Kaggle CPU 학습·Pydroid 기본값."""
    c = RLConfig()
    m = c.model
    m.d_model, m.n_layers, m.n_heads, m.expert_hidden, m.memory_hidden = 128, 4, 4, 128, 128
    c.vision.frames, c.vision.patch = 2, 16
    t = c.train
    t.n_envs, t.out_dir, t.log_interval, t.save_interval, t.total_updates = 16, "checkpoints/rl/memory_cpu", 20, 200, 50000
    return c


def parse_rl_config(argv=None, description: str = "", base: RLConfig | None = None) -> tuple[RLConfig, argparse.Namespace]:
    """--config JSON 을 읽고 `--필드이름 값` 으로 덮어쓴다 (필드 이름은 섹션 간에 겹치지 않는다)."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=None)
    proto = RLConfig()
    owners = {}
    for s in RLConfig.SECTIONS:
        for f in dataclasses.fields(getattr(proto, s)):
            if f.name in owners:
                raise ValueError(f"설정 이름 중복: {f.name}")
            owners[f.name] = (s, f)
            ap.add_argument(f"--{f.name}", default=None, type=str)
    args, rest = ap.parse_known_args(argv)
    cfg = RLConfig.load(args.config) if args.config else (copy.deepcopy(base) if base else RLConfig())
    for name, (s, f) in owners.items():
        raw = getattr(args, name)
        if raw is not None:
            sec = getattr(cfg, s)
            setattr(sec, name, _parse(f, getattr(sec, name), raw))
    if not cfg.model.use_memory:
        # 비교 모델: 기억 신경망 대신 같은 크기의 일반 SwiGLU 공유 전문가
        cfg.model.n_shared_experts = max(1, cfg.model.memory_hidden // cfg.model.expert_hidden)
    args.rest = rest
    return cfg, args


def apply_env_overrides(cfg: RLConfig, tokens: list[str]) -> None:
    """`--필드 값` 목록으로 환경 설정(cfg.env)을 덮어쓴다 (평가·영상 스크립트용)."""
    fields = {f.name: f for f in dataclasses.fields(cfg.env)}
    it = iter(tokens)
    for tok in it:
        name = tok[2:] if tok.startswith("--") else None
        if name not in fields:
            raise SystemExit(f"알 수 없는 인자: {tok}  (환경 설정 필드: {', '.join(fields)})")
        try:
            raw = next(it)
        except StopIteration:
            raise SystemExit(f"{tok} 의 값이 없습니다")
        if name == "games":
            setattr(cfg.env, name, tuple(raw.split(",")))
        else:
            setattr(cfg.env, name, _parse(fields[name], getattr(cfg.env, name), raw))


# ====================================================================================================
# esiak/rl/a2c.py
# ====================================================================================================
"""A2C 학습 루프 (+ 다음 프레임 예측 보조 로스, 기억 신경망 온라인 기록, 커리큘럼).

한 업데이트
-----------
for t in rollout_len:
    정책 순전파(그래프 유지) → 행동 샘플 → 환경 진행
    실행된 행동으로 다음 프레임 예측 → 보조 로스
    memory_write_every 프레임마다: 모은 전이로 기억 기록 (메인 파라미터 고정, 기억 전용 Adam)
    세션이 바뀐 환경은 기억을 기본값으로 초기화
GAE 로 이점 계산 → 정책·가치·엔트로피·보조 로스로 메인 파라미터 갱신 (Muon + AdamW)

같은 루프를 '평가'(메인 파라미터 고정, 기억만 갱신)와 플레이 영상에도 쓴다: Runner.
"""

import math
import os
import time
from collections import defaultdict, deque
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F



def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def bf16_native() -> bool:
    """GPU 가 bf16 을 하드웨어로 지원하는지 (Ampere 이상).  T4 등은 에뮬레이션이라 매우 느리다."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def resolve_dtype(name: str, device: str) -> torch.dtype:
    if name == "auto":
        if device == "cuda":
            return torch.bfloat16 if bf16_native() else torch.float16
        return torch.float32  # CPU 는 fp32 가 가장 빠르고 안전
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]
    if device != "cuda" and dtype == torch.float16:
        return torch.bfloat16
    if device == "cuda" and dtype == torch.bfloat16 and not bf16_native():
        print("[dtype] 이 GPU 는 bf16 을 하드웨어로 지원하지 않아 float16 을 씁니다.")
        return torch.float16
    return dtype


def autocast_ctx(dtype: torch.dtype, device: str):
    return nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device, dtype=dtype)


class SessionMetrics:
    """최근 세션들의 클리어율·클리어 시간 (게임별 포함)."""

    def __init__(self, window: int):
        self.records: deque = deque(maxlen=window)
        self.total = 0

    def add(self, records: list[dict]) -> None:
        self.records.extend(records)
        self.total += len(records)

    @staticmethod
    def summarize(records) -> dict:
        out: dict = {}
        if not records:
            return out
        out["sessions"] = len(records)
        out["clear_rate"] = float(np.mean([r["cleared"] for r in records]))
        times = [r["clear_time"] for r in records if r["cleared"]]
        out["clear_time"] = float(np.mean(times)) if times else float("nan")
        out["practice_frames"] = float(np.mean([r["practice_frames"] for r in records]))
        out["skip_rate"] = float(np.mean([r["skipped"] for r in records]))
        for g in sorted({r["game"] for r in records}):
            rs = [r for r in records if r["game"] == g]
            ts = [r["clear_time"] for r in rs if r["cleared"]]
            out[f"{g}/clear_rate"] = float(np.mean([r["cleared"] for r in rs]))
            out[f"{g}/clear_time"] = float(np.mean(ts)) if ts else float("nan")
            out[f"{g}/n"] = len(rs)
        return out

    def summary(self) -> dict:
        return self.summarize(list(self.records))


class Curriculum:
    """(클리어 조건 단계, 규칙 변형 확률) 단계를 클리어율에 따라 올린다."""

    def __init__(self, cfg: RLConfig, stage: int = 0):
        env, tc = cfg.env, cfg.train
        stages = [(g, 0.0) for g in range(env.goal_level + 1)]
        if env.rule_prob > 0:
            stages += [(env.goal_level, env.rule_prob / 2), (env.goal_level, env.rule_prob)]
        self.stages = stages if tc.curriculum else [(env.goal_level, env.rule_prob)]
        self.stage = min(stage, len(self.stages) - 1)
        self.window, self.threshold = tc.curriculum_window, tc.curriculum_threshold
        self.recent: deque = deque(maxlen=self.window)

    @property
    def current(self) -> tuple[int, float]:
        return self.stages[self.stage]

    def update(self, records: list[dict]) -> bool:
        """이번 단계 설정으로 시작한 세션만 센다.  단계가 올라가면 True."""
        g, p = self.current
        self.recent.extend(r["cleared"] for r in records if r["goal_level"] == g and r["rule_prob"] == p)
        if (self.stage + 1 < len(self.stages) and len(self.recent) == self.window
                and np.mean(self.recent) >= self.threshold):
            self.stage += 1
            self.recent.clear()
            return True
        return False

    def describe(self) -> str:
        g, p = self.current
        return f"단계 {self.stage + 1}/{len(self.stages)} (클리어 조건 {g}, 규칙 {p:.2f})"


def apply_stage(cfg: RLConfig, ck: dict, which: str) -> str:
    """평가·영상의 환경 단계: final = 설정의 최종 단계(원래 클리어 조건·규칙), current = 체크포인트의 커리큘럼 단계."""
    if which == "final":
        return f"최종 단계 (클리어 조건 {cfg.env.goal_level}, 규칙 {cfg.env.rule_prob:.2f})"
    cur = Curriculum(cfg, ck.get("curriculum_stage", 0))
    cfg.env.goal_level, cfg.env.rule_prob = cur.current
    return "학습 중 " + cur.describe()


class Runner:
    """환경 + 관측 기록(최근 K 프레임) + 기억 상태를 들고 진행한다."""

    def __init__(self, model: GameModel, cfg: RLConfig, device: str, ctx, n_envs: int, seed: int,
                 memory_writes: bool = True):
        self.model, self.cfg, self.device, self.ctx = model, cfg, device, ctx
        self.env = VecEnv(n_envs, cfg.env, seed=seed)
        self.n = n_envs
        K = cfg.vision.frames
        obs = torch.from_numpy(self.env.observe()).to(device)
        self.frames = obs[:, None].repeat(1, K, 1, 1, 1)                  # (N, K, 4, 64, 64)
        self.actions = torch.full((n_envs, K), UNKNOWN_ACTION, dtype=torch.long, device=device)
        self.use_memory = model.cfg.use_memory
        self.memory_writes = memory_writes and self.use_memory
        self.memory = model.init_memory_state(n_envs, device) if self.use_memory else None
        self._buf: list[tuple] = []           # 기억 기록용 전이 버퍼 (기록 입력, 실행된 행동, 다음 프레임)
        self._valid_from = torch.zeros(n_envs, dtype=torch.long, device=device)  # 버퍼에서 현재 세션 시작 위치
        self._write_x = None
        self.frame_count = 0
        self.write_losses: list[float] = []
        self.timing: dict[str, float] = defaultdict(float)

    def act(self, grad: bool, greedy: bool = False):
        t = time.perf_counter()
        with (nullcontext() if grad else torch.no_grad()), self.ctx:
            out = self.model(self.frames, self.actions, self.memory, return_write_input=self.memory_writes)
        logits, value, patch_h = out[:3]
        self._write_x = out[3] if self.memory_writes else None
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(-1) if greedy else dist.sample()
        self.timing["act"] += time.perf_counter() - t
        return action, dist, value, patch_h

    def step_env(self, action: torch.Tensor):
        """act() 직후에 호출한다 (그때 계산한 기억 기록 입력을 쓴다)."""
        t = time.perf_counter()
        obs, reward, executed, new_session, records = self.env.step(action.cpu().numpy())
        self.timing["env"] += time.perf_counter() - t
        obs = torch.from_numpy(obs).to(self.device)
        executed_t = torch.from_numpy(executed).to(self.device)
        new_t = torch.from_numpy(new_session).to(self.device)
        if self.memory_writes:
            self._buf.append((self._write_x, executed_t, obs))
        # 관측 기록 갱신: 마지막 프레임의 행동을 채우고 한 칸 민다
        acts = self.actions.clone()
        acts[:, -1] = executed_t
        self.actions = torch.cat([acts[:, 1:], torch.full_like(acts[:, :1], UNKNOWN_ACTION)], dim=1)
        self.frames = torch.cat([self.frames[:, 1:], obs[:, None]], dim=1)
        self.frame_count += 1
        if self.use_memory and bool(new_session.any()):
            self.memory.reset_rows(new_t)                      # 새 세션 → 기억은 기본값
            self._valid_from[new_t] = len(self._buf)           # 이전 세션의 전이는 기록하지 않음
        if self.memory_writes and len(self._buf) >= self.cfg.train.memory_write_every:
            self.flush_memory()
        return torch.from_numpy(reward).to(self.device), executed_t, obs, records

    def flush_memory(self) -> None:
        if not self._buf:
            return
        t = time.perf_counter()
        write_x = torch.stack([b[0] for b in self._buf], 1)
        executed = torch.stack([b[1] for b in self._buf], 1)
        nxt = torch.stack([b[2] for b in self._buf], 1)
        W = len(self._buf)
        valid = torch.arange(W, device=self.device)[None, :] >= self._valid_from[:, None]
        if bool(valid.any()):
            with self.ctx:
                loss = self.model.memory_write(self.memory, write_x, executed, nxt, valid)
            self.write_losses.append(float(loss[valid.any(1)].mean()))
        self._buf.clear()
        self._valid_from.zero_()
        self.timing["mem"] += time.perf_counter() - t


def save_checkpoint(path: str, model, opt, scaler, update: int, cfg: RLConfig, extra: dict) -> None:
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "update": update, "config": cfg.to_dict(), **extra}, tmp)
    os.replace(tmp, path)


def fmt(x: float, spec: str) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def train(cfg: RLConfig) -> None:
    tc = cfg.train
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    if tc.threads > 0:
        torch.set_num_threads(tc.threads)
    device = resolve_device(tc.device)
    dtype = resolve_dtype(tc.dtype, device)
    ctx = autocast_ctx(dtype, device)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    model = GameModel(cfg.model, cfg.vision).to(device)
    opt = build_optimizer(model, tc, device)
    ensure_dir(tc.out_dir)
    ckpt_path = os.path.join(tc.out_dir, "ckpt.pt")
    update, stage = 0, 0
    history: list[dict] = []
    if tc.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        update = ck["update"]
        history = ck.get("history", [])
        stage = ck.get("curriculum_stage", 0)
        print(f"[resume] {ckpt_path} update={update}")
    cfg.save(os.path.join(tc.out_dir, "config.json"))

    runner = Runner(model, cfg, device, ctx, tc.n_envs, seed=tc.seed * 7919 + update)
    curriculum = Curriculum(cfg, stage)
    runner.env.set_stage(*curriculum.current)
    metrics = SessionMetrics(tc.metrics_window)
    kind = "기억 신경망" if cfg.model.use_memory else "비교(기억 없음)"
    print(f"[model] {kind} | params {model.num_params() / 1e6:.2f}M | device={device} dtype={dtype} "
          f"threads={torch.get_num_threads()} | envs {tc.n_envs} x rollout {tc.rollout_len}")
    print(f"[curriculum] {curriculum.describe()}")

    model.train()
    t0 = t_start = time.time()
    frames0 = 0
    learn_time = 0.0
    try:
        while update < tc.total_updates:
            opt.set_lr_scale(lr_scale(update, tc.warmup_updates, tc.total_updates, tc.min_lr_ratio))
            logps, values, ents, rewards, aux = [], [], [], [], []
            for _ in range(tc.rollout_len):
                action, dist, value, patch_h = runner.act(grad=True)
                reward, executed, obs, records = runner.step_env(action)
                metrics.add(records)
                if curriculum.update(records):
                    runner.env.set_stage(*curriculum.current)
                    print(f"[curriculum] update {update}: {curriculum.describe()} 로 올라감", flush=True)
                with ctx:
                    pred = model.predict_next(patch_h, executed)
                aux.append(F.mse_loss(pred, obs))
                logps.append(dist.log_prob(action))
                ents.append(dist.entropy())
                values.append(value)
                rewards.append(reward)
            t_learn = time.perf_counter()
            with torch.no_grad():
                _, _, last_value, _ = runner.act(grad=False)
            values_t = torch.stack(values)                               # (T, N)
            rewards_t = torch.stack(rewards)
            adv = torch.zeros_like(rewards_t)
            gae = torch.zeros_like(last_value)
            next_v = last_value
            for t in reversed(range(tc.rollout_len)):
                delta = rewards_t[t] + tc.gamma * next_v - values_t[t].detach()
                gae = delta + tc.gamma * tc.gae_lambda * gae
                adv[t] = gae
                next_v = values_t[t].detach()
            returns = adv + values_t.detach()
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg_loss = -(torch.stack(logps) * adv_n).mean()
            vf_loss = F.mse_loss(values_t, returns)
            ent = torch.stack(ents).mean()
            aux_loss = torch.stack(aux).mean()
            loss = pg_loss + tc.vf_coef * vf_loss - tc.ent_coef * ent + tc.aux_coef * aux_loss

            if scaler is not None:
                scaler.scale(loss).backward()
                for o in opt.optimizers.values():
                    scaler.unscale_(o)
            else:
                loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            if scaler is not None:
                for o in opt.optimizers.values():
                    scaler.step(o)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)
            moe = model.update_router_biases()
            update += 1
            learn_time += time.perf_counter() - t_learn

            if update % tc.log_interval == 0 or update == 1:
                dt = time.time() - t0
                fps = (runner.frame_count - frames0) * tc.n_envs / max(dt, 1e-9)
                tm = {k: v / max(dt, 1e-9) for k, v in runner.timing.items()}
                tm["learn"] = learn_time / max(dt, 1e-9)
                t0, frames0, learn_time = time.time(), runner.frame_count, 0.0
                runner.timing.clear()
                s = metrics.summary()
                wl = runner.write_losses[-20:]
                row = {"update": update, "frames": runner.frame_count * tc.n_envs, "sessions": metrics.total,
                       "stage": curriculum.stage, "goal_level": curriculum.current[0], "rule_prob": curriculum.current[1],
                       "loss_pg": pg_loss.item(), "loss_v": vf_loss.item(), "entropy": ent.item(),
                       "aux_mse": aux_loss.item(), "mem_write_mse": float(np.mean(wl)) if wl else None,
                       "fps": fps, "time_share": tm, **s}
                history.append(row)
                msg = (f"upd {update:7d} | frames {row['frames'] / 1e6:6.2f}M | {fps:6.0f} fps | pg {pg_loss.item():+.3f} "
                       f"v {vf_loss.item():.4f} ent {ent.item():.2f} aux {aux_loss.item():.4f}"
                       + (f" mem {row['mem_write_mse']:.4f}" if wl else "")
                       + f" | gnorm {float(gnorm):.2f} | experts/tok {moe.get('active_experts', float('nan')):.2f}"
                       + " | 시간비중 " + " ".join(f"{k} {v:.0%}" for k, v in tm.items()))
                msg += f"\n           {curriculum.describe()} | 세션 {metrics.total}"
                if s:
                    msg += (f" | 클리어율 {s['clear_rate']:.2f} 클리어시간 {fmt(s['clear_time'], '.0f')} "
                            f"스킵 {s['skip_rate']:.2f} 연습 {s['practice_frames']:.0f}f | "
                            + " ".join(f"{g} {fmt(s.get(g + '/clear_rate'), '.2f')}/{fmt(s.get(g + '/clear_time'), '.0f')}"
                                       for g in cfg.env.games))
                print(msg, flush=True)
                if not math.isfinite(loss.item()):
                    raise RuntimeError("loss 발산 (NaN/Inf)")

            timed_out = tc.time_limit_hours > 0 and time.time() - t_start > tc.time_limit_hours * 3600
            if update % tc.save_interval == 0 or update == tc.total_updates or timed_out:
                save_checkpoint(ckpt_path, model, opt, scaler, update, cfg,
                                {"history": history, "curriculum_stage": curriculum.stage})
            if timed_out:
                print(f"[time] 시간 제한 도달: update {update} 저장 후 종료")
                return
    except KeyboardInterrupt:  # 중지(Ctrl+C, Pydroid 정지 버튼): 저장하고 끝낸다
        opt.zero_grad(set_to_none=True)
        save_checkpoint(ckpt_path, model, opt, scaler, update, cfg,
                        {"history": history, "curriculum_stage": curriculum.stage})
        print(f"\n[stop] 중지됨: update {update} 저장 후 종료")
        return
    print("training done.")


@torch.no_grad()
def evaluate(model: GameModel, cfg: RLConfig, sessions: int, n_envs: int, seed: int, device: str,
             memory_writes: bool = True, greedy: bool = False, max_frames: int | None = None) -> dict:
    """메인 파라미터는 고정하고(학습 없음), 기억 신경망만 온라인으로 갱신하며 플레이한다.
    memory_writes=False 이면 기억도 기본값으로 고정 (기억 효과 확인용).  환경은 cfg.env 그대로 (커리큘럼 없음)."""
    dtype = resolve_dtype(cfg.train.dtype, device)
    model.eval()
    runner = Runner(model, cfg, device, autocast_ctx(dtype, device), n_envs, seed=seed, memory_writes=memory_writes)
    records: list[dict] = []
    max_frames = max_frames or sessions * (cfg.env.practice_frames + cfg.env.real_frames + 50) // n_envs + 1000
    for _ in range(max_frames):
        action, _, _, _ = runner.act(grad=False, greedy=greedy)
        _, _, _, recs = runner.step_env(action)
        records += recs
        if len(records) >= sessions:
            break
    summary = SessionMetrics.summarize(records[:sessions])
    summary["memory_writes"] = memory_writes and model.cfg.use_memory
    summary["goal_level"], summary["rule_prob"] = cfg.env.goal_level, cfg.env.rule_prob
    return summary


# ====================================================================================================
# esiak/rl/video.py
# ====================================================================================================
"""한 세션의 플레이를 GIF 영상으로 만든다 (모델이 실제로 어떻게 행동하는지 보기 위한 시각화).

각 영상 프레임 = [모델이 본 화면 | 모델이 예측한 다음 화면] + 아래 정보 줄
  (게임, 단계, 목표 진행, 누른 키 → 실제 실행된 키, 보상, 누적 보상, 실패 횟수, 규칙).
반투명(연습) 화면은 체크무늬 위에 겹쳐 그려 투명도가 보이게 한다.
기억 모델이면 평가와 똑같이 기억 신경망만 온라인으로 갱신하며 플레이한다.
"""

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


N_LINES = 5  # 정보 줄 수
MIN_WIDTH = 760  # 가장 긴 규칙 줄이 들어가는 폭
KEYS_EN = ["none", "up", "down", "left", "right", "DECIDE"]
assert len(KEYS_EN) == N_ACTIONS


def describe_rules_en(rules) -> str:
    parts = []
    if rules.in_flip_ud: parts.append("screen-flipUD")
    if rules.in_flip_lr: parts.append("screen-flipLR")
    if rules.in_rot90: parts.append(f"screen-rot{rules.in_rot90 * 90}")
    m = rules.key_matrix
    if not np.array_equal(m, np.eye(2, dtype=int)):
        names = {(-1, 0): "up", (1, 0): "down", (0, -1): "left", (0, 1): "right"}
        mapping = [f"{k}->{names[tuple(int(v) for v in m @ np.array(d))]}"
                   for d, k in [((-1, 0), "up"), ((0, -1), "left")]]
        parts.append("keys(" + ",".join(mapping) + ")")
    if not np.allclose(rules.palette, DEFAULT_PALETTE): parts.append("colors")
    parts += [f"+{f}" for f, on in rules.features.items() if on]
    return " ".join(parts) or "default rules"


def _checker(size: int, cell: int = 8) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    return np.where(((y // cell) + (x // cell)) % 2 == 0, 0.30, 0.42).astype(np.float32)[..., None]


def _to_rgb(frame: np.ndarray, scale: int) -> Image.Image:
    """(4, 64, 64) RGBA [0,1] → 확대한 RGB 이미지 (알파는 체크무늬 위에 합성)."""
    rgb, a = frame[:3].transpose(1, 2, 0), frame[3][..., None]
    out = rgb * a + _checker(rgb.shape[0], 4) * (1 - a)
    img = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # 구버전 Pillow
        return ImageFont.load_default()


def compose(screen: np.ndarray, pred: np.ndarray | None, lines: list[str], scale: int, font) -> Image.Image:
    left = _to_rgb(screen, scale)
    w, h = left.size
    gap, line_h = 8, font.size + 6 if hasattr(font, "size") else 16
    lines = (lines + [""] * N_LINES)[:N_LINES]  # 모든 프레임의 크기를 같게
    width = max(2 * w + gap, MIN_WIDTH)  # 고정 폭 (프레임마다 크기가 다르면 GIF 가 잘린다)
    img = Image.new("RGB", (width, h + 22 + line_h * N_LINES + 6), (20, 20, 24))
    d = ImageDraw.Draw(img)
    d.text((4, 3), "screen (model input)", fill=(200, 200, 200), font=font)
    d.text((w + gap + 4, 3), "model's predicted next screen", fill=(200, 200, 200), font=font)
    img.paste(left, (0, 22))
    if pred is not None:
        img.paste(_to_rgb(pred, scale), (w + gap, 22))
    for i, line in enumerate(lines):
        d.text((6, h + 26 + i * line_h), line, fill=(235, 235, 235), font=font)
    return img


@torch.no_grad()
def record_session(model: GameModel, cfg: RLConfig, device: str, seed: int = 0, skip_sessions: int = 0,
                   greedy: bool = False, real_only: bool = False, memory_writes: bool = True,
                   scale: int = 4, max_frames: int = 5000) -> tuple[list[Image.Image], dict | None]:
    """한 세션(검은 화면 → 연습 → 실전 → 종료)의 영상 프레임과 세션 기록을 돌려준다."""
    dtype = resolve_dtype(cfg.train.dtype, device)
    model.eval()
    runner = Runner(model, cfg, device, autocast_ctx(dtype, device), 1, seed=seed, memory_writes=memory_writes)
    env = runner.env.envs[0]
    done = 0
    while done < skip_sessions:  # 앞 세션들은 건너뛴다 (다른 게임·규칙을 보고 싶을 때)
        action, _, _, _ = runner.act(grad=False, greedy=greedy)
        done += len(runner.step_env(action)[3])
    font = _font(14)
    frames: list[Image.Image] = []
    total_reward, record = 0.0, None
    for _ in range(max_frames):
        phase = env.phase
        screen = runner.frames[0, -1].float().cpu().numpy()
        action, _, _, patch_h = runner.act(grad=False, greedy=greedy)
        info = None
        if env.game is not None and phase != "black":
            mode = f" ({env.mode})" if phase == "practice" else ""
            info = (f"{env.game.name}  {phase}{mode}  goal {env.game.progress}/{env.game.goal}  "
                    f"practice {env.practice_t}/{cfg.env.practice_frames}  real {env.real_t}/{cfg.env.real_frames}")
            rules = describe_rules_en(env.rules)
        reward, executed, _, recs = runner.step_env(action)
        with runner.ctx:
            pred = model.predict_next(patch_h, executed)[0].float().cpu().numpy()
        total_reward += float(reward[0])
        key, exe = KEYS_EN[int(action[0])], KEYS_EN[int(executed[0])]
        in_real = phase == "real" or (phase == "white" and env.after_white == "real")
        if not real_only or in_real or recs:
            lines = [info or ("BLACK: new session" if phase == "black" else phase),
                     f"pressed {key:6s} -> executed {exe:6s}  reward {float(reward[0]):+.3f}  "
                     f"total {total_reward:+.2f}  fails {env.fails if env.game else 0}",
                     ("rules: " + rules) if info else "", ""]
            if recs:
                r = recs[0]
                lines.append(("CLEAR" if r["cleared"] else "FAILED (time limit)")
                             + f"  time {r['clear_time'] if r['cleared'] else '-'} frames"
                             + f" (practice {r['practice_frames']}, real {r['real_frames']})")
            frames.append(compose(screen, pred, lines, scale, font))
        if recs:
            record = recs[0]
            break
    return frames, record


def save_gif(frames: list[Image.Image], path: str, fps: float = 4.0, hold_end: float = 2.0) -> None:
    if not frames:
        raise ValueError("저장할 프레임이 없습니다")
    duration = int(round(1000 / fps))
    durations = [duration] * len(frames)
    durations[-1] = max(duration, int(hold_end * 1000))
    pal = [f.convert("P", palette=Image.ADAPTIVE, colors=128) for f in frames]
    pal[0].save(path, save_all=True, append_images=pal[1:], duration=durations, loop=0, disposal=1)


# ====================================================================================================
# esiak/cli.py
# ====================================================================================================
"""대화형 명령줄 (Pydroid 등 휴대폰 파이썬용).  `python -m esiak.cli` 또는 단일 파일 pydroid/main.py.

명령어를 한 줄씩 입력받아 실행한다.  실행 파일 옆 esiak_runs/<memory|baseline>/ 에 체크포인트·결과를 저장한다.
"""

import json
import math
import os
import shlex
import sys

import torch


MODELS = ("memory", "baseline")
FLAGS = {"nomem", "greedy", "real", "current", "final", "fresh"}

HELP = """명령어 (괄호 [] 는 생략 가능, 모델은 memory 또는 baseline, 기본 memory)

  train [모델] [시간] [이름=값 ...]   학습. 예) train memory 2      (2시간, 기본 1시간)
                                     예) train baseline 0.5 n_envs=8
                                     체크포인트가 있으면 이어서 학습, fresh 를 붙이면 처음부터.
                                     학습 중 정지(Ctrl+C / 정지 버튼)하면 저장 후 멈춤.
  eval [모델] [세션수] [nomem] [greedy] [current] [이름=값 ...]
                                     평가: 메인 파라미터 고정, 기억만 갱신. 예) eval memory 100
                                     nomem = 기억 기록 끔, current = 학습 중 커리큘럼 단계로 (기본: 최종 단계)
  video [모델] [fps=4] [skip=0] [real] [final] [seed=0] [이름=값 ...]
                                     한 세션 플레이 영상(GIF). 예) video memory fps=2 real
                                     real = 실전만, skip = 건너뛸 세션 수, final = 최종 단계 (기본: 학습 중 단계)
  status [모델]                      학습 기록 요약 (업데이트, 커리큘럼 단계, 최근 클리어율)
  where                              저장 폴더 위치 (Kaggle 체크포인트를 쓰려면 ckpt.pt 를 여기에 복사)
  help                               이 도움말
  exit                               종료

이름=값 은 설정 덮어쓰기입니다. 예) games=pong  rule_prob=0  goal_level=0  real_frames=300
"""


def runs_dir() -> str:
    main = sys.modules.get("__main__")
    base = os.path.dirname(os.path.abspath(getattr(main, "__file__", None) or os.getcwd()))
    return os.path.join(base, "esiak_runs")


def model_dir(name: str) -> str:
    return os.path.join(runs_dir(), name)


def parse_tokens(tokens: list[str]):
    pos, kv, flags = [], {}, set()
    for t in tokens:
        if "=" in t:
            k, v = t.split("=", 1)
            kv[k.strip().lstrip("-")] = v.strip()
        elif t.lower() in FLAGS:
            flags.add(t.lower())
        else:
            pos.append(t)
    name = "memory"
    if pos and pos[0].lower() in MODELS:
        name = pos.pop(0).lower()
    return name, pos, kv, flags


def load_ckpt(name: str):
    path = os.path.join(model_dir(name), "ckpt.pt")
    if not os.path.exists(path):
        raise SystemExit(f"체크포인트가 없습니다: {path}\n  먼저 'train {name}' 을 실행하거나 ckpt.pt 를 이 위치에 복사하세요.")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = RLConfig.from_dict(ck["config"])
    cfg.train.device = "cpu"
    if cfg.train.dtype == "auto":
        cfg.train.dtype = "float32"
    model = GameModel(cfg.model, cfg.vision)
    model.load_state_dict(ck["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    return path, ck, cfg, model


def env_overrides(kv: dict) -> list[str]:
    return [t for k, v in kv.items() for t in (f"--{k}", v)]


# ---------------------------------------------------------------------------------------------- 명령
def cmd_train(tokens):
    name, pos, kv, flags = parse_tokens(tokens)
    hours = float(pos[0]) if pos else 1.0
    out = model_dir(name)
    saved = os.path.join(out, "config.json")
    base = RLConfig.load(saved) if os.path.exists(saved) and "fresh" not in flags else cpu_config()
    argv = env_overrides(kv) + ["--out_dir", out, "--time_limit_hours", str(hours), "--device", "cpu",
                                "--use_memory", "true" if name == "memory" else "false"]
    if "fresh" in flags:
        argv += ["--resume", "false"]
    cfg, args = parse_rl_config(argv, base=base)
    if args.rest:
        raise SystemExit(f"알 수 없는 설정: {args.rest}")
    print(f"[train] {name} | {hours} 시간 | 저장: {out}")
    train(cfg)


def cmd_eval(tokens):
    name, pos, kv, flags = parse_tokens(tokens)
    sessions = int(pos[0]) if pos else 100
    path, ck, cfg, model = load_ckpt(name)
    print(f"[env] {apply_stage(cfg, ck, 'current' if 'current' in flags else 'final')}")
    apply_env_overrides(cfg, env_overrides(kv))
    n_envs = min(16, sessions)
    print(f"[eval] {name} update {ck.get('update')} | {sessions} 세션 ... (시간이 걸립니다)")
    res = evaluate(model, cfg, sessions, n_envs, seed=12345, device="cpu",
                   memory_writes="nomem" not in flags, greedy="greedy" in flags)
    print_summary(res, cfg.env.games)
    tag = ("_nomem" if "nomem" in flags else "") + ("_greedy" if "greedy" in flags else "")
    out = os.path.join(model_dir(name), f"eval{tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"저장: {out}")


def cmd_video(tokens):
    name, pos, kv, flags = parse_tokens(tokens)
    fps = float(kv.pop("fps", 4))
    skip = int(kv.pop("skip", 0))
    seed = int(kv.pop("seed", 0))
    scale = int(kv.pop("scale", 4))
    path, ck, cfg, model = load_ckpt(name)
    print(f"[env] {apply_stage(cfg, ck, 'final' if 'final' in flags else 'current')}")
    apply_env_overrides(cfg, env_overrides(kv))
    print(f"[video] {name} 세션 녹화 중 ...")
    frames, rec = record_session(model, cfg, "cpu", seed=seed, skip_sessions=skip, greedy="greedy" in flags,
                                 real_only="real" in flags, memory_writes="nomem" not in flags, scale=scale)
    n = 1
    while os.path.exists(os.path.join(model_dir(name), f"play_{n}.gif")):
        n += 1
    out = os.path.join(model_dir(name), f"play_{n}.gif")
    save_gif(frames, out, fps=fps)
    if rec:
        result = f"클리어 {rec['clear_time']} 프레임" if rec["cleared"] else "실패(시간 초과)"
        print(f"게임 {rec['game']} | {result} | 연습 {rec['practice_frames']} 실전 {rec['real_frames']} "
              f"| 실패 {rec['fails']} | 규칙 {rec['rules']}")
    print(f"저장: {out}  ({len(frames)} 프레임, {fps} fps → 약 {len(frames) / fps:.0f}초)")


def fmt(x, spec=".2f"):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def print_summary(s: dict, games) -> None:
    if not s:
        print("  (기록된 세션 없음)")
        return
    print(f"  클리어율 {fmt(s.get('clear_rate'))} | 평균 클리어 시간 {fmt(s.get('clear_time'), '.0f')} 프레임 "
          f"| 스킵 {fmt(s.get('skip_rate'))} | 연습 {fmt(s.get('practice_frames'), '.0f')} 프레임")
    for g in games:
        if f"{g}/n" in s:
            print(f"    {g:6s} 클리어율 {fmt(s.get(g + '/clear_rate'))}  클리어 시간 {fmt(s.get(g + '/clear_time'), '.0f')}"
                  f"  ({s[g + '/n']} 세션)")


def cmd_status(tokens):
    names = [t.lower() for t in tokens if t.lower() in MODELS] or list(MODELS)
    for name in names:
        path = os.path.join(model_dir(name), "ckpt.pt")
        if not os.path.exists(path):
            print(f"[{name}] 체크포인트 없음 ({path})")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        hist = ck.get("history", [])
        last = hist[-1] if hist else {}
        print(f"[{name}] update {ck.get('update')} | 프레임 {last.get('frames', 0) / 1e6:.2f}M "
              f"| 세션 {last.get('sessions', 0)} | 커리큘럼 단계 {ck.get('curriculum_stage', 0) + 1} "
              f"(클리어 조건 {last.get('goal_level', '-')}, 규칙 {fmt(last.get('rule_prob'))}) "
              f"| {fmt(last.get('fps'), '.0f')} fps")
        print_summary(last, RLConfig.from_dict(ck["config"]).env.games)
        if len(hist) > 1:
            print("  최근 기록 (update: 클리어율 / 클리어 시간):")
            for r in hist[-6:]:
                print(f"    {r['update']:7d}: {fmt(r.get('clear_rate'))} / {fmt(r.get('clear_time'), '.0f')}"
                      f"  단계 {r.get('stage', 0) + 1}  ent {fmt(r.get('entropy'))}")


def cmd_where(tokens):
    print(f"저장 폴더: {runs_dir()}")
    for n in MODELS:
        print(f"  {n:8s}: {model_dir(n)}  (ckpt.pt {'있음' if os.path.exists(os.path.join(model_dir(n), 'ckpt.pt')) else '없음'})")


COMMANDS = {"train": cmd_train, "eval": cmd_eval, "video": cmd_video, "status": cmd_status, "where": cmd_where,
            "help": lambda t: print(HELP)}


def run_line(line: str) -> bool:
    """한 줄 실행. 종료 명령이면 False."""
    try:
        tokens = shlex.split(line)
    except ValueError as e:
        print(f"입력 오류: {e}")
        return True
    if not tokens:
        return True
    cmd = tokens[0].lower()
    if cmd in ("exit", "quit", "q"):
        return False
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(f"알 수 없는 명령어: {cmd}  ('help' 로 목록 보기)")
        return True
    try:
        fn(tokens[1:])
    except SystemExit as e:
        print(e)
    except KeyboardInterrupt:
        print("\n[중단됨]")
    except Exception as e:  # 대화형: 오류가 나도 계속
        print(f"오류: {type(e).__name__}: {e}")
    return True


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv:  # 명령줄 인자로 한 번만 실행
        run_line(shlex.join(argv))
        return
    print(f"Esiak — 기억 신경망 게임 강화학습 (torch {torch.__version__}, CPU 스레드 {torch.get_num_threads()})")
    print("'help' 로 명령어 보기, 'exit' 로 종료.")
    while True:
        try:
            line = input("\nesiak> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not run_line(line):
            break


if __name__ == "__main__":
    main()
