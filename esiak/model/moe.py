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
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn as nn

from ..config import ModelConfig
from .layers import SwiGLU
from .memory import MemoryNet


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
        # 다음 bias 갱신까지 누적되는 선택 통계 (grad accumulation 구간 전체)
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
