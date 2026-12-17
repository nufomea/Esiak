"""모델 설정 (게임 모델의 트랜스포머 블록: 어텐션 + Zero Expert MoE + 기억 신경망)."""
from __future__ import annotations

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
