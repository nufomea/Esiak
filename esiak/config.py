"""모델 / 학습 설정.

모든 설정은 dataclass로 정의되며, train.py 에서 `--key value` 형태로 덮어쓸 수 있다.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True
    dropout: float = 0.0
    causal_attention: bool = True  # False: 양방향 어텐션 (이미지 패치 토큰용)

    # ---- MoE (MoE++ 스타일 zero expert + aux-loss-free bias balancing) ----
    n_experts: int = 8            # 실제(연산하는) 라우팅 전문가 수
    n_zero_experts: int = 4       # 출력이 0인 zero expert 슬롯 수 (>= top_k 이면 실제 전문가 0개 선택 가능)
    top_k: int = 2                # 토큰당 선택하는 슬롯 수 (실제 + zero)
    n_shared_experts: int = 1     # 항상 활성화되는 공유 전문가 수 (use_memory=True 이면 무시: 기억 신경망이 공유 전문가)
    expert_hidden: int = 384      # 각 전문가 SwiGLU 은닉 차원
    # zero expert 목표 선택 비율 (top_k 슬롯 중 zero 로 가는 비율). None 이면 zero bias 고정(라우터가 자유롭게 학습).
    # 0.25, top_k=2 -> 토큰당 평균 실제 전문가 1.5개
    target_zero_ratio: float | None = 0.25
    bias_update_rate: float = 1e-3       # 실제 전문가 균형 bias 갱신 속도 (gamma)
    zero_bias_update_rate: float = 1e-3  # zero expert bias 갱신 속도

    # ---- 기억 신경망 (TTT): MoE 의 공유 전문가 자리에 들어가는 SwiGLU, 추론 중에도 학습 ----
    use_memory: bool = True
    memory_hidden: int = 384             # 기억 신경망 SwiGLU 은닉 차원
    memory_chunk_len: int = 256          # 기록 단위 청크 길이 (청크마다 기억을 갱신, RNN 처럼)
    memory_steps_per_chunk: int = 1      # 청크당 Adam 갱신 횟수
    memory_lr: float = 1e-3              # 기억 전용 Adam 학습률
    memory_betas: tuple[float, float] = (0.9, 0.999)
    memory_eps: float = 1e-8
    memory_weight_decay: float = 0.0     # >0 이면 갱신마다 Δ 를 초기값 쪽으로 감쇠 (망각)

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads


@dataclass
class TrainConfig:
    # 데이터
    data_dir: str = "data/tokens"
    tokenizer_path: str = "tokenizer/esiak_bpe32k.model"
    out_dir: str = "checkpoints/base"

    # 배치
    micro_batch_size: int = 16
    grad_accum_steps: int = 4
    seq_len: int = 512           # 목표(정답) 구간 길이 = 읽기 단계 어텐션 범위

    # 기억 과제: 기억에 쓸 청크 수, 그중 방해 문서 청크의 최소 수
    n_write_chunks: int = 4      # 기록 청크 수 (x memory_chunk_len 토큰)
    min_distractor_chunks: int = 1
    min_target_len: int = 128    # 같은 문서의 앞부분을 기억에 쓰려면 목표 구간이 이만큼은 남아야 함

    # 스케줄
    max_steps: int = 20000
    warmup_steps: int = 1000
    min_lr_ratio: float = 0.1  # cosine 끝 지점 lr = peak * min_lr_ratio

    # 옵티마이저: Muon (은닉층 2D 행렬) + AdamW (1D, 임베딩, lm_head, 라우터)
    muon_lr: float = 0.02
    muon_momentum: float = 0.95
    muon_weight_decay: float = 0.0
    muon_ns_steps: int = 5
    adamw_lr: float = 3e-3
    adamw_betas: tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    adamw_weight_decay: float = 0.0
    grad_clip: float = 1.0

    # 정밀도 / 성능
    dtype: str = "auto"  # autocast dtype: auto(bf16 지원 시 bf16, 아니면 fp16) | bfloat16 | float16 | float32
    compile: bool = False

    # 로깅 / 체크포인트
    log_interval: int = 10
    eval_interval: int = 500
    eval_steps: int = 20
    save_interval: int = 1000
    seed: int = 1337
    resume: bool = True
    # 세션 시간 제한(시간). 0 이면 무제한. 넘으면 체크포인트를 저장하고 정상 종료한다 (Kaggle 12시간 제한 대비).
    time_limit_hours: float = 0.0


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        m = dict(d.get("model", {}))
        if "memory_betas" in m:
            m["memory_betas"] = tuple(m["memory_betas"])
        m = ModelConfig(**m)
        t = d.get("train", {})
        if "adamw_betas" in t:
            t = {**t, "adamw_betas": tuple(t["adamw_betas"])}
        return cls(model=m, train=TrainConfig(**t))

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
