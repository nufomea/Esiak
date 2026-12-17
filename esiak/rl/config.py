"""게임 강화학습 설정 (모델 / 비전 / 환경 / 학습).  JSON 저장·불러오기와 `--key value` 덮어쓰기 지원."""
from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass, field

from ..config import ModelConfig
from ..games.session import EnvConfig
from .model import VisionConfig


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
    dtype: str = "auto"             # auto | bfloat16 | float16 | float32
    device: str = "auto"            # auto | cuda | cpu
    seed: int = 0
    log_interval: int = 50
    save_interval: int = 1000
    metrics_window: int = 300       # 최근 몇 세션으로 클리어율/시간을 집계할지
    time_limit_hours: float = 0.0
    resume: bool = True


def default_model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=1, d_model=256, n_layers=6, n_heads=4, max_seq_len=512, causal_attention=False,
        tie_embeddings=False, n_experts=4, n_zero_experts=2, top_k=2, n_shared_experts=1, expert_hidden=256,
        target_zero_ratio=0.25, use_memory=True, memory_hidden=256, memory_steps_per_chunk=1, memory_lr=1e-3,
    )


@dataclass
class RLConfig:
    model: ModelConfig = field(default_factory=default_model_config)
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


def parse_rl_config(argv=None, description: str = "") -> tuple[RLConfig, argparse.Namespace]:
    """--config JSON 을 읽고 `--필드이름 값` 으로 덮어쓴다 (필드 이름은 섹션 간에 겹치지 않는다)."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=None)
    base = RLConfig()
    owners = {}
    for s in RLConfig.SECTIONS:
        for f in dataclasses.fields(getattr(base, s)):
            if f.name in owners:
                raise ValueError(f"설정 이름 중복: {f.name}")
            owners[f.name] = (s, f)
            ap.add_argument(f"--{f.name}", default=None, type=str)
    args, rest = ap.parse_known_args(argv)
    cfg = RLConfig.load(args.config) if args.config else RLConfig()
    for name, (s, f) in owners.items():
        raw = getattr(args, name)
        if raw is not None:
            sec = getattr(cfg, s)
            setattr(sec, name, _parse(f, getattr(sec, name), raw))
    if not cfg.model.use_memory:
        # 비교 모델: 기억 신경망 대신 같은 크기의 일반 SwiGLU 공유 전문가
        cfg.model.n_shared_experts = max(1, cfg.model.memory_hidden // cfg.model.expert_hidden)
    cfg.model.causal_attention = False
    args.rest = rest
    return cfg, args
