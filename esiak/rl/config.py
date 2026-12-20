"""게임 강화학습 설정 (모델 / 비전 / 환경 / 학습).  JSON 저장·불러오기와 `--key value` 덮어쓰기 지원."""
from __future__ import annotations

import argparse
import copy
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
    rollout_len: int = 64           # PPO 롤아웃 길이 (환경마다, 모델 결정 단위). 한 업데이트 = n_envs × rollout_len 결정
                                    #   (키 반복 2 프레임이면 약 2 배의 게임 프레임)
    # 기억 신경망: 단기 기억(앞쪽 memory_short_layers 개 레이어)은 결정마다 바로 기록, 장기 기억(모든 레이어)은
    # memory_long_every 결정(키 반복 2 면 16 프레임)마다 모은 전이로 기록.  둘 다 세션마다 초기화.
    memory_short_layers: int = 1
    memory_long_every: int = 8
    memory_frame_coef: float = 1.0       # 기록 로스: 다음 프레임 MSE 가중치
    memory_action_practice: float = 1.0  # 기록 로스: 다음 행동(교과서 키) CE 가중치 (연습)
    memory_action_real: float = 0.0      # 기록 로스: 다음 행동(실행한 키) CE 가중치 (실전, 0 = 끔: 자기 행동 모방 방지)
    total_updates: int = 20_000
    warmup_updates: int = 20
    min_lr_ratio: float = 0.1
    gamma: float = 0.995
    gae_lambda: float = 0.95
    # PPO
    ppo_epochs: int = 3             # 한 롤아웃을 몇 번 재사용할지
    ppo_minibatches: int = 8        # 에폭마다 롤아웃을 몇 개 미니배치로 나눌지
    clip_eps: float = 0.2
    norm_adv: bool = True           # 이점 정규화 (롤아웃 전체 n_envs × rollout_len 개 기준)
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    aux_coef: float = 1.0           # 다음 프레임 예측 보조 로스
    bc_coef: float = 0.5            # 연습 구간 교과서 키 모방 로스 (메인 파라미터, 0 이면 끔)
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
    # curriculum_threshold 이상이면 다음 단계로.  클리어 조건이 최종이 되기 전 단계(초반)에서는
    # 목표 근접 보상을 주고 연습 프레임을 클리어 시간에서 뺀다 (env.early, curriculum_early=false 면 끔).
    curriculum: bool = True
    curriculum_threshold: float = 0.7
    curriculum_window: int = 200
    curriculum_early: bool = True
    seed: int = 0
    log_interval: int = 5           # 업데이트(= n_envs × rollout_len 프레임) 단위
    save_interval: int = 25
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
    """CPU 용 작은 설정 (configs/rl_cpu.json 과 같음, 약 0.74M).  Kaggle CPU 학습·Pydroid 기본값."""
    c = RLConfig()
    m = c.model
    m.d_model, m.n_layers, m.n_heads, m.expert_hidden, m.memory_hidden = 96, 3, 4, 96, 96
    c.vision.frames, c.vision.patch = 2, 16
    t = c.train
    t.n_envs, t.out_dir, t.total_updates = 16, "checkpoints/rl/memory_cpu", 5000
    t.ppo_minibatches = 4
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
