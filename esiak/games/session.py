"""세션: 게임 + 규칙 변형 + 화면 신호(검정/흰색) 상태 기계, 그리고 여러 환경을 묶은 VecEnv.

한 세션의 흐름
--------------
  검은 화면(black_frames) ─ 새 게임·새 규칙 시작, 기억은 기본값으로 초기화
  → 연습 구간 (practice_frames = 40 프레임 고정, 스킵 없음)
        교과서 플레이: 미리 코딩된 플레이를 보여준다.  모델의 키는 무시되고, 교과서가 누른 키가 '실행된 키'로 기록된다
        (모델은 관측 기록에서 교과서가 누른 키를 함께 본다).  모델 입력의 연습 토큰이 켜진다.
        실패하면 흰 화면 후 재시작, 클리어하면 게임만 다시 시작.
  → 실전 (최대 real_frames = 600 프레임)
        득점·사과·코인 → point_reward, 퐁 받아치기 → hit_reward.  실전 프레임마다 step_penalty.
        클리어 → 보상 + 다음 세션(검은 화면).  실패 → fail_penalty + 흰 화면 후 재시작 (시간은 계속 흐름).
        제한 시간 초과 → 실패로 기록하고 다음 세션.
        초반(early, 커리큘럼 앞 단계): 목표 근접 보상 = approach_reward × (이전 거리 − 지금 거리) 를 매 프레임
        (가까워지면 +, 멀어지면 −).  죽고 다시 시작해 목표에서 멀어진 것도 '멀어짐'으로 친다 (approach_respawn).
  클리어 시간 = 실전 프레임 수 (연습은 포함하지 않음).  클리어 보상은 빠를수록 크다:
        clear_reward × (1 + speed_bonus × (1 − 실전 프레임 / real_frames))

키 반복(action_repeat): 모델은 action_repeat(=2) 프레임마다 한 번 키를 고르고, 그 키를 그 프레임 동안 누른다
(보상은 합산, 관측은 마지막 프레임).  세션·구간이 바뀌거나, 연습 중 교과서의 키가 바뀌면 반복을 일찍 끊는다.
시간·제한·보상 계산은 모두 게임 프레임 단위.

관측: (3, 64, 64) float32 RGB, [0, 1].
행동(모델 키): 0 없음, 1 상, 2 하, 3 좌, 4 우, 5 결정.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .base import CLEAR, DECIDE, FAIL, HIT, KEY_VEC, N_ROLES, NOOP, POINT, SCREEN, VEC_KEY
from .dodge import Dodge
from .pong import Pong
from .snake import Snake

GAMES = {"pong": Pong, "snake": Snake, "dodge": Dodge}

DEFAULT_PALETTE = np.array([
    [0.12, 0.12, 0.18],  # BG
    [0.20, 0.80, 0.30],  # PLAYER
    [0.90, 0.25, 0.25],  # HAZARD
    [0.95, 0.85, 0.20],  # GOAL
    [0.40, 0.50, 0.90],  # WALL
    [0.80, 0.80, 0.80],  # TEXT (개수 표시)
], dtype=np.float32)


@dataclass
class EnvConfig:
    games: tuple[str, ...] = ("pong", "snake", "dodge")
    black_frames: int = 2
    white_frames: int = 2
    practice_frames: int = 40      # 연습(교과서 플레이 보기) 구간 길이 (고정)
    real_frames: int = 600         # 실전 제한 시간 (게임 프레임)
    action_repeat: int = 2         # 모델이 고른 키를 몇 프레임 동안 누를지
    # 규칙 변형: 각 항목이 켜져 있으면 세션마다 rule_prob 확률로 적용
    rule_input_flip: bool = True   # 화면 상하/좌우 반전
    rule_output_flip: bool = True  # 키 반전 (상하/좌우)
    rule_color: bool = True        # 색 팔레트 변경
    rule_axis_swap: bool = True    # 키 축 교환(상하↔좌우) + 화면 90도 회전
    rule_features: bool = True     # 게임별 변형 (각 게임 파일 참고: 퐁 상하 패들·왼쪽·공 여러 개·가속, 스네이크 사과 개수,
                                   #   탄막 튕김·대각선·순간이동·점수 반전, 공통 개수 표시 아래쪽)
    rule_prob: float = 0.5
    # 클리어 조건 단계 0~4 (퐁 1·2·3·3·3점, 사과·코인 1·2·3·4·5개, 4 = 원래 조건). 학습 중엔 커리큘럼이 바꾼다.
    goal_level: int = 4
    # 초반 학습용 (커리큘럼 앞 단계에서 켠다): 목표 근접 보상
    early: bool = False
    # 보상 (실전에서만)
    step_penalty: float = -0.001   # 실전 프레임마다 (600 프레임 전부면 -0.6): 빨리 끝내도록 압박
    point_reward: float = 0.5      # 득점·사과·코인 (실전에서만)
    hit_reward: float = 0.2        # 퐁: 공을 내 패들로 받아침 (다른 중간 목표보다 작게)
    clear_reward: float = 1.0
    speed_bonus: float = 1.0       # 즉시 클리어하면 clear_reward × (1 + speed_bonus)
    fail_penalty: float = -0.2     # 실전에서 실패해 게임이 다시 시작될 때
    approach_reward: float = 0.1   # early 일 때: 목표에 1 칸 가까워질 때마다 +, 멀어질 때마다 −
    approach_respawn: bool = True  # 죽고 다시 시작해 목표에서 멀어진 것도 − (죽었다 살아나며 근접 보상을 버는 것 방지)


class StepResult(NamedTuple):
    obs: np.ndarray
    reward: np.ndarray
    executed: np.ndarray
    new_session: np.ndarray
    records: list
    kind: np.ndarray
    practice: np.ndarray
    frames: np.ndarray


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
        self._black = np.zeros((3, SCREEN, SCREEN), np.float32)
        self._white = np.ones((3, SCREEN, SCREEN), np.float32)
        self.game = None
        self.rules = Rules()
        self.kind = 0          # 마지막 step 의 종류: 0 키 무시(검정·흰 화면), 1 교과서(연습), 2 모델 조작(실전)
        self.frames_done = 0   # 마지막 step 에서 진행한 게임 프레임 수
        self._begin_black()

    # ------------------------------------------------------------------ 상태 전환
    def _begin_black(self) -> None:
        self.phase, self.left = "black", self.cfg.black_frames

    def _begin_session(self) -> None:
        name = self.cfg.games[int(self.rng.integers(len(self.cfg.games)))]
        cls = GAMES[name]
        self.rules = sample_rules(self.rng, self.cfg, cls)
        self.game = cls(self.rng, self.rules.features, self.cfg.goal_level)
        self.practice_t = self.real_t = self.fails = 0
        self.prev = None  # 근접 보상: (목표 식별자, 직전 거리)
        self.phase = "practice" if self.cfg.practice_frames > 0 else "real"
        if self.phase == "real":
            self._begin_real()

    def _begin_white(self, then: str) -> None:
        self.phase, self.left, self.after_white = "white", self.cfg.white_frames, then

    def _begin_real(self) -> None:
        self.phase = "real"
        self.prev = None
        self.game.reset()

    @property
    def in_practice(self) -> bool:
        """지금 관측이 연습 구간인지 (연습 중 실패 후 흰 화면 포함).  모델 입력의 연습 토큰."""
        return self.phase == "practice" or (self.phase == "white" and self.after_white == "practice")

    def _record(self, cleared: bool) -> dict:
        return {"game": self.game.name, "cleared": cleared, "clear_time": self.real_t if cleared else None,
                "real_frames": self.real_t, "practice_frames": self.practice_t,
                "fails": self.fails, "rules": self.rules.describe(),
                "goal_level": self.cfg.goal_level, "rule_prob": self.cfg.rule_prob, "early": self.cfg.early}

    def clear_bonus(self) -> float:
        """빠를수록 큰 클리어 보상 (실전 프레임 기준)."""
        cfg = self.cfg
        frac = self.real_t / max(1, cfg.real_frames)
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
        rgb = self.rules.palette[self.game.pixels()]                   # (64, 64, 3)
        if self.rules.in_flip_ud:
            rgb = rgb[::-1]
        if self.rules.in_flip_lr:
            rgb = rgb[:, ::-1]
        if self.rules.in_rot90:
            rgb = np.rot90(rgb, self.rules.in_rot90)
        return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)

    # ------------------------------------------------------------------ 진행
    def _signature(self):
        return self.phase, getattr(self, "after_white", None) if self.phase == "white" else None

    def step(self, key: int):
        """모델 키 하나로 최대 action_repeat 프레임 진행한다.
        반환: (관측, 보상 합, 실제로 실행된 키, 새 세션 시작 여부, 세션 기록 또는 None).
        self.kind (0 키 무시 / 1 교과서 / 2 실전 조작) 와 self.frames_done 은 첫 프레임 기준."""
        key = int(key)
        total, executed, record = 0.0, key, None
        sig = self._signature()
        self.frames_done = 0
        for i in range(max(1, self.cfg.action_repeat)):
            demo_move = None
            if i > 0:
                if self._signature() != sig:
                    break
                if self.phase == "practice":
                    demo_move = self.game.demo_action()
                    if self.key_for(demo_move) != executed:  # 교과서가 다른 키를 누름 → 반복을 끊는다
                        break
            r, exe, kind, record = self._frame(key, demo_move, first=i == 0)
            if i == 0:
                executed, self.kind = exe, kind
            total += r
            self.frames_done += 1
            if record is not None:
                break
        new_session = record is not None
        if new_session:
            self._begin_black()
        return self.render(), total, executed, new_session, record

    def _frame(self, key: int, demo_move=None, first: bool = True):
        """게임 한 프레임.  반환: (보상, 실행된 키, 종류, 세션 기록 또는 None)."""
        cfg = self.cfg
        reward, executed, kind, record = 0.0, key, 0, None
        if self.phase == "black":
            self.left -= 1
            if self.left <= 0:
                self._begin_session()
        elif self.phase == "white":
            self.left -= 1
            real = self.after_white == "real"
            if real:
                self.real_t += 1
                reward += cfg.step_penalty  # 실전 중 실패 후 흰 화면도 실전 시간
            if self.left <= 0:
                self.phase = self.after_white
                self.game.reset()
                if real:
                    reward += self._respawn_shaping()
            if real and self.real_t >= cfg.real_frames:
                record = self._record(False)
        elif self.phase == "practice":
            kind = 1
            self.practice_t += 1
            move = demo_move if demo_move is not None or not first else self.game.demo_action()
            executed = self.key_for(move)
            event = self.game.step(move, False)
            if event == FAIL:
                self._begin_white("practice")
            elif event == CLEAR:
                self.game.reset()
            if self.phase == "practice" and self.practice_t >= cfg.practice_frames:
                self._begin_real()
        else:  # real
            kind = 2
            self.real_t += 1
            reward += cfg.step_penalty
            event = self.game.step(self.canonical_move(key), key == DECIDE)
            if cfg.early and cfg.approach_reward:
                if event is None:
                    reward += self._approach()
                elif event != FAIL:
                    self.prev = None  # 목표 달성 → 새 목표 (새 목표까지의 거리로는 벌점 없음)
            if event == CLEAR:
                reward += self.clear_bonus()
                record = self._record(True)
            elif event == POINT:
                reward += cfg.point_reward
            elif event == HIT:
                reward += cfg.hit_reward
            elif event == FAIL:
                reward += cfg.fail_penalty
                self.fails += 1
                self._begin_white("real")
            if record is None and self.real_t >= cfg.real_frames:
                record = self._record(False)
        return reward, executed, kind, record

    def _approach(self) -> float:
        """같은 목표에 대해 직전 프레임보다 가까워지면 +, 멀어지면 − (approach_reward × 거리 변화)."""
        tgt = self.game.shaping_target()
        if tgt is None:
            self.prev = None
            return 0.0
        key, d = tgt
        r = self.cfg.approach_reward * (self.prev[1] - d) if self.prev is not None and self.prev[0] == key else 0.0
        self.prev = (key, d)
        return r

    def _respawn_shaping(self) -> float:
        """실패 후 재시작: 죽기 직전 거리 → 재시작 후 거리 변화도 근접 보상으로 친다 (보통 멀어지므로 −).
        이렇게 하면 '다가갔다 죽기' 를 반복해도 근접 보상의 합이 0 근처가 되어 이득이 없다."""
        cfg = self.cfg
        prev, self.prev = self.prev, None
        if not (cfg.early and cfg.approach_reward and cfg.approach_respawn) or prev is None:
            return 0.0
        tgt = self.game.shaping_target()
        if tgt is None:
            return 0.0
        self.prev = tgt
        return cfg.approach_reward * (prev[1] - tgt[1])


class VecEnv:
    """SessionEnv n 개를 묶어 배치로 진행한다 (환경마다 독립된 게임·규칙·세션)."""

    def __init__(self, n: int, cfg: EnvConfig, seed: int = 0):
        self.cfg = dataclasses.replace(cfg)  # 커리큘럼이 바꿔도 원래 설정은 그대로
        self.envs = [SessionEnv(self.cfg, seed * 100_003 + i) for i in range(n)]
        self.n = n

    def set_stage(self, goal_level: int, rule_prob: float, early: bool = False) -> None:
        """다음에 시작하는 세션부터 클리어 조건 단계·규칙 변형 확률·초반 보상 여부를 바꾼다."""
        self.cfg.goal_level, self.cfg.rule_prob, self.cfg.early = goal_level, rule_prob, early

    def observe(self) -> np.ndarray:
        return np.stack([e.render() for e in self.envs])

    def step(self, keys):
        """반환: 관측 (N, 3, 64, 64), 보상 (N,), 실행된 키 (N,), 새 세션 여부 (N,), 세션 기록 목록,
        종류 (N,) 0 키 무시 / 1 교과서 / 2 실전 조작, 새 관측이 연습 구간인지 (N,), 진행한 게임 프레임 수 (N,)."""
        obs, rew, exe, new, records, kind, prac, nf = [], [], [], [], [], [], [], []
        for e, k in zip(self.envs, keys):
            o, r, x, ns, rec = e.step(int(k))
            obs.append(o), rew.append(r), exe.append(x), new.append(ns)
            kind.append(e.kind), prac.append(e.in_practice), nf.append(e.frames_done)
            if rec is not None:
                records.append(rec)
        return StepResult(np.stack(obs), np.asarray(rew, np.float32), np.asarray(exe, np.int64),
                          np.asarray(new, bool), records, np.asarray(kind, np.int64), np.asarray(prac, bool),
                          np.asarray(nf, np.int64))

    def practice(self) -> np.ndarray:
        return np.asarray([e.in_practice for e in self.envs], bool)
