"""게임 공통 정의.

* 논리 격자 G x G (G=32) 위에서 게임이 진행되고, 한 칸을 2x2 픽셀로 그려 64x64 화면을 만든다.
* 게임은 "정준(canonical)" 좌표에서만 동작한다.  화면 반전·회전, 조작 반전·축 교환은 세션(rules.py)이 씌운다.
* 행동(모델 출력 키): 0 없음, 1 상, 2 하, 3 좌, 4 우, 5 결정 키.
"""
from __future__ import annotations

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
