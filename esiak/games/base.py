"""게임 공통 정의.

* 논리 격자 G x G (G=32) 위에서 게임이 진행되고, 한 칸을 2x2 픽셀로 그려 64x64 화면을 만든다.
* 화면 위(또는 아래, 변형 hud_bottom) HUD_ROWS 칸은 개수 표시줄이다.  3x5 픽셀 숫자 글꼴로 점수·목표를 그린다.
  게임판은 나머지 행 [y0, y1) 이다.
* 게임은 "정준(canonical)" 좌표에서만 동작한다.  화면 반전·회전, 키 반전·축 교환, 색은 세션(session.py)이 씌운다.
* 행동(모델 출력 키, 한 프레임에 하나): 0 없음, 1 상, 2 하, 3 좌, 4 우, 5 결정, 6 변경.
"""
from __future__ import annotations

import numpy as np

G = 32          # 논리 격자 크기
CELL = 2        # 한 칸의 픽셀 크기
SCREEN = G * CELL  # 64
HUD_ROWS = 4    # 개수 표시줄 높이 (칸) = 8 픽셀

# 화면 요소의 역할 (팔레트 인덱스)
BG, PLAYER, HAZARD, GOAL, WALL, TEXT = range(6)
N_ROLES = 6

# 행동 키
NOOP, UP, DOWN, LEFT, RIGHT, DECIDE, CHANGE = range(7)
N_ACTIONS = 7
KEY_NAMES = ["없음", "상", "하", "좌", "우", "결정", "변경"]
# 방향 키 → (dy, dx)
KEY_VEC = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
VEC_KEY = {v: k for k, v in KEY_VEC.items()}

# 게임 이벤트: 클리어 / 실패 / 중간 목표 달성(득점·사과·코인) / 퐁 받아치기
CLEAR, FAIL, POINT, HIT = "clear", "fail", "point", "hit"

# 3x5 픽셀 글꼴 (숫자, ':', '/')
_FONT_SRC = {
    "0": ("111", "101", "101", "101", "111"), "1": ("010", "110", "010", "010", "111"),
    "2": ("111", "001", "111", "100", "111"), "3": ("111", "001", "111", "001", "111"),
    "4": ("101", "101", "111", "001", "001"), "5": ("111", "100", "111", "001", "111"),
    "6": ("111", "100", "111", "101", "111"), "7": ("111", "001", "010", "010", "010"),
    "8": ("111", "101", "111", "101", "111"), "9": ("111", "101", "111", "001", "111"),
    ":": ("000", "010", "000", "010", "000"), "/": ("001", "001", "010", "100", "100"),
    "-": ("000", "000", "111", "000", "000"),
}
FONT = {c: np.array([[ch == "1" for ch in row] for row in rows], bool) for c, rows in _FONT_SRC.items()}


def draw_text(pix: np.ndarray, text: str, top: int, role: int = TEXT) -> None:
    """픽셀 역할 지도 pix (64, 64) 에 text 를 가로 가운데 정렬로 그린다 (글자 3x5, 간격 1)."""
    width = 4 * len(text) - 1
    x = (pix.shape[1] - width) // 2
    for ch in text:
        glyph = FONT[ch]
        pix[top:top + 5, x:x + 3][glyph] = role
        x += 4


class Game:
    """정준 좌표의 게임.  move 는 (dy, dx) 또는 None, decide 는 결정 키(게임별 기능)."""

    name = "base"
    FEATURES: tuple[str, ...] = ("hud_bottom",)  # 세션마다 무작위로 켜지는 변형
    GOALS: tuple[int, ...] = (1,)   # 커리큘럼 단계별 클리어 조건 (마지막이 원래 조건)

    def __init__(self, rng: np.random.Generator, features: dict[str, bool] | None = None, goal_level: int = -1):
        self.rng = rng
        self.goal = self.GOALS[min(goal_level, len(self.GOALS) - 1)]  # 클리어에 필요한 득점·사과·코인 수
        self.features = {f: False for f in self.FEATURES}
        if features:
            self.features.update(features)
        bottom = self.features.get("hud_bottom", False)
        self.y0 = 0 if bottom else HUD_ROWS              # 게임판 첫 행
        self.y1 = G - HUD_ROWS if bottom else G          # 게임판 끝 행 (미포함)
        self.setup()
        self.reset()

    def setup(self) -> None:
        """세션 동안 고정되는 설정 (공 개수, 사과 개수 등)."""

    def reset(self) -> None:
        raise NotImplementedError

    def step(self, move: tuple[int, int] | None, decide: bool) -> str | None:
        """한 프레임 진행. 반환: CLEAR / FAIL / POINT(중간 목표) / HIT(퐁 받아치기) / None."""
        raise NotImplementedError

    @property
    def progress(self) -> int:
        """지금까지 달성한 득점·사과·코인 수."""
        raise NotImplementedError

    def roles(self) -> np.ndarray:
        """(G, G) uint8 역할 지도 (게임판 부분만 채움, HUD 행은 BG)."""
        raise NotImplementedError

    def hud_text(self) -> str:
        raise NotImplementedError

    def pixels(self) -> np.ndarray:
        """(64, 64) uint8 픽셀 역할 지도: 게임판 + 개수 표시."""
        pix = self.roles().repeat(CELL, axis=0).repeat(CELL, axis=1)
        hud_top = (G - HUD_ROWS) * CELL if self.features.get("hud_bottom") else 0
        draw_text(pix, self.hud_text(), hud_top + (HUD_ROWS * CELL - 5) // 2)
        return pix

    def shaping_target(self) -> tuple | None:
        """목표 근접 보상용 (목표 식별자, 거리).  식별자가 바뀌면 최단 거리 기록을 새로 시작한다.  없으면 None."""
        return None

    def demo_action(self) -> tuple[int, int] | None:
        """교과서(미리 코딩된) 플레이의 이동. 결정 키는 쓰지 않는다 (반투명 구간에서 결정 키 = 스킵)."""
        raise NotImplementedError


def blank(fill: int = BG) -> np.ndarray:
    return np.full((G, G), fill, dtype=np.uint8)
