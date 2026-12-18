"""탄막 피하기: 위에서 쏟아지는 탄을 피하며 코인 goal 개(기본 5)를 모으면 클리어, 탄에 맞으면 실패.

* 플레이어 = 2x2 PLAYER, 탄 = HAZARD, 코인 = GOAL, 벽 = WALL.
* 기능 (세션마다 무작위):
    slow — 결정 키: 24 프레임 동안 탄이 절반 속도로 움직인다 (재사용 대기 60 프레임).
"""
from __future__ import annotations

import numpy as np

from .base import CLEAR, FAIL, GOAL, HAZARD, PLAYER, POINT, G, Game, blank, border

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
