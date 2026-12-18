"""퐁: 오른쪽 패들(플레이어) vs 왼쪽 패들(스크립트 상대).

* 공을 상대 뒤로 보내면 1점, goal 점(기본 3)이면 클리어.  공을 놓치면 실패.
* 패들 가장자리로 받으면 공이 비스듬히(vy=±1) 튄다.  상대는 3 프레임에 1 칸만 움직여 비스듬한 공을 놓친다.
* 기능 (세션마다 무작위):
    horizontal — 좌/우 키로 패들이 앞뒤(x)로도 움직인다 (오른쪽 절반 안에서).
    dash       — 결정 키: 패들이 공 쪽으로 3 칸 순간 이동 (재사용 대기 8 프레임).
"""
from __future__ import annotations

import numpy as np

from .base import CLEAR, FAIL, GOAL, HAZARD, PLAYER, POINT, WALL, G, Game, blank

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
