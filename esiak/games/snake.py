"""스네이크: 먹이 goal 개(기본 5)를 먹으면 클리어, 벽이나 몸에 부딪히면 실패.

* 머리 = PLAYER, 몸통 = HAZARD, 먹이 = GOAL, 벽 = WALL.
* 반대 방향 키는 무시된다.  키를 누르지 않으면 현재 방향으로 계속 간다.
* 기능 (세션마다 무작위):
    wait — 결정 키: 이번 프레임은 움직이지 않고 멈춘다 (재사용 대기 3 프레임).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .base import CLEAR, FAIL, GOAL, HAZARD, PLAYER, POINT, G, Game, blank, border

START_LEN = 3
WAIT_COOLDOWN = 3
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Snake(Game):
    name = "snake"
    FEATURES = ("wait",)
    GOALS = (1, 3, 5)

    def reset(self) -> None:
        cy, cx = G // 2, G // 2
        self.body = deque([(cy, cx - i) for i in range(START_LEN)])  # 0 번이 머리
        self.dir = (0, 1)
        self.eaten = 0
        self.wait_cd = 0
        self._place_food()

    def _place_food(self) -> None:
        occupied = set(self.body)
        while True:
            p = (int(self.rng.integers(1, G - 1)), int(self.rng.integers(1, G - 1)))
            if p not in occupied:
                self.food = p
                return

    def step(self, move, decide):
        self.wait_cd = max(0, self.wait_cd - 1)
        if move is not None and (move[0] != -self.dir[0] or move[1] != -self.dir[1]):
            self.dir = move
        if decide and self.features["wait"] and self.wait_cd == 0:
            self.wait_cd = WAIT_COOLDOWN
            return None
        hy, hx = self.body[0]
        head = (hy + self.dir[0], hx + self.dir[1])
        grow = head == self.food
        body_after = list(self.body) if grow else list(self.body)[:-1]
        if not (0 < head[0] < G - 1 and 0 < head[1] < G - 1) or head in body_after:
            return FAIL
        self.body.appendleft(head)
        if grow:
            self.eaten += 1
            if self.eaten >= self.goal:
                return CLEAR
            self._place_food()
            return POINT
        else:
            self.body.pop()
        return None

    @property
    def progress(self) -> int:
        return self.eaten

    def roles(self):
        g = border(blank())
        for y, x in list(self.body)[1:]:
            g[y, x] = HAZARD
        hy, hx = self.body[0]
        g[hy, hx] = PLAYER
        g[self.food] = GOAL
        return g

    # ---------------------------------------------------------------- 교과서 플레이 (BFS 최단 경로)
    def demo_action(self):
        blocked = set(list(self.body)[:-1])  # 꼬리는 이번 프레임에 빠진다
        start = self.body[0]
        prev = {start: None}
        q = deque([start])
        while q:
            cur = q.popleft()
            if cur == self.food:
                break
            for d in DIRS:
                nxt = (cur[0] + d[0], cur[1] + d[1])
                if nxt in prev or nxt in blocked or not (0 < nxt[0] < G - 1 and 0 < nxt[1] < G - 1):
                    continue
                if cur == start and d == (-self.dir[0], -self.dir[1]):
                    continue
                prev[nxt] = cur
                q.append(nxt)
        if self.food in prev:
            cur = self.food
            while prev[cur] != start:
                cur = prev[cur]
            move = (cur[0] - start[0], cur[1] - start[1])
        else:  # 경로가 없으면 안전한 아무 방향
            move = self.dir
            for d in DIRS:
                nxt = (start[0] + d[0], start[1] + d[1])
                if d != (-self.dir[0], -self.dir[1]) and nxt not in blocked and 0 < nxt[0] < G - 1 and 0 < nxt[1] < G - 1:
                    move = d
                    break
        return None if move == self.dir else move
