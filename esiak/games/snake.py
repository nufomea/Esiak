"""스네이크: 길이 5 로 시작, 사과를 먹으면 길어진다.  목표 길이(5 + goal)에 닿으면 클리어, 벽이나 몸에 부딪히면 실패.

* 머리 = PLAYER, 몸통 = HAZARD, 사과 = GOAL, 벽 = WALL.  사과는 한 번에 여러 개(기본 3 개) 놓인다.
* 위쪽에 목표 길이 표시.  반대 방향 키는 무시되고, 키를 누르지 않으면 현재 방향으로 계속 간다.
* 변형 (세션마다 무작위):
    apples     — 한 번에 놓이는 사과 개수가 1, 2, 4, 5 중 하나
    hud_bottom — 개수 표시가 아래쪽
"""
from __future__ import annotations

from collections import deque

from .base import CLEAR, FAIL, GOAL, HAZARD, PLAYER, POINT, WALL, G, Game, blank

START_LEN = 5
BASE_APPLES = 3
DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


class Snake(Game):
    name = "snake"
    FEATURES = ("apples", "hud_bottom")
    GOALS = (1, 2, 3, 4, 5)

    def setup(self) -> None:
        self.n_apples = int(self.rng.choice([1, 2, 4, 5])) if self.features["apples"] else BASE_APPLES
        self.target_len = START_LEN + self.goal

    def _inside(self, p) -> bool:
        return self.y0 < p[0] < self.y1 - 1 and 0 < p[1] < G - 1

    def reset(self) -> None:
        cy, cx = (self.y0 + self.y1) // 2, G // 2
        self.body = deque([(cy, cx - i) for i in range(START_LEN)])  # 0 번이 머리
        self.dir = (0, 1)
        self.eaten = 0
        self.apples: list[tuple[int, int]] = []
        for _ in range(self.n_apples):
            self._place_apple()

    def _place_apple(self) -> None:
        occupied = set(self.body) | set(self.apples)
        while True:
            p = (int(self.rng.integers(self.y0 + 1, self.y1 - 1)), int(self.rng.integers(1, G - 1)))
            if p not in occupied:
                self.apples.append(p)
                return

    def step(self, move, decide):
        if move is not None and (move[0] != -self.dir[0] or move[1] != -self.dir[1]):
            self.dir = move
        hy, hx = self.body[0]
        head = (hy + self.dir[0], hx + self.dir[1])
        grow = head in self.apples
        body_after = list(self.body) if grow else list(self.body)[:-1]
        if not self._inside(head) or head in body_after:
            return FAIL
        self.body.appendleft(head)
        if grow:
            self.eaten += 1
            if len(self.body) >= self.target_len:
                return CLEAR
            self.apples.remove(head)
            self._place_apple()
            return POINT
        self.body.pop()
        return None

    @property
    def progress(self) -> int:
        return self.eaten

    def roles(self):
        g = blank()
        g[self.y0, :] = g[self.y1 - 1, :] = WALL
        g[self.y0:self.y1, 0] = g[self.y0:self.y1, -1] = WALL
        for y, x in list(self.body)[1:]:
            g[y, x] = HAZARD
        hy, hx = self.body[0]
        g[hy, hx] = PLAYER
        for a in self.apples:
            g[a] = GOAL
        return g

    def hud_text(self) -> str:
        return str(self.target_len)

    # ---------------------------------------------------------------- 근접 보상 / 교과서 플레이 (BFS 최단 경로)
    def shaping_target(self):
        hy, hx = self.body[0]
        d = min(abs(hy - y) + abs(hx - x) for y, x in self.apples)
        return (self.eaten,), d

    def demo_action(self):
        blocked = set(list(self.body)[:-1])  # 꼬리는 이번 프레임에 빠진다
        start = self.body[0]
        goals = set(self.apples)
        prev = {start: None}
        q = deque([start])
        found = None
        while q:
            cur = q.popleft()
            if cur in goals:
                found = cur
                break
            for d in DIRS:
                nxt = (cur[0] + d[0], cur[1] + d[1])
                if nxt in prev or nxt in blocked or not self._inside(nxt):
                    continue
                if cur == start and d == (-self.dir[0], -self.dir[1]):
                    continue
                prev[nxt] = cur
                q.append(nxt)
        if found is not None:
            cur = found
            while prev[cur] != start:
                cur = prev[cur]
            move = (cur[0] - start[0], cur[1] - start[1])
        else:  # 경로가 없으면 안전한 아무 방향
            move = self.dir
            for d in DIRS:
                nxt = (start[0] + d[0], start[1] + d[1])
                if d != (-self.dir[0], -self.dir[1]) and nxt not in blocked and self._inside(nxt):
                    move = d
                    break
        return None if move == self.dir else move
