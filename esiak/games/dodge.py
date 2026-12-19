"""탄막 피하기: 상하좌우 벽에서 일직선으로 날아오는 탄을 피하며 코인을 모은다.

* 플레이어 = 2x2 PLAYER, 탄 = HAZARD, 코인 = GOAL, 벽 = WALL.  위쪽에 "모은 코인/목표 코인" 표시.
* 기본: 탄은 네 벽 중 하나에서 나와 직진하고 반대쪽 벽에 닿으면 사라진다.  탄에 맞으면 실패.
  코인 goal 개(기본 5)를 모으면 클리어.
* 변형 (세션마다 무작위):
    bounce     — 벽에서 튕기며 사라지지 않는 탄이 추가된다 (최대 4 개)
    diagonal   — 대각선으로 움직이는 탄이 추가된다
    teleport   — 3 프레임마다 3 칸씩 순간이동하는 탄이 추가된다
    inverted   — 탄에 맞으면 점수 +1 (맞은 탄은 사라짐), 코인을 먹으면 점수 −1.  점수가 음수가 되면 실패
    hud_bottom — 개수 표시가 아래쪽
"""
from __future__ import annotations

import numpy as np

from .base import CLEAR, FAIL, GOAL, HAZARD, PLAYER, POINT, WALL, G, Game, blank

SPAWN_PROB = 0.3
ALIGNED_PROB = 0.25      # 플레이어와 같은 행/열에서 나오는 탄
VARIANT_PROB = 0.3       # 변형 탄(대각선·순간이동)이 나올 확률
BOUNCE_PROB, MAX_BOUNCE = 0.1, 4
TELE_STEP = 3
P = 2  # 플레이어 크기


class Dodge(Game):
    name = "dodge"
    FEATURES = ("bounce", "diagonal", "teleport", "inverted", "hud_bottom")
    GOALS = (1, 2, 3, 4, 5)

    def reset(self) -> None:
        self.py, self.px = (self.y0 + self.y1) // 2 - 1, G // 2 - 1
        self.bullets: list[dict] = []
        self.score = 0
        self.t = 0
        self.serial = 0
        self._place_coin()

    # ---------------------------------------------------------------- 좌표
    def _inside(self, y: int, x: int) -> bool:
        return self.y0 < y < self.y1 - 1 and 0 < x < G - 1

    def _covers(self, py: int, px: int, y: int, x: int) -> bool:
        return py <= y < py + P and px <= x < px + P

    def _place_coin(self) -> None:
        while True:
            y, x = int(self.rng.integers(self.y0 + 1, self.y1 - 1)), int(self.rng.integers(1, G - 1))
            if not self._covers(self.py, self.px, y, x):
                self.coin = (y, x)
                return

    # ---------------------------------------------------------------- 탄
    def _spawn(self) -> None:
        rng, f = self.rng, self.features
        wall = int(rng.integers(4))  # 0 위, 1 아래, 2 왼쪽, 3 오른쪽
        lo_y, hi_y = self.y0 + 1, self.y1 - 2
        if wall < 2:
            x = self.px + int(rng.integers(P)) if rng.random() < ALIGNED_PROB else int(rng.integers(1, G - 1))
            y, vy, vx = (lo_y, 1, 0) if wall == 0 else (hi_y, -1, 0)
        else:
            y = self.py + int(rng.integers(P)) if rng.random() < ALIGNED_PROB else int(rng.integers(lo_y, hi_y + 1))
            x, vy, vx = (1, 0, 1) if wall == 2 else (G - 2, 0, -1)
        kind = "straight"
        n_bounce = sum(b["kind"] == "bounce" for b in self.bullets)
        if f["bounce"] and n_bounce < MAX_BOUNCE and rng.random() < BOUNCE_PROB:
            kind = "bounce"
        elif f["teleport"] and rng.random() < VARIANT_PROB:
            kind = "tele"
        if (f["diagonal"] and rng.random() < VARIANT_PROB) or kind == "bounce":
            side = int(rng.choice([-1, 1]))
            vy, vx = (vy, side) if vx == 0 else (side, vx)
        self.serial += 1
        self.bullets.append({"y": y, "x": x, "vy": vy, "vx": vx, "kind": kind, "c": 0, "id": self.serial})

    def _advance(self, bullets: list[dict]) -> list[dict]:
        out = []
        for b in bullets:
            b = dict(b)
            b["c"] += 1
            if b["kind"] == "tele":
                if b["c"] % TELE_STEP:
                    out.append(b)
                    continue
                k = TELE_STEP
            else:
                k = 1
            ny, nx = b["y"] + k * b["vy"], b["x"] + k * b["vx"]
            if b["kind"] == "bounce":
                if not (self.y0 < ny < self.y1 - 1):
                    b["vy"] = -b["vy"]
                    ny = b["y"] + b["vy"]
                if not (0 < nx < G - 1):
                    b["vx"] = -b["vx"]
                    nx = b["x"] + b["vx"]
            elif not self._inside(ny, nx):
                continue  # 벽에 닿으면 사라진다
            b["y"], b["x"] = ny, nx
            out.append(b)
        return out

    def _hits(self, py: int, px: int, bullets) -> list[dict]:
        return [b for b in bullets if self._covers(py, px, b["y"], b["x"])]

    # ---------------------------------------------------------------- 진행
    def _touch(self) -> str | None:
        """현재 위치에서 탄·코인 접촉 처리."""
        inv = self.features["inverted"]
        event = None
        hits = self._hits(self.py, self.px, self.bullets)
        if hits:
            if not inv:
                return FAIL
            ids = {b["id"] for b in hits}
            self.bullets = [b for b in self.bullets if b["id"] not in ids]
            self.score += len(hits)
            event = POINT
        if self._covers(self.py, self.px, *self.coin):
            self.score += -1 if inv else 1
            if self.score < 0:
                return FAIL
            self._place_coin()
            if not inv:
                event = POINT
        if self.score >= self.goal:
            return CLEAR
        return event

    def step(self, move, decide):
        self.t += 1
        if move is not None:
            self.py = int(np.clip(self.py + move[0], self.y0 + 1, self.y1 - 1 - P))
            self.px = int(np.clip(self.px + move[1], 1, G - 1 - P))
        e1 = self._touch()
        if e1 in (FAIL, CLEAR):
            return e1
        self.bullets = self._advance(self.bullets)
        if self.rng.random() < SPAWN_PROB:
            self._spawn()
        e2 = self._touch()
        return e2 or e1

    @property
    def progress(self) -> int:
        return self.score

    def roles(self):
        g = blank()
        g[self.y0, :] = g[self.y1 - 1, :] = WALL
        g[self.y0:self.y1, 0] = g[self.y0:self.y1, -1] = WALL
        g[self.coin] = GOAL
        for b in self.bullets:
            g[b["y"], b["x"]] = HAZARD
        g[self.py:self.py + P, self.px:self.px + P] = PLAYER
        return g

    def hud_text(self) -> str:
        return f"{self.score}/{self.goal}"

    # ---------------------------------------------------------------- 근접 보상 / 교과서 플레이
    def _dist(self, py, px, y, x) -> float:
        return abs(py + 0.5 - y) + abs(px + 0.5 - x)

    def shaping_target(self):
        if not self.features["inverted"]:
            return ("coin", self.score), self._dist(self.py, self.px, *self.coin)
        if not self.bullets:
            return None
        b = min(self.bullets, key=lambda b: self._dist(self.py, self.px, b["y"], b["x"]))
        return ("bullet", b["id"]), self._dist(self.py, self.px, b["y"], b["x"])

    def demo_action(self):
        inv = self.features["inverted"]
        f1 = self._advance(self.bullets)
        f2 = self._advance(f1)
        best, best_score = None, None
        for move in [None, (-1, 0), (1, 0), (0, -1), (0, 1)]:
            dy, dx = move or (0, 0)
            ny = int(np.clip(self.py + dy, self.y0 + 1, self.y1 - 1 - P))
            nx = int(np.clip(self.px + dx, 1, G - 1 - P))
            if not inv:
                danger = (len(self._hits(ny, nx, self.bullets)) + len(self._hits(ny, nx, f1))) * 100 \
                    + len(self._hits(ny, nx, f2)) * 10
                dist = self._dist(ny, nx, *self.coin)
            else:  # 코인은 피하고 가장 가까운 탄(다음 프레임 위치)으로
                danger = 100 * self._covers(ny, nx, *self.coin) * (self.score == 0) \
                    + 20 * self._covers(ny, nx, *self.coin)
                dist = min((self._dist(ny, nx, b["y"], b["x"]) for b in f1), default=0.0)
            score = danger + dist
            if best_score is None or score < best_score:
                best, best_score = move, score
        return best
