"""퐁: 플레이어 패들 vs 스크립트 상대 패들, goal 점 내기 (먼저 goal 점을 낸 쪽이 이긴다).

* 기본: 좌우 패들, 상/하 키로 조작, 오른쪽이 자신.  공 하나.  위쪽에 "왼쪽 점수:오른쪽 점수/목표" 표시.
* 공을 상대 뒤로 보내면 내 득점(POINT), 놓치면 상대 득점.  내가 goal 점이면 CLEAR, 상대가 goal 점이면 FAIL.
* 패들 가장자리로 받으면 공이 비스듬히 튄다.  상대는 3 프레임에 1 칸만 움직인다.
* 변형 (세션마다 무작위):
    vertical   — 위아래 패들, 좌/우 키로 조작 (게임판을 전치)
    mine_left  — 왼쪽(vertical 이면 위쪽) 패들이 자신
    multi_ball — 공 2~3 개
    boost      — 공이 내 패들에 닿을 때(또는 바로 전·후 프레임) 결정 키 → 그 공이 잠시 2 배 속도
    hud_bottom — 개수 표시가 아래쪽

내부는 정준 좌표 (m: 패들 이동 축, t: 공 진행 축, 상대 t=2, 나 t=T-3) 로 계산하고 그릴 때 변형을 씌운다.
"""
from __future__ import annotations

import numpy as np

from .base import CLEAR, FAIL, GOAL, HAZARD, PLAYER, POINT, WALL, G, Game, blank

PADDLE_H = 6
OPP_PERIOD = 3
BOOST_FRAMES = 12


class Pong(Game):
    name = "pong"
    FEATURES = ("vertical", "mine_left", "multi_ball", "boost", "hud_bottom")
    GOALS = (1, 2, 3)

    def setup(self) -> None:
        f = self.features
        rows = self.y1 - self.y0
        self.M, self.T = (G, rows) if f["vertical"] else (rows, G)
        self.me_t, self.opp_t = self.T - 3, 2
        self.n_balls = int(self.rng.integers(2, 4)) if f["multi_ball"] else 1

    def reset(self) -> None:
        self.score = self.opp_score = 0
        self.me = self.opp = self.M // 2 - PADDLE_H // 2  # 패들 위쪽 끝의 m
        self.t = 0
        self.last_decide = -10
        self.serial = 0
        self.balls = []
        for i in range(self.n_balls):
            self.balls.append(self._serve(toward_me=(i % 2 == 0)))

    def _serve(self, toward_me: bool = True) -> dict:
        self.serial += 1
        return {"m": int(self.rng.integers(self.M // 2 - 6, self.M // 2 + 6)), "t": self.T // 2,
                "vm": int(self.rng.choice([-1, 0, 1])), "vt": 1 if toward_me else -1,
                "boost": 0, "hit_t": -10, "id": self.serial}

    def _clamp(self, m: int) -> int:
        return int(np.clip(m, 1, self.M - 1 - PADDLE_H))

    @staticmethod
    def _deflect(offset: int) -> int:
        if offset <= 1:
            return -1
        if offset >= PADDLE_H - 2:
            return 1
        return 0

    def _move_axis(self, move) -> int:
        if move is None:
            return 0
        return move[1] if self.features["vertical"] else move[0]

    def step(self, move, decide):
        self.t += 1
        boost_on = self.features["boost"]
        if decide:
            self.last_decide = self.t
        self.me = self._clamp(self.me + self._move_axis(move))
        if decide and boost_on:  # 바로 전 프레임에 내 패들에 맞은 공도 가속
            for b in self.balls:
                if b["hit_t"] >= self.t - 1 and b["boost"] == 0:
                    b["boost"] = BOOST_FRAMES

        # 상대: 자기 쪽으로 오는 가장 가까운 공을 느리게 따라간다
        if self.t % OPP_PERIOD == 0:
            incoming = [b for b in self.balls if b["vt"] < 0] or self.balls
            b = min(incoming, key=lambda b: b["t"])
            center = self.opp + PADDLE_H // 2
            self.opp = self._clamp(self.opp + int(np.sign(b["m"] - center)))

        event = None
        for i, b in enumerate(self.balls):
            for _ in range(2 if b["boost"] > 0 else 1):
                res = self._advance(b, boost_on)
                if res is not None:
                    break
            b["boost"] = max(0, b["boost"] - 1)
            if res == "me":
                self.score += 1
                if self.score >= self.goal:
                    return CLEAR
                self.balls[i] = self._serve(toward_me=True)
                event = POINT
            elif res == "opp":
                self.opp_score += 1
                if self.opp_score >= self.goal:
                    return FAIL
                self.balls[i] = self._serve(toward_me=True)
        return event

    def _advance(self, b: dict, boost_on: bool) -> str | None:
        nm = b["m"] + b["vm"]
        if nm <= 0 or nm >= self.M - 1:
            b["vm"] = -b["vm"]
            nm = b["m"] + b["vm"]
        nt = b["t"] + b["vt"]
        if b["vt"] > 0 and nt == self.me_t and self.me <= nm < self.me + PADDLE_H:
            b["vt"] = -1
            b["vm"] = self._deflect(nm - self.me)
            b["hit_t"] = self.t
            if boost_on and self.last_decide >= self.t - 1:
                b["boost"] = BOOST_FRAMES
            nt = b["t"] + b["vt"]
        elif b["vt"] < 0 and nt == self.opp_t and self.opp <= nm < self.opp + PADDLE_H:
            b["vt"] = 1
            b["vm"] = int(self.rng.choice([-1, 0, 1]))  # 상대의 리턴 각도는 무작위 (반복 랠리 방지)
            b["boost"] = 0
            nt = b["t"] + b["vt"]
        b["m"], b["t"] = int(np.clip(nm, 1, self.M - 2)), nt
        if b["t"] <= 0:
            return "me"
        if b["t"] >= self.T - 1:
            return "opp"
        return None

    @property
    def progress(self) -> int:
        return self.score

    def roles(self):
        c = np.zeros((self.M, self.T), np.uint8)
        c[0, :] = c[-1, :] = WALL
        c[self.me:self.me + PADDLE_H, self.me_t] = PLAYER
        c[self.opp:self.opp + PADDLE_H, self.opp_t] = HAZARD
        for b in self.balls:
            c[b["m"], b["t"]] = GOAL
        if self.features["mine_left"]:
            c = c[:, ::-1]
        if self.features["vertical"]:
            c = c.T
        g = blank()
        g[self.y0:self.y1] = c
        return g

    def hud_text(self) -> str:
        left, right = (self.score, self.opp_score) if self.features["mine_left"] else (self.opp_score, self.score)
        return f"{left}:{right}/{self.goal}"

    # ---------------------------------------------------------------- 교과서 플레이 / 근접 보상
    def _incoming(self) -> dict | None:
        cands = [b for b in self.balls if b["vt"] > 0]
        return min(cands, key=lambda b: self.me_t - b["t"]) if cands else None

    def _intercept_m(self, b: dict) -> int:
        """공이 내 패들 t 에 도달할 때의 m (벽 반사 포함)."""
        m, t, vm = b["m"], b["t"], b["vm"]
        while t < self.me_t:
            nm = m + vm
            if nm <= 0 or nm >= self.M - 1:
                vm = -vm
                nm = m + vm
            m, t = nm, t + 1
        return m

    def shaping_target(self):
        b = self._incoming()
        if b is None:
            return None
        return (b["id"], b["hit_t"]), abs(self.me + PADDLE_H // 2 - b["m"])

    def demo_action(self):
        b = self._incoming()
        if b is not None:
            target = self._intercept_m(b)
            opp_center = self.opp + PADDLE_H // 2  # 상대 패들 반대쪽으로 꺾이도록 가장자리로 받는다
            offset = PADDLE_H - 1 if opp_center < self.M // 2 else 0
            desired = self._clamp(target - offset)
        else:
            desired = self._clamp(self.M // 2 - PADDLE_H // 2)
        d = int(np.sign(desired - self.me))
        if d == 0:
            return None
        return (0, d) if self.features["vertical"] else (d, 0)
