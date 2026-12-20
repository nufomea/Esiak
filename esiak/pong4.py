"""네 막대 퐁 (세션 여러 개를 numpy 로 한꺼번에 진행).

화면: 32×32 명도 채널 하나 (막대·공 = 1, 배경 = 0).
막대 4개 (길이 6): 오른쪽(열 30)·아래(행 30)가 나, 왼쪽(열 1)·위(행 1)가 상대.
  상/하 키 → 오른쪽 막대 위아래 이동, 좌/우 키 → 아래 막대 좌우 이동.  키는 동시에 여러 개 누를 수 있다.
  특수 키: 내 막대에서 2 픽셀 안에 있는 공을 12 프레임 동안 2배 속도로.
공: 세션마다 1~4개.  공이 오른쪽·아래 벽 밖으로 나가면 상대 득점, 왼쪽·위로 나가면 내 득점 → 그 공만 가운데에서 다시 서브.
  공은 항상 대각선(속도 성분 ±1)으로 움직인다.  막대에 맞으면 수직 성분이 뒤집히고, 막대 양 끝 2칸에 맞으면 평행 성분이
  그쪽 방향으로, 가운데에 맞으면 그대로.  공이 막대 줄에 있는데 막대가 움직여 덮어도 받아친 것으로 본다.
상대: opp_period(2) 프레임마다 자기 쪽으로 오는 가장 가까운 공의 도착 예상 위치로 막대를 한 칸씩 움직인다.
경기: 먼저 win_points(5)점이면 승리 → 세션 종료(클리어).  패배하면 점수만 0:0 으로 재시작하고 세션은 계속.
세션: session_frames(400) 프레임이 지나면 실패로 종료.

보상 (프레임마다 합산)
  내 득점 +0.5, 상대 득점 −0.5, 승리 +1, 패배 −1, 패배 후 재시작 −0.5, 받아치기 +0.2,
  프레임마다 −0.001, 시간 초과 −2 (다른 보상과 별도로 추가).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UP, DOWN, LEFT, RIGHT, SPECIAL = range(5)
N_KEYS = 5
KEY_NAMES = ["상", "하", "좌", "우", "특수"]
S = 32
PADDLE = 6
MAX_BALLS = 4
COL_ME, COL_OPP, ROW_ME, ROW_OPP = S - 2, 1, S - 2, 1


@dataclass
class PongConfig:
    win_points: int = 5
    session_frames: int = 400
    min_balls: int = 1
    max_balls: int = 4
    opp_period: int = 2
    opp_noise: float = 0.0
    boost_frames: int = 12
    boost_range: int = 2
    point_reward: float = 0.5
    win_reward: float = 1.0
    restart_penalty: float = 0.5
    hit_reward: float = 0.2
    step_penalty: float = 0.001
    timeout_penalty: float = 2.0


def _deflect(off: np.ndarray, v: np.ndarray) -> np.ndarray:
    """막대 맞은 위치 → 평행 성분.  양 끝 2칸이면 그쪽 방향, 가운데면 원래 방향 유지 (항상 ±1: 막대와 나란히 움직이지 않음)."""
    return np.where(off <= 1, -1, np.where(off >= PADDLE - 2, 1, np.where(v == 0, 1, v)))


class Pong4:
    def __init__(self, n: int, rng: np.random.Generator, cfg: PongConfig | None = None):
        self.n, self.rng, self.cfg = n, rng, cfg or PongConfig()
        B = MAX_BALLS
        self.active = np.zeros((n, B), bool)
        self.x, self.y = np.zeros((n, B), np.int64), np.zeros((n, B), np.int64)
        self.vx, self.vy = np.zeros((n, B), np.int64), np.zeros((n, B), np.int64)
        self.boost = np.zeros((n, B), np.int64)
        self.me_r, self.me_b = np.zeros(n, np.int64), np.zeros(n, np.int64)    # 오른쪽 막대 위끝 행, 아래 막대 왼끝 열
        self.opp_l, self.opp_t = np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.score_me, self.score_opp = np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.frame = np.zeros(n, np.int64)        # 세션 경과 프레임
        self.t = 0
        # 마지막 step 의 결과
        self.done = np.zeros(n, bool)
        self.won = np.zeros(n, bool)
        self.restarted = np.zeros(n, bool)
        self.hits = np.zeros(n, np.int64)
        self.points = np.zeros(n, np.int64)
        self.lost_points = np.zeros(n, np.int64)
        self.new_session(np.ones(n, bool))

    # ------------------------------------------------------------------ 초기화
    def new_session(self, mask: np.ndarray) -> None:
        k = int(mask.sum())
        if not k:
            return
        nb = self.rng.integers(self.cfg.min_balls, self.cfg.max_balls + 1, k)
        self.active[mask] = np.arange(MAX_BALLS)[None] < nb[:, None]
        self.frame[mask] = 0
        self.restart_match(mask)

    def restart_match(self, mask: np.ndarray) -> None:
        mid = S // 2 - PADDLE // 2
        for a in (self.me_r, self.me_b, self.opp_l, self.opp_t):
            a[mask] = mid
        self.score_me[mask] = 0
        self.score_opp[mask] = 0
        self._serve(mask[:, None] & self.active)

    def _serve(self, m: np.ndarray) -> None:
        k = int(m.sum())
        if not k:
            return
        self.x[m] = self.rng.integers(S // 2 - 3, S // 2 + 3, k)
        self.y[m] = self.rng.integers(S // 2 - 3, S // 2 + 3, k)
        self.vx[m] = self.rng.choice([-1, 1], k)
        self.vy[m] = self.rng.choice([-1, 1], k)
        self.boost[m] = 0

    # ------------------------------------------------------------------ 진행
    def step(self, keys: np.ndarray) -> np.ndarray:
        """keys (n, 5) 0/1 → 보상 (n,).  끝난 세션은 바로 새 세션으로 바뀐다 (결과는 done/won 에)."""
        c, n = self.cfg, self.n
        keys = keys.astype(bool)
        self.t += 1
        self.frame += 1
        hi = S - PADDLE
        self.me_r = np.clip(self.me_r - keys[:, UP] + keys[:, DOWN], 0, hi)
        self.me_b = np.clip(self.me_b - keys[:, LEFT] + keys[:, RIGHT], 0, hi)
        if self.t % c.opp_period == 0:
            self.opp_l = self._chase(self.opp_l, self.vx < 0, self.x - COL_OPP, self.y, self.vy)
            self.opp_t = self._chase(self.opp_t, self.vy < 0, self.y - ROW_OPP, self.x, self.vx)

        # 특수 키: 내 막대 근처 공 가속
        near_r = (np.abs(self.x - COL_ME) <= c.boost_range) & (self.y >= self.me_r[:, None] - c.boost_range) \
            & (self.y < self.me_r[:, None] + PADDLE + c.boost_range)
        near_b = (np.abs(self.y - ROW_ME) <= c.boost_range) & (self.x >= self.me_b[:, None] - c.boost_range) \
            & (self.x < self.me_b[:, None] + PADDLE + c.boost_range)
        fire = keys[:, SPECIAL, None] & self.active & (near_r | near_b)
        self.boost[fire] = c.boost_frames

        hits = np.zeros(n, np.int64)
        me_pt = np.zeros(n, np.int64)
        opp_pt = np.zeros(n, np.int64)
        for sub in range(2):
            mv = self.active & ((sub == 0) | (self.boost > 0))
            h, mp, op = self._advance(mv)
            hits += h
            me_pt += mp
            opp_pt += op
        self.boost = np.maximum(self.boost - 1, 0)

        self.score_me += me_pt
        self.score_opp += opp_pt
        won = self.score_me >= c.win_points
        lost = (self.score_opp >= c.win_points) & ~won
        timeout = (self.frame >= c.session_frames) & ~won
        r = (c.point_reward * (me_pt - opp_pt) + c.hit_reward * hits - c.step_penalty
             + c.win_reward * won - (c.win_reward + c.restart_penalty) * lost - c.timeout_penalty * timeout)
        self.hits, self.points, self.lost_points = hits, me_pt, opp_pt
        self.won, self.restarted = won, lost
        self.done = won | timeout
        self.restart_match(lost & ~self.done)
        self.new_session(self.done)
        return r.astype(np.float32)

    def _chase(self, pos, incoming, depth, along, v_along) -> np.ndarray:
        """상대 막대: 자기 쪽으로 오는 공 중 가장 가까운 것(depth 최소)의 도착 예상 위치를 향해 한 칸.
        opp_noise 확률로 예측 대신 공의 현재 위치를 쫓는다."""
        cand = incoming & self.active
        d = np.where(cand, depth, 10 ** 6)
        j = d.argmin(1)
        has = cand.any(1)
        i = np.arange(self.n)
        steps = np.maximum(d[i, j], 0)
        pred = np.clip(along[i, j] + v_along[i, j] * steps, 0, S - 1)
        target = np.where(self.rng.random(self.n) < self.cfg.opp_noise, along[i, j], pred)
        step = np.sign(target - (pos + PADDLE // 2)) * has
        return np.clip(pos + step, 0, S - PADDLE)

    def _advance(self, mv: np.ndarray):
        """mv 인 공을 한 칸 이동.  반환: 판별 (내 받아치기 수, 내 득점, 상대 득점)."""
        x, y, vx, vy = self.x, self.y, self.vx, self.vy
        sign = lambda: self.rng.choice([-1, 1], vx.shape)

        def on(col_or_row, pos, a, b):  # a 가 막대 줄 위치, b 가 막대 범위 안인가
            return (a == col_or_row) & (b >= pos[:, None]) & (b < pos[:, None] + PADDLE)

        nx, ny = x + vx, y + vy
        # 오른쪽(나)·왼쪽(상대): 다음 칸이 막대이거나, 이미 막대 줄에 있는 공을 막대가 덮은 경우
        hr = mv & (vx > 0) & (on(COL_ME, self.me_r, nx, ny) | on(COL_ME, self.me_r, x, y))
        hl = mv & (vx < 0) & (on(COL_OPP, self.opp_l, nx, ny) | on(COL_OPP, self.opp_l, x, y))
        hit_y = np.where(on(COL_ME, self.me_r, nx, ny), ny, y)
        vy = np.where(hr, _deflect(hit_y - self.me_r[:, None], vy), vy)
        vy = np.where(hl, sign(), vy)
        vx = np.where(hr, -1, np.where(hl, 1, vx))
        nx, ny = x + vx, y + vy
        # 아래(나)·위(상대)
        hb = mv & (vy > 0) & (on(ROW_ME, self.me_b, ny, nx) | on(ROW_ME, self.me_b, y, x))
        ht = mv & (vy < 0) & (on(ROW_OPP, self.opp_t, ny, nx) | on(ROW_OPP, self.opp_t, y, x))
        hit_x = np.where(on(ROW_ME, self.me_b, ny, nx), nx, x)
        vx = np.where(hb, _deflect(hit_x - self.me_b[:, None], vx), vx)
        vx = np.where(ht, sign(), vx)
        vy = np.where(hb, -1, np.where(ht, 1, vy))
        nx, ny = x + vx, y + vy
        # 모서리: 위·아래 막대에 튕긴 뒤의 칸이 옆 막대면 한 번 더 튕긴다
        hr2 = mv & (vx > 0) & on(COL_ME, self.me_r, nx, ny)
        hl2 = mv & (vx < 0) & on(COL_OPP, self.opp_l, nx, ny)
        vx = np.where(hr2, -1, np.where(hl2, 1, vx))
        hr |= hr2
        nx = x + vx
        # 막대 뒤(득점 구역)에서 들어오는 드문 경우까지: 도착 칸이 위·아래 막대면 세로 성분을 뒤집는다
        hb2 = mv & on(ROW_ME, self.me_b, ny, nx)
        ht2 = mv & on(ROW_OPP, self.opp_t, ny, nx)
        vy = np.where(hb2 | ht2, -vy, vy)
        ny = y + vy
        self.x, self.y = np.where(mv, nx, x), np.where(mv, ny, y)
        self.vx, self.vy = np.where(mv, vx, self.vx), np.where(mv, vy, self.vy)
        me_scores = mv & ((self.x < 0) | (self.y < 0))
        opp_scores = mv & ~me_scores & ((self.x > S - 1) | (self.y > S - 1))
        self._serve(me_scores | opp_scores)
        return (hr | hb).sum(1), me_scores.sum(1), opp_scores.sum(1)

    # ------------------------------------------------------------------ 화면
    def render(self) -> np.ndarray:
        """(n, 32, 32) float32, 막대·공 = 1."""
        f = np.zeros((self.n, S, S), np.float32)
        i = np.arange(self.n)[:, None]
        r = np.arange(PADDLE)[None]
        f[i, self.me_r[:, None] + r, COL_ME] = 1
        f[i, self.opp_l[:, None] + r, COL_OPP] = 1
        f[i, ROW_ME, self.me_b[:, None] + r] = 1
        f[i, ROW_OPP, self.opp_t[:, None] + r] = 1
        bi, bj = np.nonzero(self.active)
        f[bi, np.clip(self.y[bi, bj], 0, S - 1), np.clip(self.x[bi, bj], 0, S - 1)] = 1
        return f

    # ------------------------------------------------------------------ 기준 정책
    def heuristic_keys(self) -> np.ndarray:
        """간단한 스크립트: 각 막대가 자기 쪽으로 오는 가장 가까운 공의 도착 위치로 이동, 받아쳐 멀어지는 근처 공은 가속."""
        n = self.n
        keys = np.zeros((n, N_KEYS), np.int64)
        idx = np.arange(n)
        for col, pos, inc, depth, along, v_al, k_neg, k_pos, far in (
                ("r", self.me_r, self.vx > 0, self.x, self.y, self.vy, UP, DOWN, COL_ME),
                ("b", self.me_b, self.vy > 0, self.y, self.x, self.vx, LEFT, RIGHT, ROW_ME)):
            cand = inc & self.active
            d = np.where(cand, far - depth, 10 ** 6)
            j = d.argmin(1)
            steps = np.maximum(d[idx, j], 0)
            target = np.clip(along[idx, j] + v_al[idx, j] * steps, 0, S - 1)
            target = np.where(cand.any(1), target, S // 2)
            delta = target - (pos + PADDLE // 2)
            keys[:, k_neg] = delta < 0
            keys[:, k_pos] = delta > 0
        c = self.cfg
        away = self.active & (((np.abs(self.x - COL_ME) <= c.boost_range) & (self.vx < 0))
                              | ((np.abs(self.y - ROW_ME) <= c.boost_range) & (self.vy < 0)))
        keys[:, SPECIAL] = away.any(1)
        return keys
