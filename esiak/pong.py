"""흑백 퐁 (여러 판을 numpy 로 한꺼번에 진행).

* 화면: S x S (기본 32x32) 흑백 이진 영상, 1 픽셀 = 1 칸.  오른쪽 패들(열 S-3)이 나, 왼쪽(열 2)이 상대, 공은 1 픽셀.
* 행동: 0 없음, 1 상, 2 하.  한 결정 = 한 프레임.
* 숨은 규칙 `inverted`: 켜지면 상/하 키가 뒤바뀐다.  세션 중간에 바뀔 수 있다 (적응·기억 시험용).
* 공을 상대 뒤로 보내면 +1, 놓치면 −1, 내 패들로 받아치면 +0.1.  점수가 나면 상대 패들 앞에서 내 쪽으로 다시 서브.
* 경기 (goal > 0): 먼저 goal 점을 낸 쪽이 이긴다 (내가 이기면 클리어).  max_frames 를 넘기면 실패로 끝.
  끝난 판은 바로 새 판으로 초기화되고, 그 프레임의 결과는 last_done / last_won 에 남는다.
* 교과서(데모) 정책: 공이 내 쪽으로 오면 도착 위치를 계산해 패들을 옮기고, 멀어지는 동안에는 가만히 있는다.
  누르는 키는 현재 규칙(inverted)에 맞게 고른다.  eps 확률로 무작위 키.
"""
from __future__ import annotations

import numpy as np

NOOP, UP, DOWN = 0, 1, 2
N_ACTIONS = 3
KEY_NAMES = ["없음", "상", "하"]

PADDLE = 6
OPP_PERIOD = 2      # 상대 패들은 2 프레임에 한 칸
HIT_REWARD = 0.1


class VecPong:
    def __init__(self, n: int, rng: np.random.Generator, size: int = 32, opp_period: int = OPP_PERIOD,
                 goal: int = 0, max_frames: int = 0):
        self.n, self.rng, self.S = n, rng, size
        self.opp_period, self.goal, self.max_frames = opp_period, goal, max_frames
        self.me_t, self.opp_t = size - 3, 2
        self.t = 0
        self.inverted = np.zeros(n, bool)
        self.me = np.zeros(n, np.int64)
        self.opp = np.zeros(n, np.int64)
        self.bm = np.zeros(n, np.int64)
        self.bt = np.zeros(n, np.int64)
        self.vm = np.zeros(n, np.int64)
        self.vt = np.zeros(n, np.int64)
        self.score_me = np.zeros(n, np.int64)
        self.score_opp = np.zeros(n, np.int64)
        self.frames = np.zeros(n, np.int64)
        self.last_done = np.zeros(n, bool)
        self.last_won = np.zeros(n, bool)
        self.reset(np.ones(n, bool))

    def reset(self, mask: np.ndarray) -> None:
        """mask 인 판을 새로 시작 (패들 가운데, 점수 0, 서브)."""
        mid = self.S // 2 - PADDLE // 2
        self.me[mask] = mid
        self.opp[mask] = mid
        self.score_me[mask] = 0
        self.score_opp[mask] = 0
        self.frames[mask] = 0
        self._serve(mask)

    # ------------------------------------------------------------------ 규칙
    def _serve(self, mask: np.ndarray) -> None:
        k = int(mask.sum())
        if k == 0:
            return
        S = self.S
        self.bm[mask] = self.rng.integers(S // 2 - 6, S // 2 + 6, k)
        self.bt[mask] = self.opp_t + 1
        self.vm[mask] = self.rng.integers(-1, 2, k)
        self.vt[mask] = 1

    def direction(self, keys: np.ndarray) -> np.ndarray:
        """키 → 패들 이동 (−1 위, +1 아래, 0), 현재 규칙 적용."""
        d = np.where(keys == UP, -1, np.where(keys == DOWN, 1, 0))
        return np.where(self.inverted, -d, d)

    def key_for(self, d: np.ndarray) -> np.ndarray:
        """원하는 이동 방향 → 눌러야 할 키 (현재 규칙 적용)."""
        d = np.where(self.inverted, -d, d)
        return np.where(d < 0, UP, np.where(d > 0, DOWN, NOOP))

    def step(self, keys: np.ndarray) -> np.ndarray:
        S, P = self.S, PADDLE
        self.t += 1
        self.me = np.clip(self.me + self.direction(keys), 0, S - P)
        if self.t % self.opp_period == 0:
            self.opp = np.clip(self.opp + np.sign(self.bm - (self.opp + P // 2)), 0, S - P)

        nm = self.bm + self.vm
        out = (nm < 0) | (nm > S - 1)
        self.vm = np.where(out, -self.vm, self.vm)
        nm = self.bm + self.vm
        nt = self.bt + self.vt
        reward = np.zeros(self.n, np.float32)

        hit_me = (self.vt > 0) & (nt == self.me_t) & (nm >= self.me) & (nm < self.me + P)
        off = nm - self.me
        self.vm = np.where(hit_me, np.where(off <= 1, -1, np.where(off >= P - 2, 1, 0)), self.vm)
        self.vt = np.where(hit_me, -1, self.vt)
        reward += HIT_REWARD * hit_me

        hit_opp = (self.vt < 0) & (nt == self.opp_t) & (nm >= self.opp) & (nm < self.opp + P)
        self.vm = np.where(hit_opp, self.rng.integers(-1, 2, self.n), self.vm)
        self.vt = np.where(hit_opp, 1, self.vt)

        nt = np.where(hit_me | hit_opp, self.bt + self.vt, nt)
        self.bm, self.bt = nm, nt
        win, lose = self.bt <= 0, self.bt >= S - 1
        reward += win.astype(np.float32) - lose.astype(np.float32)
        self._serve(win | lose)
        self.frames += 1
        self.score_me += win
        self.score_opp += lose
        self.last_won = (self.goal > 0) & (self.score_me >= self.goal)
        self.last_done = self.last_won | ((self.goal > 0) & (self.score_opp >= self.goal))
        if self.max_frames:
            self.last_done |= self.frames >= self.max_frames
        self.reset(self.last_done)
        return reward

    # ------------------------------------------------------------------ 화면
    def obs(self) -> np.ndarray:
        """(n, S, S) uint8, 0/1."""
        S, P = self.S, PADDLE
        f = np.zeros((self.n, S, S), np.uint8)
        idx = np.arange(self.n)
        rows = np.arange(P)
        f[idx[:, None], self.me[:, None] + rows, self.me_t] = 1
        f[idx[:, None], self.opp[:, None] + rows, self.opp_t] = 1
        f[idx, np.clip(self.bm, 0, S - 1), np.clip(self.bt, 0, S - 1)] = 1
        return f

    # ------------------------------------------------------------------ 교과서 정책
    def intercept(self) -> np.ndarray:
        """공이 내 패들 열에 닿을 때의 행 (벽 반사 포함)."""
        S = self.S
        steps = np.maximum(self.me_t - self.bt, 0)
        p = (self.bm + self.vm * steps) % (2 * (S - 1))
        return np.where(p > S - 1, 2 * (S - 1) - p, p)

    def demo_intent(self) -> np.ndarray:
        """원하는 이동 방향 (−1, 0, +1).  공이 멀어지는 동안은 0."""
        target = np.clip(self.intercept() - PADDLE // 2, 0, self.S - PADDLE)
        d = np.sign(target - self.me)
        return np.where(self.vt > 0, d, 0)


def generate_sessions(n: int, T: int, rng: np.random.Generator, size: int = 32, eps: float = 0.1,
                      flip_prob: float = 0.5, flip_range: tuple[float, float] = (0.25, 0.75)) -> dict:
    """교과서 정책으로 n 개 세션(길이 T 결정)을 만든다.

    반환 (모두 numpy):
      frames  (n, T+1, S, S) uint8 — frames[:, t] 를 보고 keys[:, t] 를 누른 뒤 frames[:, t+1] 이 나온다
      keys    (n, T) int64     — 교과서가 누른 키
      intent  (n, T) int64     — 교과서가 원한 이동 방향 (무작위 키 이전)
      inverted(n, T) bool      — 그 결정 때의 규칙
      flip_t  (n,) int64       — 규칙이 바뀐 결정 번호 (없으면 −1)
      reward  (n, T) float32
    """
    env = VecPong(n, rng, size)
    env.inverted[:] = rng.random(n) < 0.5
    flip_t = np.where(rng.random(n) < flip_prob,
                      rng.integers(int(T * flip_range[0]), int(T * flip_range[1]), n), -1)
    frames = np.zeros((n, T + 1, size, size), np.uint8)
    keys = np.zeros((n, T), np.int64)
    intent = np.zeros((n, T), np.int64)
    inv = np.zeros((n, T), bool)
    reward = np.zeros((n, T), np.float32)
    frames[:, 0] = env.obs()
    for t in range(T):
        env.inverted ^= flip_t == t
        d = env.demo_intent()
        k = env.key_for(d)
        rand = rng.random(n) < eps
        k = np.where(rand, rng.integers(0, N_ACTIONS, n), k)
        intent[:, t], keys[:, t], inv[:, t] = d, k, env.inverted
        reward[:, t] = env.step(k)
        frames[:, t + 1] = env.obs()
    return dict(frames=frames, keys=keys, intent=intent, inverted=inv, flip_t=flip_t, reward=reward)
