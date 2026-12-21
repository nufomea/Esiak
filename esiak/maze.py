"""미로 탈출 (여러 세션을 numpy 로 한꺼번에 진행).

* 64×64 완전 미로: 폭 1칸 통로, 모든 통로 칸이 연결되고 고리가 없다 (시작점에서 탈출점까지 길이 하나).
  통로 칸 = 홀수 좌표 격자(32×32) + 그 사이를 뚫은 칸.  무작위 깊이 우선 탐색으로 만든다.
* 시작점·탈출점: 무작위 통로 칸 두 개, 두 점 사이 최단 경로 길이가 path_len 에 가장 가깝게 (난이도 = 경로 길이).
* 시야: 캐릭터 중심 9×9 (자기 위치는 항상 가운데).  칸 값: 통로 0, 벽 1, 탈출점 2.  미로 바깥은 벽.
* 키: 상, 하, 좌, 우 중 하나.  벽이면 제자리 (프레임은 지나감).
* 보상
    탈출점 도달 +1 + 남은 프레임 비율 (600 − 사용 프레임)/600 → 빨리 탈출할수록 최대 2 (세션 종료, 클리어)
    시야에 처음 들어온 미로 안 칸마다 +0.001
    탈출점까지의 길 거리(최단 경로)가 이번 세션 최소 기록을 갱신하면 +0.1
    길 거리가 직전보다 멀어지면 −0.01
    벽에 부딪혀 제자리면 −0.01
    이미 지나온 칸으로 이동하면 −0.005 (앞뒤 반복 방지, 탐험 유도)
    매 프레임 −0.001 (새 칸 1칸 공개와 상쇄 → 탐험하거나 탈출로로 가야 이득)
    max_frames(600) 프레임이 지나면 −1 (세션 종료, 실패)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

UP, DOWN, LEFT, RIGHT = range(4)
N_ACTIONS = 4
MOVES = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])   # (dy, dx)
FLOOR, WALL, EXIT = 0, 1, 2
VIEW = 4                                              # 시야 반경 → 9×9
VIEW_DIM = 2 * (2 * VIEW + 1) ** 2                    # 벽·탈출점 두 채널


@dataclass
class MazeConfig:
    size: int = 64
    path_len: int = 10
    max_frames: int = 600
    exit_reward: float = 1.0
    speed_reward: float = 1.0          # 탈출 시 × 남은 프레임 비율
    bump_penalty: float = 0.01
    revisit_penalty: float = 0.005
    step_penalty: float = 0.001
    reveal_reward: float = 0.001
    closer_reward: float = 0.1
    farther_penalty: float = 0.01
    timeout_penalty: float = 1.0


def generate_maze(rng: np.random.Generator, size: int = 64) -> np.ndarray:
    """(size, size) uint8, 벽 1 / 통로 0.  홀수 좌표가 방, 무작위 DFS 로 사이 벽을 뚫는다."""
    g = np.ones((size, size), np.uint8)
    n = (size - 1) // 2 + (1 if size % 2 == 0 else 0)  # 방 개수 (한 변): 64 → 32 (좌표 1, 3, …, 63)
    coords = [1 + 2 * i for i in range(n) if 1 + 2 * i < size]
    n = len(coords)
    seen = np.zeros((n, n), bool)
    stack = [(int(rng.integers(n)), int(rng.integers(n)))]
    seen[stack[0]] = True
    g[coords[stack[0][0]], coords[stack[0][1]]] = 0
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))
    while stack:
        i, j = stack[-1]
        nbrs = [(i + di, j + dj) for di, dj in dirs if 0 <= i + di < n and 0 <= j + dj < n and not seen[i + di, j + dj]]
        if not nbrs:
            stack.pop()
            continue
        a, b = nbrs[int(rng.integers(len(nbrs)))]
        seen[a, b] = True
        g[coords[a], coords[b]] = 0
        g[(coords[i] + coords[a]) // 2, (coords[j] + coords[b]) // 2] = 0
        stack.append((a, b))
    return g


def bfs(grid: np.ndarray, src: tuple[int, int]) -> np.ndarray:
    """통로 칸의 src 로부터 걸음 수 (벽 −1)."""
    H, W = grid.shape
    d = np.full((H, W), -1, np.int32)
    d[src] = 0
    q = deque([src])
    while q:
        y, x = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and grid[ny, nx] != WALL and d[ny, nx] < 0:
                d[ny, nx] = d[y, x] + 1
                q.append((ny, nx))
    return d


def make_session(rng: np.random.Generator, cfg: MazeConfig):
    """미로, 시작점, 탈출점, 탈출점까지 거리 지도.  시작점에서 path_len 에 가장 가까운 거리의 칸을 탈출점으로."""
    g = generate_maze(rng, cfg.size)
    floor = np.argwhere(g == FLOOR)
    best = None
    for _ in range(8):
        s = tuple(floor[rng.integers(len(floor))])
        d = bfs(g, s)
        diff = np.where(d > 0, np.abs(d - cfg.path_len), 10 ** 9)
        m = diff.min()
        if best is None or m < best[0]:
            cands = np.argwhere(diff == m)
            best = (m, s, tuple(cands[rng.integers(len(cands))]))
        if m == 0:
            break
    _, s, e = best
    g[e] = EXIT
    return g, np.array(s), np.array(e), bfs(g, e)


class MazeEnv:
    def __init__(self, n: int, rng: np.random.Generator, cfg: MazeConfig | None = None):
        self.n, self.rng, self.cfg = n, rng, cfg or MazeConfig()
        S, P = self.cfg.size, VIEW
        self.grid = np.ones((n, S + 2 * P, S + 2 * P), np.uint8)    # 바깥 VIEW 칸은 벽
        self.dist = np.zeros((n, S, S), np.int32)
        self.seen = np.ones((n, S + 2 * P, S + 2 * P), bool)       # 바깥은 이미 본 것으로 (보상 없음)
        self.visits = np.zeros((n, S, S), np.int32)
        self.pos = np.zeros((n, 2), np.int64)
        self.exit = np.zeros((n, 2), np.int64)
        self.best = np.zeros(n, np.int64)
        self.cur = np.zeros(n, np.int64)
        self.start_dist = np.zeros(n, np.int64)
        self.frame = np.zeros(n, np.int64)
        self.done = np.zeros(n, bool)
        self.won = np.zeros(n, bool)
        self.reset(np.ones(n, bool))

    def reset(self, mask: np.ndarray) -> None:
        P, S = VIEW, self.cfg.size
        for i in np.flatnonzero(mask):
            g, s, e, d = make_session(self.rng, self.cfg)
            self.grid[i] = WALL
            self.grid[i, P:P + S, P:P + S] = g
            self.dist[i] = d
            self.seen[i] = True
            self.seen[i, P:P + S, P:P + S] = False
            self.visits[i] = 0
            self.pos[i], self.exit[i] = s, e
            self.cur[i] = self.best[i] = self.start_dist[i] = d[tuple(s)]
            self.frame[i] = 0
        self._reveal(mask)

    def _window(self, arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """arr (n, S+2P, S+2P) 에서 idx 판의 시야 창 (k, 9, 9)."""
        w = 2 * VIEW + 1
        r = np.arange(w)
        y = self.pos[idx, 0][:, None, None] + r[None, :, None]
        x = self.pos[idx, 1][:, None, None] + r[None, None, :]
        return arr[idx[:, None, None], y, x]

    def _reveal(self, mask: np.ndarray) -> np.ndarray:
        idx = np.flatnonzero(mask)
        new = np.zeros(self.n, np.int64)
        if len(idx) == 0:
            return new
        win = self._window(self.seen, idx)
        new[idx] = (~win).sum((1, 2))
        w = 2 * VIEW + 1
        r = np.arange(w)
        y = self.pos[idx, 0][:, None, None] + r[None, :, None]
        x = self.pos[idx, 1][:, None, None] + r[None, None, :]
        self.seen[idx[:, None, None], y, x] = True
        self.visits[idx, self.pos[idx, 0], self.pos[idx, 1]] += 1
        return new

    def obs(self) -> np.ndarray:
        """(n, 2, 9, 9) uint8: [벽, 탈출점]."""
        win = self._window(self.grid, np.arange(self.n))
        return np.stack([win == WALL, win == EXIT], 1).astype(np.uint8)

    def step(self, actions: np.ndarray) -> np.ndarray:
        c, i = self.cfg, np.arange(self.n)
        self.frame += 1
        target = self.pos + MOVES[actions]
        cell = self.grid[i, target[:, 0] + VIEW, target[:, 1] + VIEW]
        bump = cell == WALL
        self.pos = np.where(~bump[:, None], target, self.pos)
        d = self.dist[i, self.pos[:, 0], self.pos[:, 1]]
        revisit = ~bump & (self.visits[i, self.pos[:, 0], self.pos[:, 1]] > 0)
        r = -c.revisit_penalty * revisit + c.reveal_reward * self._reveal(np.ones(self.n, bool))
        r += c.closer_reward * (d < self.best) - c.farther_penalty * (d > self.cur)
        self.best = np.minimum(self.best, d)
        self.cur = d
        self.won = d == 0
        timeout = (self.frame >= c.max_frames) & ~self.won
        r += c.exit_reward * self.won - c.timeout_penalty * timeout - c.bump_penalty * bump - c.step_penalty
        r += c.speed_reward * self.won * (c.max_frames - self.frame) / c.max_frames
        self.done = self.won | timeout
        self.last_frames = self.frame.copy()
        self.reset(self.done)
        return r.astype(np.float32)

    # ------------------------------------------------------------------ 기준 정책
    def wall_follower(self, heading: np.ndarray) -> np.ndarray:
        """오른손 법칙 (완전 미로는 반드시 탈출).  heading: 현재 진행 방향 (갱신해서 돌려줌 → (keys, heading))."""
        right_of = np.array([RIGHT, LEFT, UP, DOWN])     # 상→우, 하→좌, 좌→상, 우→하
        left_of = np.array([LEFT, RIGHT, DOWN, UP])
        back = np.array([DOWN, UP, RIGHT, LEFT])
        i = np.arange(self.n)
        keys = back[heading].copy()
        for cand in (left_of[heading], heading, right_of[heading])[::-1]:
            t = self.pos + MOVES[cand]
            free = self.grid[i, t[:, 0] + VIEW, t[:, 1] + VIEW] != WALL
            keys = np.where(free & (keys == back[heading]), cand, keys)
        return keys
