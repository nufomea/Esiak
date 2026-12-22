"""미로 탈출 (여러 세션을 numpy 로 한꺼번에 진행).

* 64×64 완전 미로: 폭 1칸 통로, 모든 통로 칸이 연결되고 고리가 없다 (시작점에서 탈출점까지 길이 하나).
  통로 칸 = 홀수 좌표 격자(32×32) + 그 사이를 뚫은 칸.  무작위 깊이 우선 탐색으로 만든다.
* 시작점·탈출점: 무작위 통로 칸 두 개, 두 점 사이 최단 경로 길이가 path_len 에 가장 가깝게 (난이도 = 경로 길이).
* 시야: 캐릭터 중심 9×9 (자기 위치는 항상 가운데).  미로 바깥은 벽.
* 관측 채널 5개 (9×9): [벽, 탈출점, 지나온 길, 막다른 길, 탈출로].  뒤의 셋은 안내 표시로, 모델이 지나가며
  시야로 밝혀낸 정보만으로 계산한다 (아직 못 본 칸은 열려 있다고 가정).  안내가 꺼진 세션(hint_prob)은 0.
    지나온 길: 한 번이라도 서 있었던 칸.
    막다른 길: 본 칸 중 세 면이 (본 벽 또는 막다른 칸) 인 통로 칸을 반복해서 채움 → 막힌 가지 전체.
    탈출로: 탈출점을 본 적이 있고, 현재 위치에서 탈출점까지의 길이 모두 본 칸이면 그 길 (완전 미로라 길은 하나).
* 키: 상, 하, 좌, 우 중 하나.  벽이면 제자리 (프레임은 지나감).
* 보상 (최종 결과만): 탈출 +1, 실패 −1.  최대 프레임 = 시작점→탈출점 최단 거리 × frame_mult(3).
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
N_CHANNELS = 5                                        # 벽, 탈출점, 지나온 길, 막다른 길, 탈출로
VIEW_DIM = N_CHANNELS * (2 * VIEW + 1) ** 2


@dataclass
class MazeConfig:
    size: int = 64
    path_len: int = 10
    frame_mult: float = 3.0           # 최대 프레임 = 최단 거리 × frame_mult
    exit_reward: float = 1.0
    timeout_penalty: float = 1.0
    hint_prob: float = 1.0            # 세션마다 안내 표시를 켤 확률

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


def toward_exit(dist: np.ndarray) -> np.ndarray:
    """(S, S) 각 통로 칸에서 탈출점 쪽 다음 칸의 행동 (탈출점·벽은 −1)."""
    S = dist.shape[0]
    out = np.full((S, S), -1, np.int8)
    pad = np.full((S + 2, S + 2), -1, np.int32)
    pad[1:-1, 1:-1] = dist
    for k, (dy, dx) in enumerate(MOVES):
        nb = pad[1 + dy:1 + dy + S, 1 + dx:1 + dx + S]
        out[(dist > 0) & (nb == dist - 1)] = k
    return out


class MazeEnv:
    def __init__(self, n: int, rng: np.random.Generator, cfg: MazeConfig | None = None):
        self.n, self.rng, self.cfg = n, rng, cfg or MazeConfig()
        S, P = self.cfg.size, VIEW
        T = S + 2 * P
        self.grid = np.ones((n, T, T), np.uint8)              # 바깥 VIEW 칸은 벽
        self.dist = np.zeros((n, S, S), np.int32)
        self.toward = np.zeros((n, S, S), np.int8)
        self.seen = np.ones((n, T, T), bool)                  # 바깥은 이미 본 벽
        self.visits = np.zeros((n, S, S), np.int32)
        self.dead = np.zeros((n, T, T), bool)
        self.route = np.zeros((n, T, T), bool)
        self.hint = np.ones(n, bool)
        self.pos = np.zeros((n, 2), np.int64)
        self.exit = np.zeros((n, 2), np.int64)
        self.cur = np.zeros(n, np.int64)
        self.start_dist = np.zeros(n, np.int64)
        self.limit = np.zeros(n, np.int64)
        self.frame = np.zeros(n, np.int64)
        self.done = np.zeros(n, bool)
        self.won = np.zeros(n, bool)
        self.last_frames = np.zeros(n, np.int64)
        self.reset(np.ones(n, bool))

    def reset(self, mask: np.ndarray) -> None:
        P, S = VIEW, self.cfg.size
        for i in np.flatnonzero(mask):
            g, s, e, d = make_session(self.rng, self.cfg)
            self.grid[i] = WALL
            self.grid[i, P:P + S, P:P + S] = g
            self.dist[i] = d
            self.toward[i] = toward_exit(d)
            self.seen[i] = True
            self.seen[i, P:P + S, P:P + S] = False
            self.visits[i] = 0
            self.dead[i] = False
            self.route[i] = False
            self.hint[i] = self.rng.random() < self.cfg.hint_prob
            self.pos[i], self.exit[i] = s, e
            self.cur[i] = self.start_dist[i] = d[tuple(s)]
            self.limit[i] = max(1, int(round(self.cfg.frame_mult * d[tuple(s)])))
            self.frame[i] = 0
        self._reveal(mask)

    def _window(self, arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """arr (n, S+2P, S+2P) 에서 idx 판의 시야 창 (k, 9, 9)."""
        w = 2 * VIEW + 1
        r = np.arange(w)
        y = self.pos[idx, 0][:, None, None] + r[None, :, None]
        x = self.pos[idx, 1][:, None, None] + r[None, None, :]
        return arr[idx[:, None, None], y, x]

    def _reveal(self, mask: np.ndarray) -> None:
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return
        w = 2 * VIEW + 1
        r = np.arange(w)
        y = self.pos[idx, 0][:, None, None] + r[None, :, None]
        x = self.pos[idx, 1][:, None, None] + r[None, None, :]
        self.seen[idx[:, None, None], y, x] = True
        self.visits[idx, self.pos[idx, 0], self.pos[idx, 1]] += 1
        self._update_hints(idx)

    def _update_hints(self, idx: np.ndarray) -> None:
        """막다른 길(아는 정보로 확실한 것만)과 탈출로 갱신.  막다른 칸은 정보가 늘수록 늘기만 한다."""
        idx = idx[self.hint[idx]]
        if len(idx) == 0:
            return
        seen, grid, dead = self.seen[idx], self.grid[idx], self.dead[idx]
        cand = seen & (grid == FLOOR)                 # 탈출점은 막다른 칸이 아님
        known_wall = seen & (grid == WALL)
        while True:
            blocked = known_wall | dead
            nb = np.zeros(blocked.shape, np.int8)
            nb[:, 1:-1, 1:-1] = (blocked[:, :-2, 1:-1].astype(np.int8) + blocked[:, 2:, 1:-1]
                                 + blocked[:, 1:-1, :-2] + blocked[:, 1:-1, 2:])
            new = cand & ~dead & (nb >= 3)
            if not new.any():
                break
            dead |= new
        self.dead[idx] = dead
        P = VIEW
        for j in idx:
            self.route[j] = False
            ey, ex = self.exit[j]
            if not self.seen[j, ey + P, ex + P]:
                continue
            y, x = self.pos[j]
            cells = [(y, x)]
            while (y, x) != (ey, ex):
                k = self.toward[j, y, x]
                y, x = y + MOVES[k, 0], x + MOVES[k, 1]
                cells.append((y, x))
            cy, cx = np.array(cells).T + P
            if self.seen[j, cy, cx].all():
                self.route[j, cy, cx] = True

    def obs(self) -> np.ndarray:
        """(n, 5, 9, 9) uint8: [벽, 탈출점, 지나온 길, 막다른 길, 탈출로]."""
        i = np.arange(self.n)
        S, P = self.cfg.size, VIEW
        win = self._window(self.grid, i)
        vis = np.zeros(self.seen.shape, bool)
        vis[:, P:P + S, P:P + S] = self.visits > 0
        h = self.hint[:, None, None]
        return np.stack([win == WALL, win == EXIT, self._window(vis, i) & h, self._window(self.dead, i) & h,
                         self._window(self.route, i) & h], 1).astype(np.uint8)

    def step(self, actions: np.ndarray) -> np.ndarray:
        c, i = self.cfg, np.arange(self.n)
        self.frame += 1
        target = self.pos + MOVES[actions]
        cell = self.grid[i, target[:, 0] + VIEW, target[:, 1] + VIEW]
        self.pos = np.where((cell != WALL)[:, None], target, self.pos)
        self.cur = self.dist[i, self.pos[:, 0], self.pos[:, 1]]
        self.won = self.cur == 0
        timeout = (self.frame >= self.limit) & ~self.won
        r = c.exit_reward * self.won - c.timeout_penalty * timeout
        self.done = self.won | timeout
        self.last_frames = self.frame.copy()
        live = ~self.done
        self._reveal(live)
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
