import numpy as np
import torch

from esiak.maze import (EXIT, FLOOR, MOVES, UP, VIEW, VIEW_DIM, WALL, MazeConfig, MazeEnv, bfs, generate_maze,
                        make_session)
from esiak.maze_model import ACT_DIM, OBS_DIM, MazeModelConfig, MazeNet
from esiak.maze_rl import History, TrainConfig, parse, top_p_sample, train


def test_perfect_maze_connected_and_acyclic():
    g = generate_maze(np.random.default_rng(0))
    floor = np.argwhere(g == FLOOR)
    d = bfs(g, tuple(floor[0]))
    assert ((g == FLOOR) == (d >= 0)).all()                     # 모두 연결
    edges = ((g[:, :-1] == 0) & (g[:, 1:] == 0)).sum() + ((g[:-1] == 0) & (g[1:] == 0)).sum()
    assert edges == len(floor) - 1                              # 고리 없음


def test_session_path_length():
    for L in (10, 37, 150):
        g, s, e, d = make_session(np.random.default_rng(L), MazeConfig(path_len=L))
        assert d[tuple(s)] == L and g[tuple(e)] == EXIT


def _key(env, j, closer=True):
    """판 j 에서 탈출점 쪽(closer) 또는 반대쪽 통로로 가는 키 (없으면 None)."""
    y, x = env.pos[j]
    for k, (dy, dx) in enumerate(MOVES):
        ny, nx = y + dy, x + dx
        if 0 <= ny < 64 and 0 <= nx < 64 and env.dist[j, ny, nx] >= 0:
            if env.dist[j, ny, nx] == env.cur[j] + (-1 if closer else 1):
                return k
    return None


def test_rewards_only_final_and_frame_limit():
    env = MazeEnv(1, np.random.default_rng(0), MazeConfig(path_len=12))
    assert env.limit[0] == 3 * env.start_dist[0]
    y, x = env.pos[0]
    blocked = [k for k, (dy, dx) in enumerate(MOVES) if env.grid[0, y + dy + VIEW, x + dx + VIEW] == WALL]
    if blocked:
        r = env.step(np.array([blocked[0]]))
        assert (env.pos[0] == (y, x)).all() and r[0] == 0.0      # 벽 충돌: 제자리, 감점 없음
    while True:                                                  # 최단 경로로 탈출: 중간 보상 0, 마지막 +1
        r = env.step(np.array([_key(env, 0)]))
        if env.done[0]:
            break
        assert r[0] == 0.0
    assert env.won[0] and r[0] == 1.0
    env = MazeEnv(1, np.random.default_rng(2), MazeConfig(path_len=10))
    for _ in range(int(env.limit[0])):
        k = _key(env, 0, closer=False)
        r = env.step(np.array([UP if k is None else k]))
    assert env.done[0] and not env.won[0] and r[0] == -1.0 and env.frame[0] == 0


def test_hints_only_from_revealed_info():
    env = MazeEnv(16, np.random.default_rng(3), MazeConfig(path_len=8, frame_mult=50))
    rng = np.random.default_rng(0)
    P = VIEW
    saw_route = saw_dead = False
    for _ in range(120):
        env.step(rng.integers(0, 4, 16))
        o = env.obs()
        assert o.shape == (16, 5, 9, 9) and o[:, 2, VIEW, VIEW].all()          # 지금 칸은 지나온 길
        assert not (env.dead & ~env.seen).any()                               # 못 본 칸은 표시 안 함
        assert not (env.route & ~env.seen).any()
        saw_dead |= bool(env.dead.any())
        for j in range(16):
            ey, ex = env.exit[j]
            assert not env.dead[j, ey + P, ex + P]
            if env.route[j].any():
                saw_route = True
                assert env.seen[j, ey + P, ex + P] and env.route[j].sum() == env.cur[j] + 1
            # 탈출점까지의 길 위 막다른 표시는 지금 서 있는 막힌 가지(앞부분)에만
            y, x = env.pos[j]
            flags = []
            while (y, x) != (ey, ex):
                flags.append(env.dead[j, y + P, x + P])
                k = env.toward[j, y, x]
                y, x = y + MOVES[k, 0], x + MOVES[k, 1]
            f = np.array(flags, bool)
            if (~f).any():
                assert not f[int(np.argmax(~f)):].any()
    assert saw_route and saw_dead


def test_hint_off():
    env = MazeEnv(4, np.random.default_rng(4), MazeConfig(hint_prob=0.0))
    env.step(np.zeros(4, np.int64))
    assert env.obs()[:, 2:].sum() == 0 and env.obs()[:, 0].sum() > 0


def test_top_p():
    lg = torch.log(torch.tensor([[0.85, 0.1, 0.04, 0.01]] * 2000))
    k = top_p_sample(lg, 0.9, torch.Generator().manual_seed(0))
    assert set(k.tolist()) <= {0, 1} and 0.85 < (k == 0).float().mean() < 0.95


def test_history_and_model():
    h = History(2, 16, 16)
    v = np.ones((2, 5, 9, 9), np.uint8)
    h.reset(np.ones(2, bool), v)
    assert h.obs[0, :-1, -1].all() and h.obs[0, -1, -1] == 0 and h.act[0, :, -1].all()
    h.push(v * 0, np.array([2, 3]), np.array([False, True]))
    assert h.act[0, -1, 2] == 1 and h.act[1, :, -1].all() and h.obs[1, -1, :-1].sum() == 0
    m = MazeNet(MazeModelConfig(d_model=32, n_layers=1, n_heads=2))
    lg, val, hid = m(torch.zeros(3, 16, OBS_DIM), torch.zeros(3, 16, ACT_DIM))
    assert lg.shape == (3, 4) and val.shape == (3,) and m.predict_view(hid, torch.tensor([0, 1, 2])).shape == (3, VIEW_DIM)


def test_train_outputs_and_curriculum(tmp_path):
    tc = TrainConfig(out=str(tmp_path / "m"), n_envs=8, batch=128, minibatch=64, epochs=1, updates=3, eval_every=1,
                     eval_sessions=2, bin_sessions=1, video_sessions=1, curriculum_window=2,
                     curriculum_threshold=0.0)
    hist = train(tc, MazeModelConfig(d_model=32, n_layers=1, n_heads=2), MazeConfig(path_len=4))
    for f in ("loss.png", "clear.png", "clear_frames.png", "play.gif", "metrics.json"):
        assert (tmp_path / "m" / f).exists(), f
    assert hist["level"] > 4 and hist["sessions"]
    tc2, mc2, mz2 = parse(["--curriculum", "false", "--path_len", "20", "--d_model", "64", "--hint_prob", "0.5"])
    assert tc2.curriculum is False and mz2.path_len == 20 and mc2.d_model == 64 and mz2.hint_prob == 0.5
