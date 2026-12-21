import numpy as np
import torch

from esiak.maze import (DOWN, EXIT, FLOOR, LEFT, RIGHT, UP, VIEW, WALL, MazeConfig, MazeEnv, bfs, generate_maze,
                        make_session)
from esiak.maze_model import ACT_DIM, OBS_DIM, MazeModelConfig, MazeNet
from esiak.maze_rl import History, TrainConfig, parse, train


def test_perfect_maze_connected_and_acyclic():
    g = generate_maze(np.random.default_rng(0))
    floor = np.argwhere(g == FLOOR)
    d = bfs(g, tuple(floor[0]))
    assert ((g == FLOOR) == (d >= 0)).all()                     # 모두 연결
    # 고리 없음: 통로 칸 사이 인접 쌍(간선) 수 = 칸 수 − 1
    edges = ((g[:, :-1] == 0) & (g[:, 1:] == 0)).sum() + ((g[:-1] == 0) & (g[1:] == 0)).sum()
    assert edges == len(floor) - 1


def test_session_path_length():
    for L in (10, 37, 150):
        g, s, e, d = make_session(np.random.default_rng(L), MazeConfig(path_len=L))
        assert d[tuple(s)] == L and g[tuple(e)] == EXIT


def test_step_rewards_and_wall_block():
    env = MazeEnv(1, np.random.default_rng(0), MazeConfig(path_len=12))
    i = 0
    y, x = env.pos[0]
    # 막힌 방향 하나 찾기
    blocked = [k for k, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1)))
               if env.grid[0, y + dy + VIEW, x + dx + VIEW] == WALL]
    if blocked:
        r = env.step(np.array([blocked[0]]))
        assert (env.pos[0] == (y, x)).all() and np.isclose(r[0], -0.011)
    # 탈출점 쪽으로 한 칸 → 최소 기록 갱신 +0.1 (+ 새로 보인 칸)
    d0 = env.cur[0]
    for k, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        ny, nx = env.pos[0] + (dy, dx)
        if 0 <= ny < 64 and 0 <= nx < 64 and env.dist[0, ny, nx] == d0 - 1:
            r = env.step(np.array([k]))
            assert r[0] >= 0.1 - 1e-6 and env.best[0] == d0 - 1
            break
    # 되돌아가면 −0.01, 다시 오면 기록 갱신이 아니므로 0 (+새 칸 없음)
    for k, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        ny, nx = env.pos[0] + (dy, dx)
        if 0 <= ny < 64 and 0 <= nx < 64 and env.dist[0, ny, nx] == env.cur[0] + 1:
            back = k
            r = env.step(np.array([k]))
            assert np.isclose(r[0], -0.016, atol=1e-3)          # 멀어짐 + 재방문 + 프레임
            fwd = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}[back]
            r = env.step(np.array([fwd]))
            assert np.isclose(r[0], -0.006)                     # 재방문 + 프레임
            break


def test_exit_and_timeout():
    env = MazeEnv(1, np.random.default_rng(1), MazeConfig(path_len=1))
    for k, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        ny, nx = env.pos[0] + (dy, dx)
        if 0 <= ny < 64 and 0 <= nx < 64 and env.dist[0, ny, nx] == 0:
            r = env.step(np.array([k]))
            assert env.done[0] and env.won[0] and r[0] >= 1.1 + 599 / 600 - 0.001 - 1e-5
            break
    env = MazeEnv(1, np.random.default_rng(2), MazeConfig(path_len=30, max_frames=3))
    for _ in range(3):
        r = env.step(np.array([UP]))
    assert env.done[0] and not env.won[0] and r[0] <= -1 + 0.2 and env.frame[0] == 0


def test_obs_view_and_reveal_reward():
    env = MazeEnv(2, np.random.default_rng(3))
    o = env.obs()
    assert o.shape == (2, 2, 9, 9) and o[:, 0, VIEW, VIEW].sum() == 0     # 자기 칸은 통로
    assert env.seen[:, VIEW:VIEW + 64, VIEW:VIEW + 64].sum() > 0


def test_history_and_model():
    h = History(2, 16, 16)
    v = np.ones((2, 2, 9, 9), np.uint8)
    h.reset(np.ones(2, bool), v)
    assert h.obs[0, :-1, -1].all() and h.obs[0, -1, -1] == 0 and h.act[0, :, -1].all()
    h.push(v * 0, np.array([2, 3]), np.array([False, True]))
    assert h.act[0, -1, 2] == 1 and h.act[1, :, -1].all() and h.obs[1, -1, :-1].sum() == 0
    m = MazeNet(MazeModelConfig(d_model=32, n_layers=1, n_heads=2))
    lg, val, hid = m(torch.zeros(3, 16, OBS_DIM), torch.zeros(3, 16, ACT_DIM))
    assert lg.shape == (3, 4) and val.shape == (3,) and m.predict_view(hid, torch.tensor([0, 1, 2])).shape == (3, 162)


def test_train_outputs_and_curriculum(tmp_path):
    tc = TrainConfig(out=str(tmp_path / "m"), n_envs=8, batch=128, minibatch=64, epochs=1, updates=3, eval_every=1,
                     eval_sessions=2, bin_sessions=1, video_sessions=1, curriculum_window=2,
                     curriculum_threshold=0.0)
    hist = train(tc, MazeModelConfig(d_model=32, n_layers=1, n_heads=2), MazeConfig(path_len=4, max_frames=20))
    for f in ("loss.png", "clear.png", "clear_frames.png", "play.gif", "metrics.json"):
        assert (tmp_path / "m" / f).exists(), f
    assert hist["level"] > 4 and hist["sessions"]
    tc2, mc2, mz2 = parse(["--curriculum", "false", "--path_len", "20", "--d_model", "64"])
    assert tc2.curriculum is False and mz2.path_len == 20 and mc2.d_model == 64
