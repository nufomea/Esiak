import numpy as np
import torch

from esiak.pong4 import COL_ME, DOWN, PADDLE, RIGHT, ROW_ME, SPECIAL, UP, Pong4, PongConfig
from esiak.rl import Observer, RLConfig, bern, play, train
from esiak.vit import ACTION_DIM, ViT, ViTConfig


def keys(n, *pressed):
    k = np.zeros((n, 5), np.int64)
    for p in pressed:
        k[:, p] = 1
    return k


def test_simultaneous_keys_move_both_paddles():
    env = Pong4(2, np.random.default_rng(0))
    r0, b0 = env.me_r.copy(), env.me_b.copy()
    env.step(keys(2, DOWN, RIGHT))
    assert (env.me_r == r0 + 1).all() and (env.me_b == b0 + 1).all()
    env.step(keys(2, UP, DOWN))          # 상하 동시 → 제자리
    assert (env.me_r == r0 + 1).all()


def test_render_single_channel_and_ball_count():
    env = Pong4(64, np.random.default_rng(1))
    f = env.render()
    assert f.shape == (64, 32, 32) and set(np.unique(f)) <= {0.0, 1.0}
    nb = env.active.sum(1)
    assert nb.min() >= 1 and nb.max() <= 4 and len(set(nb)) > 1


def test_boost_only_near_my_paddle():
    env = Pong4(1, np.random.default_rng(0), PongConfig(min_balls=1, max_balls=1))
    env.x[0, 0], env.y[0, 0], env.vx[0, 0], env.vy[0, 0] = COL_ME - 2, env.me_r[0] + 2, -1, 0
    env.step(keys(1, SPECIAL))
    assert env.boost[0, 0] == PongConfig().boost_frames - 1
    x_before = env.x[0, 0]
    env.step(keys(1))
    assert x_before - env.x[0, 0] == 2   # 2배 속도
    env.x[0, 0], env.y[0, 0], env.boost[0, 0] = 16, 16, 0
    env.step(keys(1, SPECIAL))
    assert env.boost[0, 0] == 0


def test_rewards_score_win_restart_timeout():
    c = PongConfig(min_balls=1, max_balls=1, win_points=2, session_frames=50)
    env = Pong4(1, np.random.default_rng(0), c)
    # 내 득점: 공을 왼쪽 밖으로
    env.x[0, 0], env.y[0, 0], env.vx[0, 0], env.vy[0, 0] = 0, 16, -1, 0
    env.opp_l[0] = 25
    r = env.step(keys(1))
    assert np.isclose(r[0], 0.5 - 0.001) and env.score_me[0] == 1
    # 상대가 2점 → 패배(−1) + 재시작(−0.5) + 실점(−0.5)
    env.score_opp[0] = 1
    env.x[0, 0], env.y[0, 0], env.vx[0, 0], env.vy[0, 0] = 31, 3, 1, 0
    env.me_r[0] = 20
    r = env.step(keys(1))
    assert np.isclose(r[0], -0.5 - 1.0 - 0.5 - 0.001) and env.restarted[0] and not env.done[0]
    assert env.score_me[0] == 0 and env.score_opp[0] == 0
    # 시간 초과 −2
    env.frame[0] = 49
    env.x[0, 0], env.y[0, 0], env.vx[0, 0], env.vy[0, 0] = 16, 16, 1, 0
    r = env.step(keys(1))
    assert env.done[0] and not env.won[0] and np.isclose(r[0], -2.001)
    assert env.frame[0] == 0      # 새 세션


def test_win_ends_session():
    c = PongConfig(min_balls=1, max_balls=1, win_points=1)
    env = Pong4(1, np.random.default_rng(0), c)
    env.x[0, 0], env.y[0, 0], env.vx[0, 0], env.vy[0, 0] = 0, 16, -1, 0
    env.opp_l[0] = 25
    r = env.step(keys(1))
    assert env.done[0] and env.won[0] and np.isclose(r[0], 0.5 + 1.0 - 0.001)


def test_observer_trail_and_actions():
    o = Observer(1, 2, 8, 0.5)
    f = np.zeros((1, 32, 32), np.float32)
    f[0, 5, 5] = 1
    o.reset(np.ones(1, bool), f)
    g = np.zeros((1, 32, 32), np.float32)
    g[0, 5, 6] = 1
    o.push(g, keys(1, UP), np.zeros(1, bool))
    assert o.frames[0, 1, 5, 6] == 1 and o.frames[0, 1, 5, 5] == 0.5 and o.frames[0, 0, 5, 5] == 1
    assert o.actions[0, -1].tolist() == [1, 0, 0, 0, 0, 0] and o.actions[0, 0, 5] == 1
    o.push(g, keys(1), np.ones(1, bool))
    assert o.frames[0, 0].sum() == 0 and o.actions[0, :, 5].all()


def test_vit_and_bernoulli():
    m = ViT(ViTConfig(d_model=32, n_layers=1, n_heads=2))
    logits, v, h = m(torch.rand(3, 2, 32, 32), torch.zeros(3, 8, ACTION_DIM))
    assert logits.shape == (3, 5) and v.shape == (3,) and m.predict_frame(h, logits > 0).shape == (3, 1024)
    logp, ent = bern(torch.zeros(1, 5), torch.ones(1, 5))
    assert torch.isclose(logp, torch.tensor([5 * float(np.log(0.5))]), atol=1e-5).all()
    assert torch.isclose(ent, torch.tensor([5 * float(np.log(2))]), atol=1e-5).all()


def test_training_outputs(tmp_path):
    rc = RLConfig(out=str(tmp_path / "rl"), n_envs=4, rollout=32, minibatch=64, epochs=1, updates=2, eval_every=1,
                  eval_sessions=2, bin_sessions=1, video_sessions=1)
    vc = ViTConfig(d_model=32, n_layers=1, n_heads=2)
    pc = PongConfig(session_frames=30)
    hist = train(rc, vc, pc)
    for f in ("loss.png", "clear.png", "clear_frames.png", "play.gif", "metrics.json"):
        assert (tmp_path / "rl" / f).exists(), f
    assert hist["train"][-1]["update"] == 2 and hist["sessions"]
    hist = train(RLConfig(**{**rc.__dict__, "updates": 3, "video_sessions": 0}), vc, pc)
    assert hist["train"][-1]["update"] == 3


def test_ball_never_passes_through_or_overlaps_paddles():
    from esiak.pong4 import COL_OPP, ROW_OPP
    rng = np.random.default_rng(5)
    env = Pong4(128, rng)
    for t in range(1500):
        env.step(env.heuristic_keys() if t % 2 else rng.integers(0, 2, (128, 5)))
        a = env.active
        assert ((env.vx != 0) & (env.vy != 0) | ~a).all()
        for line, pos, u, w in ((COL_ME, env.me_r, env.x, env.y), (COL_OPP, env.opp_l, env.x, env.y),
                                (ROW_ME, env.me_b, env.y, env.x), (ROW_OPP, env.opp_t, env.y, env.x)):
            on = a & (u == line) & (w >= pos[:, None]) & (w < pos[:, None] + PADDLE)
            assert not on.any()


def test_paddle_moving_onto_ball_returns_it():
    env = Pong4(1, np.random.default_rng(0), PongConfig(min_balls=1, max_balls=1))
    env.me_r[0] = 10
    env.x[0, 0], env.y[0, 0], env.vx[0, 0], env.vy[0, 0] = COL_ME, 16, 1, 1   # 막대 줄에 있지만 막대 밖
    env.step(keys(1, DOWN))                                                  # 막대가 내려와 공을 덮음 → 받아침
    assert env.vx[0, 0] == -1 and env.hits[0] == 1


def test_curriculum_raises_level(tmp_path):
    rc = RLConfig(out=str(tmp_path / "c"), n_envs=8, rollout=64, minibatch=128, epochs=1, updates=2, eval_every=5,
                  eval_sessions=2, video_sessions=0, curriculum_window=2, curriculum_threshold=0.0)
    hist = train(rc, ViTConfig(d_model=32, n_layers=1, n_heads=2), PongConfig(session_frames=20))
    assert hist["level"] >= 2 and hist["sessions"][0]["level"] == 1


def test_cli_parse():
    from esiak.rl import parse
    rc, vc, pc = parse(["--curriculum", "false", "--patch", "16", "--opp_period", "3"])
    assert rc.curriculum is False and vc.patch == 16 and pc.opp_period == 3
