import numpy as np
import torch

from esiak.pong import UP, VecPong
from esiak.rl import History, RLConfig, evaluate, train
from esiak.vit import START, ViTConfig, ViTPolicy


def test_match_ends_at_goal_and_resets():
    env = VecPong(4, np.random.default_rng(0), goal=1, opp_period=3)
    done_seen = False
    for _ in range(400):
        env.step(np.full(4, UP))   # 계속 위로만 → 곧 실점
        if env.last_done.any():
            done_seen = True
            i = np.flatnonzero(env.last_done)[0]
            assert not env.last_won[i]
            assert env.score_me[i] == 0 and env.score_opp[i] == 0 and env.frames[i] == 0
            break
    assert done_seen


def test_max_frames_ends_match():
    env = VecPong(2, np.random.default_rng(0), goal=100, max_frames=5)
    for _ in range(4):
        env.step(np.zeros(2, int))
        assert not env.last_done.any()
    env.step(np.zeros(2, int))
    assert env.last_done.all() and not env.last_won.any()


def test_history_push_and_reset():
    h = History(2, 3, 2, 32)
    obs = np.ones((2, 32, 32), np.uint8)
    h.push(obs, None)
    h.push(obs * 0, np.array([1, 2]), done=np.array([False, True]))
    assert h.actions.tolist() == [[START, 1], [START, START]]
    assert h.frames[0, -2].sum() == 1024 and h.frames[1, :-1].sum() == 0


def test_vit_shapes_and_time_layout():
    cfg = ViTConfig(patch=8, d_model=32, n_layers=1, n_heads=2)
    m = ViTPolicy(cfg)
    logits, v = m(torch.zeros(5, 4, 32, 32, dtype=torch.uint8), torch.full((5, 4), START))
    assert logits.shape == (5, 3) and v.shape == (5,)
    assert m.frame_time.tolist() == [3, 2, 1, 0] and m.action_time.tolist() == [4, 3, 2, 1]


def test_ppo_short_run(tmp_path):
    cfg = RLConfig(out=str(tmp_path / "rl"), n_envs=4, rollout=16, minibatch=32, epochs=1, updates=2,
                   eval_every=1, eval_episodes=2, max_frames=60)
    vc = ViTConfig(d_model=32, n_layers=1, n_heads=2)
    hist = train(cfg, vc)
    assert hist["eval"][-1]["update"] == 2 and (tmp_path / "rl" / "clear.png").exists()
    assert hist["baselines"]["demo"]["clear"] >= 0
    hist = train(RLConfig(**{**cfg.__dict__, "updates": 3}), vc)
    assert hist["train"][-1]["update"] == 3
