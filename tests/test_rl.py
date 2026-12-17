import json
import os

import numpy as np
import torch

from esiak.games import EnvConfig, SessionEnv, VecEnv
from esiak.games.base import DECIDE, KEY_VEC, NOOP
from esiak.model.memory import MemoryAdam, MemoryState
from esiak.rl.a2c import Runner, evaluate, train
from esiak.rl.config import RLConfig, parse_rl_config
from esiak.rl.model import GameModel


def tiny_rl_cfg(tmp_path=None, use_memory=True) -> RLConfig:
    argv = ["--d_model", "32", "--n_layers", "2", "--n_heads", "2", "--expert_hidden", "32",
            "--memory_hidden", "32", "--max_seq_len", "160", "--frames", "2", "--n_envs", "2",
            "--rollout_len", "4", "--memory_write_every", "4", "--practice_frames", "8", "--real_frames", "30",
            "--log_interval", "1", "--save_interval", "2", "--total_updates", "3", "--device", "cpu",
            "--use_memory", str(use_memory).lower()]
    if tmp_path is not None:
        argv += ["--out_dir", str(tmp_path)]
    cfg, _ = parse_rl_config(argv)
    return cfg


# ---------------------------------------------------------------- 기억 상태 (행별)
def test_memory_adam_rowwise_and_reset_rows():
    shapes = [{"w1": (3, 2), "w3": (3, 2), "w2": (2, 3)}]
    st = MemoryState.zeros(shapes, 3, "cpu")
    grads = [torch.ones(3, *s) for s in shapes[0].values()]
    MemoryAdam(lr=0.1, betas=(0.9, 0.999), eps=1e-8).step(st, grads, active=torch.tensor([True, False, True]))
    assert st.steps.tolist() == [1, 0, 1]
    d = st.deltas[0]["w1"]
    assert torch.all(d[1] == 0) and torch.all(d[0] != 0)
    torch.testing.assert_close(d[0], d[2])
    st.reset_rows(torch.tensor([True, False, False]))
    assert torch.all(st.deltas[0]["w1"][0] == 0) and st.steps.tolist() == [0, 0, 1]
    assert torch.all(st.exp_avg[0]["w2"][0] == 0) and torch.all(st.exp_avg[0]["w2"][2] != 0)


# ---------------------------------------------------------------- 게임 / 세션
def test_key_mapping_roundtrip():
    env = SessionEnv(EnvConfig(rule_prob=1.0), seed=3)
    for _ in range(20):
        env._begin_session()
        for k in KEY_VEC:
            assert env.key_for(env.canonical_move(k)) == k
        assert env.canonical_move(NOOP) is None and env.canonical_move(DECIDE) is None


def test_session_phases_and_skip():
    cfg = EnvConfig(black_frames=2, practice_frames=10, real_frames=5, practice_alpha=0.5)
    env = SessionEnv(cfg, seed=0)
    obs = env.render()
    assert np.all(obs[:3] == 0) and np.all(obs[3] == 1)                  # 검은 화면
    env.step(NOOP), env.step(NOOP)
    assert env.phase == "practice" and np.allclose(env.render()[3], 0.5)  # 반투명
    obs, _, executed, new, rec = env.step(DECIDE)                        # 결정 키 = 실전으로
    assert env.phase == "real" and np.allclose(obs[3], 1.0) and executed == DECIDE
    recs = []
    for _ in range(20):
        _, _, _, new, rec = env.step(NOOP)
        if rec is not None:
            recs.append(rec)
            assert new and env.phase == "black"
            break
    assert recs and recs[0]["skipped"] and recs[0]["real_frames"] <= 5


def test_input_flip_rendering():
    env = SessionEnv(EnvConfig(rule_prob=0.0, practice_frames=0), seed=1)
    env.step(NOOP), env.step(NOOP)
    base = env.render().copy()
    env.rules.in_flip_lr = True
    np.testing.assert_array_equal(env.render(), base[:, :, ::-1])
    env.rules.in_flip_lr, env.rules.in_rot90 = False, 1
    np.testing.assert_array_equal(env.render()[:3], np.rot90(base[:3].transpose(1, 2, 0), 1).transpose(2, 0, 1))


def test_demo_policies_clear():
    cfg = EnvConfig(rule_prob=1.0, practice_frames=0, real_frames=600)
    for g in ("pong", "snake", "dodge"):
        cfg.games = (g,)
        cleared = 0
        for seed in range(5):
            env = SessionEnv(cfg, seed)
            env.step(NOOP), env.step(NOOP)
            for _ in range(600):
                _, _, _, _, rec = env.step(env.key_for(env.game.demo_action()))
                if rec is not None:
                    cleared += rec["cleared"]
                    break
        assert cleared >= 4, g


# ---------------------------------------------------------------- 모델
def test_game_model_shapes_and_param_parity():
    cfg = tiny_rl_cfg()
    base = tiny_rl_cfg(use_memory=False)
    m, b = GameModel(cfg.model, cfg.vision), GameModel(base.model, base.vision)
    assert m.num_params() == b.num_params()     # 기억 모델과 비교 모델은 같은 크기
    frames = torch.rand(3, cfg.vision.frames, 4, 64, 64)
    acts = torch.zeros(3, cfg.vision.frames, dtype=torch.long)
    logits, value, ph = m(frames, acts, m.init_memory_state(3))
    assert logits.shape == (3, 6) and value.shape == (3,)
    assert m.predict_next(ph, torch.zeros(3, dtype=torch.long)).shape == (3, 4, 64, 64)
    logits_b, _, _ = b(frames, acts)
    assert logits_b.shape == (3, 6)


def test_memory_write_reduces_prediction_loss():
    torch.manual_seed(0)
    cfg = tiny_rl_cfg()
    cfg.model.memory_lr = 1e-2
    m = GameModel(cfg.model, cfg.vision)
    B, W, K = 2, 4, cfg.vision.frames
    frames = torch.rand(B, W, K, 4, 64, 64)
    acts = torch.zeros(B, W, K, dtype=torch.long)
    exe = torch.zeros(B, W, dtype=torch.long)
    nxt = torch.rand(B, W, 4, 64, 64)
    valid = torch.ones(B, W, dtype=torch.bool)
    valid[1] = False                              # 2번째 환경은 기록하지 않음
    st = m.init_memory_state(B)
    first = m.memory_write(st, frames, acts, exe, nxt, valid)
    for _ in range(10):
        last = m.memory_write(st, frames, acts, exe, nxt, valid)
    assert last[0] < first[0]
    assert st.steps.tolist() == [11, 0] and torch.all(st.deltas[0]["w1"][1] == 0)


# ---------------------------------------------------------------- 학습 / 평가
def test_runner_resets_memory_on_new_session():
    cfg = tiny_rl_cfg()
    cfg.env.real_frames = 3
    cfg.env.practice_frames = 0
    m = GameModel(cfg.model, cfg.vision)
    r = Runner(m, cfg, "cpu", torch.no_grad(), 2, seed=0)
    seen_new = False
    for _ in range(12):
        a, _, _, _ = r.act(grad=False)
        _, _, _, recs = r.step_env(a)
        if recs:
            seen_new = True
    assert seen_new and r.write_losses


def test_a2c_train_resume_and_eval(tmp_path, capsys):
    for use_memory in (True, False):
        out = tmp_path / ("mem" if use_memory else "base")
        cfg = tiny_rl_cfg(out, use_memory)
        train(cfg)
        ck = torch.load(os.path.join(out, "ckpt.pt"), weights_only=False)
        assert ck["update"] == 3 and ck["history"]
        cfg.train.total_updates = 4
        train(cfg)
        assert "[resume]" in capsys.readouterr().out
        assert torch.load(os.path.join(out, "ckpt.pt"), weights_only=False)["update"] == 4
        loaded = RLConfig.load(os.path.join(out, "config.json"))
        assert loaded.model.use_memory == use_memory
        m = GameModel(loaded.model, loaded.vision)
        m.load_state_dict(ck["model"])
        res = evaluate(m, loaded, sessions=2, n_envs=2, seed=0, device="cpu")
        assert res["sessions"] == 2 and 0.0 <= res["clear_rate"] <= 1.0
        json.dumps(res)
