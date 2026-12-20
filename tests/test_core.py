import numpy as np
import torch

from esiak.model import ModelConfig, PongModel, shift_keys, START
from esiak.pong import DOWN, NOOP, UP, VecPong, generate_sessions
from esiak.train import TrainConfig, eval_masks, evaluate, train


def test_inverted_keys_swap_direction():
    env = VecPong(2, np.random.default_rng(0))
    env.inverted[:] = [False, True]
    before = env.me.copy()
    env.step(np.array([UP, UP]))
    assert env.me[0] == before[0] - 1 and env.me[1] == before[1] + 1
    assert list(env.key_for(np.array([-1, -1]))) == [UP, DOWN]
    assert list(env.key_for(np.array([0, 0]))) == [NOOP, NOOP]


def test_obs_is_binary_single_channel():
    env = VecPong(3, np.random.default_rng(0))
    o = env.obs()
    assert o.shape == (3, 32, 32) and set(np.unique(o)) <= {0, 1}
    assert (o.sum((1, 2)) == 13).all()  # 패들 2개(6) + 공 1


def test_demo_never_loses_without_noise():
    d = generate_sessions(16, 300, np.random.default_rng(1), eps=0.0)
    assert (d["reward"] > -0.5).all()
    assert d["frames"].shape == (16, 301, 32, 32)


def test_flip_changes_rule_once():
    d = generate_sessions(32, 64, np.random.default_rng(2), flip_prob=1.0)
    for i in range(32):
        changes = np.flatnonzero(np.diff(d["inverted"][i].astype(int)))
        assert list(changes + 1) == [d["flip_t"][i]]


def _inputs(B=2, T=21, seed=0):
    g = torch.Generator().manual_seed(seed)
    frames = (torch.rand(B, T, 32, 32, generator=g) < 0.02).float()
    keys = torch.randint(0, 3, (B, T), generator=g)
    return frames, keys


def test_causal_with_memory_and_window():
    torch.manual_seed(0)
    m = PongModel(ModelConfig(d_model=32, n_layers=2, n_heads=2, window=4, chunk=4))
    with torch.no_grad():
        for blk in m.blocks:   # 기억이 실제로 쓰이도록 출력 게이트·M0 를 키운다
            blk.mem.M0.normal_()
    frames, keys = _inputs()
    out = m(frames, shift_keys(keys))["logits"]
    frames2, keys2 = frames.clone(), keys.clone()
    frames2[:, 13:] = 1 - frames2[:, 13:]
    keys2[:, 13:] = (keys2[:, 13:] + 1) % 3
    out2 = m(frames2, shift_keys(keys2))["logits"]
    assert torch.allclose(out[:, :13], out2[:, :13], atol=1e-5)
    assert not torch.allclose(out[:, 14:], out2[:, 14:])


def test_memory_carries_information_beyond_window():
    torch.manual_seed(0)
    m = PongModel(ModelConfig(d_model=32, n_layers=1, n_heads=2, window=2, chunk=4))
    frames, keys = _inputs(T=24)
    frames2 = frames.clone()
    frames2[:, 0] = 1 - frames2[:, 0]
    a = m(frames, shift_keys(keys))["logits"][:, -1]
    b = m(frames2, shift_keys(keys))["logits"][:, -1]
    assert not torch.allclose(a, b)           # 기억 경유로 창 밖 정보가 전달됨
    a0 = m(frames, shift_keys(keys), write=False)["logits"][:, -1]
    b0 = m(frames2, shift_keys(keys), write=False)["logits"][:, -1]
    assert torch.allclose(a0, b0, atol=1e-6)  # 기록을 끄면 창 밖 정보는 사라짐


def test_no_memory_model_and_full_attention():
    frames, keys = _inputs()
    for cfg in (ModelConfig(d_model=32, n_heads=2, memory=False), ModelConfig(d_model=32, n_heads=2, window=0)):
        out = PongModel(cfg)(frames, shift_keys(keys))
        assert out["logits"].shape == (2, 21, 3) and out["value"].shape == (2, 21)
    assert shift_keys(keys)[0, 0] == START


def test_eval_masks_and_short_training(tmp_path):
    d = generate_sessions(8, 128, np.random.default_rng(3), flip_prob=1.0)
    masks = eval_masks(d, 8)
    assert masks["onset"].any()
    m = PongModel(ModelConfig(d_model=32, n_layers=1, n_heads=2))
    res = evaluate(m, d, masks)
    assert np.isfinite(res["ce_all"]) and np.isfinite(res["ce_onset"])
    tc = TrainConfig(out=str(tmp_path / "run"), seq_len=32, batch=4, steps=3, eval_every=2, eval_n=8, log_every=1)
    hist = train(tc, ModelConfig(d_model=32, n_layers=1, n_heads=2))
    assert hist["eval"][-1]["step"] == 3 and (tmp_path / "run" / "curves.png").exists()
    hist = train(TrainConfig(**{**tc.__dict__, "steps": 4}), ModelConfig(d_model=32, n_layers=1, n_heads=2))
    assert hist["eval"][-1]["step"] == 4      # 이어서 학습
