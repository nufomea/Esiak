import json
import os

import numpy as np
import torch

from esiak.games import GAMES, EnvConfig, SessionEnv, VecEnv
from esiak.games.base import CLEAR, DECIDE, KEY_VEC, NOOP, POINT
from esiak.model.memory import MemoryAdam, MemoryState
from esiak.rl.a2c import Curriculum, Runner, evaluate, resolve_dtype, train
from esiak.rl.config import RLConfig, parse_rl_config
from esiak.rl.model import GameModel


def tiny_rl_cfg(tmp_path=None, use_memory=True) -> RLConfig:
    argv = ["--d_model", "32", "--n_layers", "2", "--n_heads", "2", "--expert_hidden", "32",
            "--memory_hidden", "32", "--frames", "2", "--n_envs", "2",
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
    frames = torch.rand(B * W, K, 4, 64, 64)
    acts = torch.zeros(B * W, K, dtype=torch.long)
    wx = m.write_input(frames, acts).view(B, W, m.n_patches, -1)
    exe = torch.zeros(B, W, dtype=torch.long)
    nxt = torch.rand(B, W, 4, 64, 64)
    valid = torch.ones(B, W, dtype=torch.bool)
    valid[1] = False                              # 2번째 환경은 기록하지 않음
    st = m.init_memory_state(B)
    first = m.memory_write(st, wx, exe, nxt, valid)
    for _ in range(10):
        last = m.memory_write(st, wx, exe, nxt, valid)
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


# ---------------------------------------------------------------- 보상 / 커리큘럼 / 영상
def test_goal_levels_and_point_events():
    rng = np.random.default_rng(0)
    for name, cls in GAMES.items():
        assert cls(rng, goal_level=0).goal == 1 and cls(rng).goal == cls.GOALS[-1]
    # 스네이크: 먹이 바로 앞에 두고 먹으면 POINT, 목표에 도달하면 CLEAR
    g = GAMES["snake"](rng, goal_level=1)          # 먹이 3 개
    events = []
    for _ in range(3):
        hy, hx = g.body[0]
        g.food = (hy, hx + 1)
        events.append(g.step((0, 1), False))
    assert events == [POINT, POINT, CLEAR] and g.progress == 3


def test_speed_bonus_and_point_reward():
    cfg = EnvConfig(practice_frames=10, real_frames=100, rule_prob=0.0, games=("snake",), goal_level=0,
                    clear_reward=1.0, speed_bonus=1.0, point_reward=0.2)
    env = SessionEnv(cfg, seed=0)
    env.step(NOOP), env.step(NOOP)
    for _ in range(4):
        env.step(NOOP)                               # 연습 4 프레임 (테스트/시범 무관하게 시간에 포함)
    env.step(DECIDE)                                 # 실전으로
    hy, hx = env.game.body[0]
    env.game.dir = (0, 1)
    env.game.food = (hy, hx + 1)
    _, reward, _, new, rec = env.step(NOOP)          # 실전 1 프레임 만에 클리어
    total = rec["practice_frames"] + rec["real_frames"]
    assert rec["cleared"] and rec["clear_time"] == total and new
    assert abs(reward - (cfg.step_penalty + 1.0 * (1 + 1.0 * (1 - total / 110)))) < 1e-6
    # 중간 목표
    cfg.goal_level = 2
    env = SessionEnv(cfg, seed=1)
    env.step(NOOP), env.step(NOOP), env.step(DECIDE)
    hy, hx = env.game.body[0]
    env.game.dir = (0, 1)
    env.game.food = (hy, hx + 1)
    _, reward, _, _, rec = env.step(NOOP)
    assert rec is None and abs(reward - (cfg.step_penalty + 0.2)) < 1e-6


def test_curriculum_stages_and_vecenv_stage():
    cfg = tiny_rl_cfg()
    cfg.train.curriculum_window = 4
    cur = Curriculum(cfg)
    assert cur.stages == [(0, 0.0), (1, 0.0), (2, 0.0), (2, 0.25), (2, 0.5)]
    rec = lambda c, g=0, p=0.0: {"cleared": c, "goal_level": g, "rule_prob": p}
    assert not cur.update([rec(True)] * 3 + [rec(True, 1)])     # 다른 단계 세션은 세지 않음
    assert cur.update([rec(True)]) and cur.current == (1, 0.0)
    assert not cur.update([rec(False, 1)] * 4)
    venv = VecEnv(2, cfg.env, seed=0)
    venv.set_stage(0, 0.0)
    assert cfg.env.goal_level == 2 and venv.envs[0].cfg.goal_level == 0   # 원래 설정은 그대로
    cfg.train.curriculum = False
    assert Curriculum(cfg).stages == [(2, 0.5)]


def test_dtype_selection_cpu():
    assert resolve_dtype("auto", "cpu") == torch.float32
    assert resolve_dtype("float16", "cpu") == torch.bfloat16


def test_play_video(tmp_path):
    from PIL import Image

    from esiak.rl.video import make_video
    cfg = tiny_rl_cfg()
    cfg.env.practice_frames, cfg.env.real_frames = 5, 12
    m = GameModel(cfg.model, cfg.vision)
    path = tmp_path / "play.gif"
    n, recs = make_video(m, cfg, "cpu", str(path), sessions=1, fps=4, seed=0, scale=2)
    assert len(recs) == 1 and n >= 12
    im = Image.open(path)
    assert im.n_frames == n and im.info["duration"] == 250   # GIF 는 1/100 초 단위
    sizes = set()
    for i in range(im.n_frames):
        im.seek(i)
        sizes.add(im.size)
    assert len(sizes) == 1
    # 연속 3 세션 + 요약 화면, 실전만
    n3, recs3 = make_video(m, cfg, "cpu", str(tmp_path / "p3.gif"), sessions=3, fps=4, seed=1, scale=2,
                           real_only=True)
    assert len(recs3) == 3 and Image.open(tmp_path / "p3.gif").n_frames == n3
    assert n3 <= 3 * 13 + 1


def test_parse_rl_config_base_and_cpu_config_file():
    from esiak.rl.config import cpu_config
    cfg, _ = parse_rl_config(["--n_envs", "3"], base=cpu_config())
    assert cfg.model.d_model == 96 and cfg.vision.patch == 16 and cfg.train.n_envs == 3
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert RLConfig.load(os.path.join(root, "configs", "rl_cpu.json")).to_dict() == cpu_config().to_dict()


def test_cli_commands(tmp_path, monkeypatch, capsys):
    from esiak import cli
    monkeypatch.setattr(cli, "runs_dir", lambda: str(tmp_path))
    small = "n_envs=2 practice_frames=6 real_frames=20 log_interval=2 total_updates=3 d_model=32 n_heads=2"
    assert cli.run_line(f"train memory 1 {small}")
    assert cli.run_line("status memory")
    assert cli.run_line("eval memory 2")
    assert cli.run_line("video memory fps=2 real scale=1 sessions=2")
    assert cli.run_line("nonsense")
    assert not cli.run_line("exit")
    out = capsys.readouterr().out
    assert "update 3" in out and "알 수 없는 명령어" in out and "오류" not in out
    assert os.path.exists(tmp_path / "memory" / "play_1.gif") and os.path.exists(tmp_path / "memory" / "eval.json")


def test_root_main_launcher(tmp_path):
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, os.path.join(root, "main.py"), "where"], capture_output=True, text=True,
                       cwd=str(tmp_path))
    assert r.returncode == 0 and os.path.join(root, "esiak_runs") in r.stdout
