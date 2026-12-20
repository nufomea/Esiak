import json
import os

import numpy as np
import torch

from esiak.games import GAMES, EnvConfig, SessionEnv, VecEnv
from esiak.games.base import CLEAR, DECIDE, FAIL, HIT, KEY_VEC, NOOP, POINT, TEXT
from esiak.model.memory import MemoryAdam, MemoryState
from esiak.rl.ppo import Curriculum, Runner, evaluate, resolve_dtype, train
from esiak.rl.config import RLConfig, parse_rl_config
from esiak.rl.model import GameModel, combine_deltas


def tiny_rl_cfg(tmp_path=None, use_memory=True) -> RLConfig:
    argv = ["--d_model", "32", "--n_layers", "2", "--n_heads", "2", "--expert_hidden", "32",
            "--memory_hidden", "32", "--frames", "2", "--n_envs", "2",
            "--rollout_len", "4", "--memory_long_every", "4", "--practice_frames", "8", "--real_frames", "30",
            "--log_interval", "1", "--save_interval", "2", "--total_updates", "3", "--device", "cpu",
            "--use_memory", str(use_memory).lower()]
    if tmp_path is not None:
        argv += ["--out_dir", str(tmp_path)]
    cfg, _ = parse_rl_config(argv)
    return cfg


def E(**kw) -> EnvConfig:
    """프레임 단위로 확인하는 테스트용 환경 설정 (키 반복 없음)."""
    kw.setdefault("action_repeat", 1)
    return EnvConfig(**kw)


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


def test_session_phases_and_practice():
    cfg = E(black_frames=2, practice_frames=10, real_frames=5)
    env = SessionEnv(cfg, seed=0)
    obs = env.render()
    assert obs.shape == (3, 64, 64) and np.all(obs == 0)                 # 검은 화면 (RGB)
    env.step(NOOP), env.step(NOOP)
    assert env.phase == "practice" and env.in_practice and env.kind == 0
    for i in range(10):                                                  # 연습 10 프레임 고정 (스킵 없음)
        assert env.phase in ("practice", "white")
        demo_key = env.key_for(env.game.demo_action()) if env.phase == "practice" else None
        _, r, executed, new, rec = env.step(DECIDE)                      # 모델 키는 무시
        if demo_key is not None:
            assert env.kind == 1 and executed == demo_key and r == 0.0
    assert env.phase == "real" and not env.in_practice
    recs = []
    for _ in range(20):
        _, _, _, new, rec = env.step(NOOP)
        assert env.kind == 2
        if rec is not None:
            recs.append(rec)
            assert new and env.phase == "black"
            break
    assert recs and recs[0]["real_frames"] <= 5 and recs[0]["practice_frames"] == 10 and "skipped" not in recs[0]


def test_action_repeat():
    cfg = EnvConfig(black_frames=2, practice_frames=0, real_frames=100, rule_prob=0.0, games=("snake",),
                    step_penalty=-0.001, approach_reward=0.0, action_repeat=2)
    env = SessionEnv(cfg, seed=0)
    env.step(NOOP)                                    # 검은 화면 2 프레임을 한 번에
    assert env.phase == "real" and env.frames_done == 2
    _, r, _, _, _ = env.step(NOOP)
    assert env.real_t == 2 and env.frames_done == 2 and abs(r + 0.002) < 1e-9
    # 연습: 교과서가 키를 바꾸면 반복을 끊는다
    env = SessionEnv(EnvConfig(black_frames=1, practice_frames=40, action_repeat=2), seed=3)
    env.step(NOOP)
    total, steps = 0, 0
    while env.phase != "real":
        env.step(NOOP)
        total += env.frames_done
        steps += 1
    assert total >= 40 and steps < total                # 대부분 2 프레임씩
    v = VecEnv(2, EnvConfig(), seed=0)
    res = v.step([NOOP, NOOP])
    assert res.obs.shape == (2, 3, 64, 64) and res.kind.shape == (2,) and res.practice.dtype == bool


def test_input_flip_rendering():
    env = SessionEnv(EnvConfig(rule_prob=0.0, practice_frames=0), seed=1)
    env.step(NOOP), env.step(NOOP)
    base = env.render().copy()
    env.rules.in_flip_lr = True
    np.testing.assert_array_equal(env.render(), base[:, :, ::-1])
    env.rules.in_flip_lr, env.rules.in_rot90 = False, 1
    np.testing.assert_array_equal(env.render()[:3], np.rot90(base[:3].transpose(1, 2, 0), 1).transpose(2, 0, 1))


def test_demo_policies_clear():
    cfg = E(rule_prob=1.0, practice_frames=0, real_frames=600)
    for g in ("pong", "snake", "dodge"):
        cfg.games = (g,)
        cleared = 0
        for seed in range(5):
            env = SessionEnv(cfg, seed)
            env.step(NOOP), env.step(NOOP)
            assert env.phase == "real"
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
    frames = torch.rand(3, cfg.vision.frames, 3, 64, 64)
    acts = torch.zeros(3, cfg.vision.actions, dtype=torch.long)
    prac = torch.tensor([True, False, True])
    long, short = m.init_memory_state(3), m.init_memory_state(3, n_layers=1)
    assert len(short.deltas) == 1
    logits, value, ph = m(frames, acts, prac, combine_deltas(long.deltas, short.deltas, 2))
    assert logits.shape == (3, 6) and value.shape == (3,)
    assert m.predict_next(ph, torch.zeros(3, dtype=torch.long)).shape == (3, 3, 64, 64)
    logits_b, _, _ = b(frames, acts, prac)
    assert logits_b.shape == (3, 6)
    # 연습 토큰이 출력에 영향을 준다
    l2, _, _ = m(frames, acts, ~prac)
    assert not torch.allclose(logits, l2)
    # 다음 프레임 예측의 행동 임베딩은 입력 행동 임베딩과 따로
    assert m.next_action_emb.weight.data_ptr() != m.action_emb.weight.data_ptr()


def _write_inputs(m, B, W=None):
    torch.manual_seed(3)
    K = m.vcfg.frames
    shape = (B,) if W is None else (B, W)
    n = B * (W or 1)
    frames, acts = torch.rand(n, K, 3, 64, 64), torch.zeros(n, m.vcfg.actions, dtype=torch.long)
    with torch.no_grad():
        attn0 = m(frames, acts, torch.zeros(n, dtype=torch.bool), return_attn0=True)[3]
    return (attn0.view(*shape, *attn0.shape[1:]), torch.randint(0, 6, shape), torch.rand(*shape, 3, 64, 64),
            torch.ones(shape))


def test_memory_writes_reduce_loss_and_freeze_main():
    torch.manual_seed(0)
    cfg = tiny_rl_cfg()
    cfg.model.memory_lr = 1e-2
    m = GameModel(cfg.model, cfg.vision)
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    B, W = 2, 4
    # 장기: 모델 전체, 환경마다 W 개 전이
    attn0, exe, nxt, aw = _write_inputs(m, B, W)
    valid = torch.ones(B, W, dtype=torch.bool)
    valid[1] = False                              # 2번째 환경은 기록하지 않음
    long = m.init_memory_state(B)
    first = m.write_long(long, None, attn0, exe, nxt, aw, valid)
    for _ in range(10):
        last = m.write_long(long, None, attn0, exe, nxt, aw, valid)
    assert last[0] < first[0]
    assert long.steps.tolist() == [11, 0] and torch.all(long.deltas[0]["w1"][1] == 0)
    assert len(long.deltas) == 2 and long.deltas[1]["w1"][0].abs().sum() > 0   # 모든 레이어 갱신
    # 단기: 앞쪽 1 레이어만, 환경마다 전이 1 개
    a1, e1, n1, w1 = _write_inputs(m, B)
    short = m.init_memory_state(B, n_layers=1)
    v1 = torch.tensor([True, False])
    f = m.write_short(short, long, a1, e1, n1, w1, v1)
    for _ in range(10):
        l = m.write_short(short, long, a1, e1, n1, w1, v1)
    assert l[0] < f[0] and short.steps.tolist() == [11, 0] and len(short.deltas) == 1
    assert all(p.grad is None and torch.equal(p, before[n]) for n, p in m.named_parameters())


def test_memory_loss_action_weight():
    cfg = tiny_rl_cfg()
    m = GameModel(cfg.model, cfg.vision)
    attn0, exe, nxt, _ = _write_inputs(m, 2)
    deltas = [None] * 2
    zero = m.memory_loss(attn0, deltas, 2, exe, nxt, torch.zeros(2))
    one = m.memory_loss(attn0, deltas, 2, exe, nxt, torch.ones(2))
    assert torch.all(one - zero > 1.0)            # 처음 정책은 거의 균등 → CE ≈ ln 6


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
        if r.step_env(a).records:
            seen_new = True
    assert seen_new and r.short_losses and r.long_losses


def test_ppo_train_resume_and_eval(tmp_path, capsys):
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


def test_ppo_replays_rollout_memory_exactly(tmp_path):
    """학습 때 복원한 기억(스냅숏 + 초기화 행)으로 다시 계산한 로그확률이 롤아웃 때와 같아야 한다.
    에폭 1, 미니배치 1 이면 갱신 전에 한 번만 계산하므로 KL 과 클리핑 비율이 0."""
    cfg = tiny_rl_cfg(tmp_path)
    t = cfg.train
    t.rollout_len, t.memory_long_every, t.ppo_epochs, t.ppo_minibatches = 12, 3, 1, 1
    cfg.model.memory_lr = 0.3                                     # 기억이 크게 바뀌도록
    t.total_updates, t.log_interval = 2, 1
    cfg.env.real_frames, cfg.env.practice_frames = 8, 4            # 롤아웃 도중 세션이 바뀌어 기억이 초기화됨
    train(cfg)
    hist = torch.load(os.path.join(tmp_path, "ckpt.pt"), weights_only=False)["history"]
    assert all(abs(r["approx_kl"]) < 1e-5 and r["clip_frac"] == 0.0 for r in hist)


# ---------------------------------------------------------------- 보상 / 커리큘럼 / 영상
def test_goal_levels_and_point_events():
    rng = np.random.default_rng(0)
    for name, cls in GAMES.items():
        assert cls(rng, goal_level=0).goal == 1 and cls(rng).goal == cls.GOALS[-1]
    # 스네이크: 사과 바로 앞에 두고 먹으면 POINT, 목표 길이(5 + 3)에 도달하면 CLEAR
    g = GAMES["snake"](rng, goal_level=2)          # 사과 3 개
    assert len(g.body) == 5 and len(g.apples) == 3 and g.hud_text() == "8"
    events = []
    for _ in range(3):
        hy, hx = g.body[0]
        g.apples[0] = (hy, hx + 1)
        events.append(g.step((0, 1), False))
    assert events == [POINT, POINT, CLEAR] and g.progress == 3


def test_speed_bonus_and_point_reward():
    cfg = E(black_frames=2, practice_frames=4, real_frames=100, rule_prob=0.0, games=("snake",), goal_level=0,
            clear_reward=1.0, speed_bonus=1.0, point_reward=0.2)
    env = SessionEnv(cfg, seed=0)
    env.step(NOOP), env.step(NOOP)
    while env.phase != "real":
        env.step(NOOP)                               # 연습 (시간에 포함하지 않음)
    hy, hx = env.game.body[0]
    env.game.dir = (0, 1)
    env.game.apples[0] = (hy, hx + 1)
    _, reward, _, new, rec = env.step(NOOP)          # 실전 1 프레임 만에 클리어
    assert rec["cleared"] and rec["clear_time"] == 1 and rec["practice_frames"] == 4 and new
    assert abs(reward - (cfg.step_penalty + 1.0 * (1 + 1.0 * (1 - 1 / 100)))) < 1e-6
    # 중간 목표
    cfg = E(black_frames=2, practice_frames=0, real_frames=100, rule_prob=0.0, games=("snake",), point_reward=0.2)
    env = SessionEnv(cfg, seed=1)
    env.step(NOOP), env.step(NOOP)
    hy, hx = env.game.body[0]
    env.game.dir = (0, 1)
    env.game.apples[0] = (hy, hx + 1)
    _, reward, _, _, rec = env.step(NOOP)
    assert rec is None and abs(reward - (cfg.step_penalty + 0.2)) < 1e-6


def test_fail_penalty():
    cfg = E(black_frames=1, practice_frames=0, rule_prob=0.0, games=("dodge",), step_penalty=0.0, approach_reward=0.0)
    assert cfg.fail_penalty == -0.2
    env = SessionEnv(cfg, seed=0)
    env.step(NOOP)
    g = env.game
    g.bullets = [{"y": g.py, "x": g.px, "vy": 0, "vx": 0, "kind": "straight", "c": 0, "id": 1}]
    _, r, _, _, _ = env.step(NOOP)
    assert r == -0.2 and env.phase == "white" and env.fails == 1


def test_pong_miss_is_fail():
    rng = np.random.default_rng(0)
    g = GAMES["pong"](rng, goal_level=1)            # 2 점
    assert g.hud_text() == "0/2"
    events = []
    for _ in range(400):
        g.me = 1 if g.balls[0]["m"] > g.M // 2 else g.M - 1 - 6   # 일부러 공에서 멀리
        e = g.step(None, False)
        if e:
            events.append(e)
            break
    assert events == [FAIL] and g.score == 0
    # 변형: 상하 패들 + 내가 위쪽, 아래 표시
    g = GAMES["pong"](rng, {"vertical": True, "mine_left": True, "multi_ball": True, "hud_bottom": True})
    assert g.n_balls in (2, 3) and g.hud_text() == "0/3"
    pix = g.pixels()
    assert (pix[56:64] == TEXT).any() and not (pix[:8] == TEXT).any()
    assert g.demo_action() in (None, (0, 1), (0, -1))


def test_step_penalty_real_only():
    cfg = E(black_frames=1, practice_frames=1, rule_prob=0.0, games=("snake",), step_penalty=-0.001,
            approach_reward=0.0)
    env = SessionEnv(cfg, seed=0)
    assert env.step(NOOP)[1] == 0.0                  # 검은 화면
    assert env.step(NOOP)[1] == 0.0                  # 연습
    assert env.phase == "real" and env.step(NOOP)[1] == -0.001


def test_pong_hit_reward():
    cfg = E(black_frames=1, practice_frames=0, rule_prob=0.0, games=("pong",), hit_reward=0.5, approach_reward=0.0,
            step_penalty=0.0)
    env = SessionEnv(cfg, seed=0)
    env.step(NOOP)
    g = env.game
    b = g.balls[0]
    b.update(m=g.me + 2, t=g.me_t - 1, vm=0, vt=1)
    _, reward, _, _, _ = env.step(NOOP)
    assert b["vt"] == -1 and reward == 0.5
    assert g.step(None, False) is None              # 다음 프레임은 받아치기 아님


def test_pong_boost():
    rng = np.random.default_rng(1)
    g = GAMES["pong"](rng, {"boost": True})
    b = g.balls[0]
    b.update(m=g.me + 2, t=g.me_t - 1, vm=0, vt=1)
    g.step(None, True)                               # 패들에 닿는 순간 결정 키
    assert b["boost"] > 0 and b["vt"] == -1
    t0 = b["t"]
    g.step(None, False)
    assert t0 - b["t"] == 2                          # 2 배 속도


def test_dodge_inverted_scoring():
    rng = np.random.default_rng(0)
    g = GAMES["dodge"](rng, {"inverted": True}, goal_level=1)
    g.bullets = []
    g.coin = (g.py, g.px)                            # 점수 0 에서 코인 → 음수 → 실패
    assert g.step(None, False) == FAIL
    g.reset()
    g.bullets = [{"y": g.py, "x": g.px, "vy": 0, "vx": 0, "kind": "straight", "c": 0, "id": 99}]
    g.coin = (g.y0 + 1, 1)
    assert g.step(None, False) == POINT and g.score == 1 and g.hud_text() == "1/2"
    g2 = GAMES["dodge"](rng)
    g2.bullets = [{"y": g2.py, "x": g2.px, "vy": 0, "vx": 0, "kind": "straight", "c": 0, "id": 1}]
    assert g2.step(None, False) == FAIL              # 기본: 탄에 맞으면 실패


def test_approach_reward_symmetric_and_respawn():
    for early in (False, True):
        cfg = E(black_frames=1, practice_frames=0, rule_prob=0.0, games=("snake",), early=early,
                approach_reward=0.05, step_penalty=0.0, fail_penalty=0.0)
        env = SessionEnv(cfg, seed=0)
        env.step(NOOP)
        g = env.game
        hy, hx = g.body[0]
        g.apples = [(hy, hx + 5)]
        rewards = [env.step(NOOP)[1] for _ in range(3)]
        assert rewards == ([0.0, 0.05, 0.05] if early else [0.0, 0.0, 0.0])
        g.dir = (1, 0)                                # 멀어지면 벌점 (대칭)
        assert env.step(NOOP)[1] == (-0.05 if early else 0.0)
    # 죽고 다시 시작해 멀어진 것도 벌점 → 다가갔다 죽기를 반복해도 이득 없음
    env.cfg.white_frames = 1
    env.prev = (g.shaping_target()[0], 2)               # 죽기 직전 목표까지 2 칸
    env._begin_white("real")
    _, r, _, _, _ = env.step(NOOP)                      # 흰 화면 1 프레임 → 재시작
    assert env.phase == "real" and env.prev is not None
    assert abs(r - 0.05 * (2 - env.prev[1])) < 1e-9 and r < 0
    env.cfg.approach_respawn = False
    env.prev = (g.shaping_target()[0], 2)
    env._begin_white("real")
    assert env.step(NOOP)[1] == 0.0


def test_curriculum_stages_and_vecenv_stage():
    cfg = tiny_rl_cfg()
    cfg.train.curriculum_window = 4
    cur = Curriculum(cfg)
    assert cur.stages == [(0, 0.0, True), (1, 0.0, True), (2, 0.0, True), (3, 0.0, True),
                          (4, 0.0, False), (4, 0.25, False), (4, 0.5, False)]
    rec = lambda c, g=0, p=0.0, e=True: {"cleared": c, "goal_level": g, "rule_prob": p, "early": e}
    assert not cur.update([rec(True)] * 3 + [rec(True, 1)])     # 다른 단계 세션은 세지 않음
    assert cur.update([rec(True)]) and cur.current == (1, 0.0, True)
    assert not cur.update([rec(False, 1)] * 4)
    venv = VecEnv(2, cfg.env, seed=0)
    venv.set_stage(0, 0.0, True)
    assert cfg.env.goal_level == 4 and venv.envs[0].cfg.goal_level == 0   # 원래 설정은 그대로
    assert venv.envs[0].cfg.early and not cfg.env.early
    cfg.train.curriculum = False
    assert Curriculum(cfg).stages == [(4, 0.5, False)]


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
    assert len(recs) == 1 and n >= 6            # 영상 한 프레임 = 결정 한 번 (키 반복 2 프레임)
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
