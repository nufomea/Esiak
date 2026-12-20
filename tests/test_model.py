import torch

from esiak.config import ModelConfig
from esiak.model import MoE, RMSNorm, ZeroExpertRouter
from esiak.optim import lr_scale, split_params, zeropower_via_newtonschulz5
from esiak.rl.model import GameModel, VisionConfig


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(d_model=64, n_layers=2, n_heads=4, n_experts=4, n_zero_experts=2, top_k=2,
                expert_hidden=64, memory_hidden=64, memory_lr=1e-2)
    base.update(kw)
    return ModelConfig(**base)


def tiny_model(**kw) -> GameModel:
    torch.manual_seed(0)
    return GameModel(tiny_cfg(**kw), VisionConfig(frames=2))


def inputs(B=2, K=2):
    torch.manual_seed(1)
    return torch.rand(B, K, 3, 64, 64), torch.randint(0, 7, (B, 8)), torch.tensor([True, False][:B] * (B // 2 or 1))


# ---------------------------------------------------------------- 레이어 / MoE
def test_rmsnorm_unit_rms():
    x = torch.randn(3, 5, 32) * 7
    y = RMSNorm(32)(x)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(3, 5), atol=1e-3)


def test_all_zero_experts_gives_shared_only():
    torch.manual_seed(0)
    moe = MoE(tiny_cfg(use_memory=False)).eval()
    moe.router.zero_bias.fill_(100.0)  # 강제로 zero expert 만 선택
    x = torch.randn(1, 5, 64)
    assert torch.allclose(moe(x), moe.shared(x), atol=1e-6)


def test_all_zero_experts_gives_memory_only():
    torch.manual_seed(0)
    moe = MoE(tiny_cfg()).eval()
    assert moe.shared is None and moe.memory is not None
    moe.router.zero_bias.fill_(100.0)
    x = torch.randn(1, 5, 64)
    assert torch.allclose(moe(x), moe.memory(x), atol=1e-6)


def test_variable_number_of_active_experts():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    idx, w = ZeroExpertRouter(cfg)(torch.randn(4096, 64))
    n_real = (idx < cfg.n_experts).sum(-1)
    assert set(n_real.unique().tolist()) <= {0, 1, 2}
    assert torch.allclose(w.sum(-1), torch.ones(4096))


def test_bias_balancing_converges():
    """보조 로스 없이 bias 만으로 실제 전문가 부하가 고르게, zero 비율이 목표로 수렴해야 한다."""
    torch.manual_seed(0)
    cfg = tiny_cfg(target_zero_ratio=0.25, bias_update_rate=1e-2, zero_bias_update_rate=1e-2)
    router = ZeroExpertRouter(cfg)
    with torch.no_grad():  # 처음엔 전문가 0 이 압도적으로 선택되도록 편향
        router.gate.weight[0] += 0.5
    x = torch.randn(4096, 64)
    for _ in range(400):
        router(x)
        stats = router.update_bias()
    assert stats["max_load_ratio"] < 1.3
    assert abs(stats["zero_ratio"] - 0.25) < 0.05
    assert abs(stats["active_experts"] - 1.5) < 0.1


# ---------------------------------------------------------------- 옵티마이저
def test_newton_schulz_orthogonalizes():
    X = zeropower_via_newtonschulz5(torch.randn(64, 128), steps=5).float()
    sv = torch.linalg.svdvals(X)
    assert sv.min() > 0.5 and sv.max() < 1.3


def test_param_split():
    model = tiny_model()
    _, _, muon_names, adamw_names = split_params(model)
    assert all("norm" not in n and "router" not in n and "_head" not in n and "emb" not in n for n in muon_names)
    assert any("router.gate" in n for n in adamw_names) and any("patch_embed" in n for n in adamw_names)
    assert any(n.endswith("wq.weight") for n in muon_names)
    assert any("experts.0.w1" in n for n in muon_names) and any("memory.w1" in n for n in muon_names)
    n_total = sum(p.numel() for p in model.parameters())
    assert n_total == sum(p.numel() for g in split_params(model)[:2] for p in g)


def test_lr_schedule():
    assert lr_scale(0, 10, 100, 0.1) == 0.1
    assert lr_scale(9, 10, 100, 0.1) == 1.0
    assert abs(lr_scale(55, 10, 100, 0.1) - 0.55) < 1e-9
    assert abs(lr_scale(100, 10, 100, 0.1) - 0.1) < 1e-9


# ---------------------------------------------------------------- 기억 신경망 (읽기)
def test_fresh_memory_equals_default_weights():
    model = tiny_model().eval()
    frames, acts, prac = inputs()
    a, va, _ = model(frames, acts, prac)
    b, vb, _ = model(frames, acts, prac, model.init_memory_state(2).deltas)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(va, vb)


def test_read_grad_flows_to_init_not_delta():
    model = tiny_model()
    st = model.init_memory_state(2)
    for t in st.tensors():
        t.normal_(std=0.01)
    frames, acts, prac = inputs()
    logits, value, _ = model(frames, acts, prac, st.deltas)
    (logits.sum() + value.sum()).backward()
    assert model.blocks[0].ffn.memory.w1.grad is not None
    assert all(t.grad is None for t in st.tensors())


def test_memory_changes_output_per_env():
    model = tiny_model().eval()
    st = model.init_memory_state(2)
    st.deltas[0]["w2"][1].normal_(std=0.5)          # 2번째 환경의 기억만 바꿈
    frames, acts, prac = inputs()
    frames[1], acts[1], prac[1] = frames[0], acts[0], prac[0]
    logits, _, _ = model(frames, acts, prac, st.deltas)
    base, _, _ = model(frames[:1], acts[:1], prac[:1])
    torch.testing.assert_close(logits[0], base[0])
    assert not torch.allclose(logits[1], base[0])


# ---------------------------------------------------------------- 기억 신경망 (기록, fp16)


# ---------------------------------------------------------------- 기억 신경망 (기록, fp16)
def write_args(model, B=2):
    torch.manual_seed(2)
    frames, acts, prac = inputs(B)
    with torch.no_grad():
        attn0 = model(frames, acts, prac, return_attn0=True)[3]
    return attn0, torch.zeros(B, dtype=torch.long), torch.rand(B, 3, 64, 64), torch.ones(B), torch.ones(B, dtype=torch.bool)


def test_attn0_independent_of_memory():
    model = tiny_model().eval()
    frames, acts, prac = inputs()
    st = model.init_memory_state(2)
    st.deltas[0]["w1"].normal_(std=0.1)       # 1번 레이어 어텐션 출력은 기억과 무관
    a, _, _, x0 = model(frames, acts, prac, st.deltas, return_attn0=True)
    a2, _, _, x1 = model(frames, acts, prac, return_attn0=True)
    torch.testing.assert_close(x0, x1)
    torch.testing.assert_close(a, model(frames, acts, prac, st.deltas)[0])


def test_fp16_memory_write_scaler_skips_overflow():
    model = tiny_model()
    st = model.init_memory_state(2, n_layers=1)
    args = write_args(model)
    model.short_memory_scaler.scale = 1e30  # 의도적으로 넘침을 일으킴
    with torch.autocast("cpu", dtype=torch.float16):
        model.write_short(st, None, *args)
    assert model.short_memory_scaler.skipped == 1 and model.short_memory_scaler.scale == 5e29
    assert st.step == 0 and all(t.abs().sum() == 0 for t in st.tensors())  # 갱신 건너뜀
    model.short_memory_scaler.scale = 2.0 ** 16
    with torch.autocast("cpu", dtype=torch.float16):
        model.write_short(st, None, *args)
    assert st.step == 1 and torch.isfinite(st.deltas[0]["w1"]).all()


def test_scaler_not_used_without_fp16():
    model = tiny_model()
    model.short_memory_scaler.scale = 1e30
    st = model.init_memory_state(2, n_layers=1)
    model.write_short(st, None, *write_args(model))  # fp32: 스케일러 미사용
    assert st.step == 1 and model.short_memory_scaler.skipped == 0


# ---------------------------------------------------------------- 토큰 구조 / 시간 축
def test_token_layout_and_time():
    model = tiny_model()
    P, K, M = model.n_patches, 2, 8
    assert model.seq_len == K * P + M + 2 and model.readout_idx == K * P + M
    t = model.token_time.tolist()
    assert t[:P] == [1] * P and t[P:2 * P] == [0] * P          # 오래된 프레임 1, 최신 프레임 0
    assert t[2 * P:2 * P + M] == list(range(M, 0, -1)) and t[-2:] == [0, 0]


def test_rope_relative_time():
    from esiak.model.attention import apply_rope
    torch.manual_seed(0)
    F = 3
    inv = 10.0 ** (-torch.arange(F).float() / F)
    times = torch.tensor([0.0, 2.0, 5.0, 7.0])
    ang = times[:, None] * inv
    rope = (ang.cos(), ang.sin())
    q = torch.randn(1, 1, 1, 8).expand(1, 1, 4, 8)
    k = torch.randn(1, 1, 1, 8).expand(1, 1, 4, 8)
    rq, rk = apply_rope(q, rope), apply_rope(k, rope)
    dots = rq[0, 0] @ rk[0, 0].T
    assert torch.allclose(dots[1, 0], dots[3, 2], atol=1e-5)    # 시간 차이(2)만 같으면 점수도 같다
    assert torch.allclose(rq[0, 0, 0], q[0, 0, 0])               # 시간 0 = 회전 없음
    assert torch.allclose(rq[..., 6:], q[..., 6:])               # 회전하지 않는 차원은 그대로


def test_rope_model_forward():
    torch.manual_seed(0)
    model = GameModel(tiny_cfg(), VisionConfig(frames=2, time_encoding="rope")).eval()
    assert model.time_emb is None and model.rope is not None
    frames, acts, prac = inputs()
    logits, value, ph = model(frames, acts, prac)
    assert logits.shape == (2, 6) and ph.shape == (2, model.n_patches, 64)
