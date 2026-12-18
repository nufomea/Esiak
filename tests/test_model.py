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
    return torch.rand(B, K, 4, 64, 64), torch.randint(0, 7, (B, K))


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
    frames, acts = inputs()
    a, va, _ = model(frames, acts)
    b, vb, _ = model(frames, acts, model.init_memory_state(2))
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(va, vb)


def test_read_grad_flows_to_init_not_delta():
    model = tiny_model()
    st = model.init_memory_state(2)
    for t in st.tensors():
        t.normal_(std=0.01)
    frames, acts = inputs()
    logits, value, _ = model(frames, acts, st)
    (logits.sum() + value.sum()).backward()
    assert model.blocks[0].ffn.memory.w1.grad is not None
    assert all(t.grad is None for t in st.tensors())


def test_memory_changes_output_per_env():
    model = tiny_model().eval()
    st = model.init_memory_state(2)
    st.deltas[0]["w2"][1].normal_(std=0.5)          # 2번째 환경의 기억만 바꿈
    frames, acts = inputs()
    frames[1], acts[1] = frames[0], acts[0]
    logits, _, _ = model(frames, acts, st)
    base, _, _ = model(frames[:1], acts[:1])
    torch.testing.assert_close(logits[0], base[0])
    assert not torch.allclose(logits[1], base[0])


# ---------------------------------------------------------------- 기억 신경망 (기록, fp16)
def write_batch(model, B=2, W=2):
    torch.manual_seed(2)
    K = model.vcfg.frames
    frames, acts = torch.rand(B * W, K, 4, 64, 64), torch.zeros(B * W, K, dtype=torch.long)
    write_x = model.write_input(frames, acts).view(B, W, model.n_patches, -1)
    return (write_x, torch.zeros(B, W, dtype=torch.long), torch.rand(B, W, 4, 64, 64),
            torch.ones(B, W, dtype=torch.bool))


def test_forward_write_input_matches_write_input():
    model = tiny_model().eval()
    frames, acts = inputs()
    st = model.init_memory_state(2)
    st.deltas[0]["w1"].normal_(std=0.1)       # 기억과 무관해야 한다 (1번 레이어 어텐션 출력)
    a, v, ph, wx = model(frames, acts, st, return_write_input=True)
    a2, v2, ph2 = model(frames, acts, st)
    torch.testing.assert_close(a, a2)
    torch.testing.assert_close(wx, model.write_input(frames, acts))


def test_write_freezes_main_params():
    model = tiny_model()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    st = model.init_memory_state(2)
    model.memory_write(st, *write_batch(model))
    assert all(p.grad is None and torch.equal(p, before[n]) for n, p in model.named_parameters())
    assert st.step == 1 and any(t.abs().sum() > 0 for t in st.tensors())


def test_fp16_memory_write_scaler_skips_overflow():
    model = tiny_model()
    st = model.init_memory_state(2)
    batch = write_batch(model)
    model.memory_scaler.scale = 1e30  # 의도적으로 넘침을 일으킴
    with torch.autocast("cpu", dtype=torch.float16):
        model.memory_write(st, *batch)
    assert model.memory_scaler.skipped == 1 and model.memory_scaler.scale == 5e29
    assert st.step == 0 and all(t.abs().sum() == 0 for t in st.tensors())  # 갱신 건너뜀
    model.memory_scaler.scale = 2.0 ** 16
    with torch.autocast("cpu", dtype=torch.float16):
        model.memory_write(st, *batch)
    assert st.step == 1 and torch.isfinite(st.deltas[0]["w1"]).all()


def test_scaler_not_used_without_fp16():
    model = tiny_model()
    model.memory_scaler.scale = 1e30
    st = model.init_memory_state(2)
    model.memory_write(st, *write_batch(model))  # fp32: 스케일러 미사용
    assert st.step == 1 and model.memory_scaler.skipped == 0
