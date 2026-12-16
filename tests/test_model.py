import math

import torch

from esiak.config import ModelConfig, TrainConfig
from esiak.model import MoE, RMSNorm, RotaryEmbedding, Transformer, ZeroExpertRouter
from esiak.optim import build_optimizer, lr_scale, split_params, zeropower_via_newtonschulz5


def tiny_cfg(**kw) -> ModelConfig:
    base = dict(vocab_size=256, d_model=64, n_layers=2, n_heads=4, max_seq_len=64,
                n_experts=4, n_zero_experts=2, top_k=2, expert_hidden=64, memory_hidden=64,
                memory_chunk_len=16, memory_lr=1e-2)
    base.update(kw)
    return ModelConfig(**base)


def test_rmsnorm_unit_rms():
    x = torch.randn(3, 5, 32) * 7
    y = RMSNorm(32)(x)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(3, 5), atol=1e-3)


def test_rope_relative_position():
    # RoPE 는 q·k 가 상대 위치에만 의존해야 한다
    rope = RotaryEmbedding(16, 64)
    q = torch.randn(1, 1, 1, 16).expand(1, 1, 64, 16)
    k = torch.randn(1, 1, 1, 16).expand(1, 1, 64, 16)
    rq, rk = rope(q, k)
    s1 = (rq[0, 0, 10] * rk[0, 0, 7]).sum()
    s2 = (rq[0, 0, 30] * rk[0, 0, 27]).sum()
    assert torch.allclose(s1, s2, atol=1e-4)


def test_forward_and_causality():
    torch.manual_seed(0)
    model = Transformer(tiny_cfg()).eval()
    idx = torch.randint(0, 256, (2, 16))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 16, 256) and math.isfinite(loss.item())
    idx2 = idx.clone()
    idx2[:, 10:] = torch.randint(0, 256, (2, 6))
    logits2, _ = model(idx2)
    assert torch.allclose(logits[:, :10], logits2[:, :10], atol=1e-5)


def test_tied_embeddings():
    model = Transformer(tiny_cfg())
    assert model.lm_head.weight is model.tok_emb.weight


def test_all_zero_experts_gives_shared_only():
    torch.manual_seed(0)
    cfg = tiny_cfg(n_zero_experts=2, top_k=2, use_memory=False)
    moe = MoE(cfg).eval()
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
    cfg = tiny_cfg(n_experts=4, n_zero_experts=2, top_k=2)
    router = ZeroExpertRouter(cfg)
    idx, w = router(torch.randn(4096, 64))
    n_real = (idx < cfg.n_experts).sum(-1)
    assert set(n_real.unique().tolist()) <= {0, 1, 2}
    assert torch.allclose(w.sum(-1), torch.ones(4096))


def test_bias_balancing_converges():
    """보조 로스 없이 bias 만으로 실제 전문가 부하가 고르게, zero 비율이 목표로 수렴해야 한다."""
    torch.manual_seed(0)
    cfg = tiny_cfg(n_experts=4, n_zero_experts=2, top_k=2, target_zero_ratio=0.25,
                   bias_update_rate=1e-2, zero_bias_update_rate=1e-2)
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


def test_newton_schulz_orthogonalizes():
    G = torch.randn(64, 128)
    X = zeropower_via_newtonschulz5(G, steps=5).float()
    sv = torch.linalg.svdvals(X)
    assert sv.min() > 0.5 and sv.max() < 1.3


def test_param_split():
    model = Transformer(tiny_cfg())
    _, _, muon_names, adamw_names = split_params(model)
    assert all("norm" not in n and "tok_emb" not in n and "router" not in n for n in muon_names)
    assert any("router.gate" in n for n in adamw_names)
    assert any("tok_emb" in n for n in adamw_names)
    assert any(n.endswith("wq.weight") for n in muon_names)
    assert any("experts.0.w1" in n for n in muon_names)
    n_total = sum(p.numel() for p in model.parameters())
    n_split = sum(p.numel() for g in split_params(model)[:2] for p in g)
    assert n_total == n_split


def test_lr_schedule():
    assert lr_scale(0, 10, 100, 0.1) == 0.1
    assert lr_scale(9, 10, 100, 0.1) == 1.0
    assert abs(lr_scale(10, 10, 100, 0.1) - 1.0) < 1e-9
    assert abs(lr_scale(55, 10, 100, 0.1) - 0.55) < 1e-9
    assert abs(lr_scale(100, 10, 100, 0.1) - 0.1) < 1e-9


def test_overfit_single_batch_bf16_autocast():
    torch.manual_seed(0)
    model = Transformer(tiny_cfg())
    tc = TrainConfig(muon_lr=0.02, adamw_lr=3e-3)
    opt = build_optimizer(model, tc, "cpu")
    x = torch.randint(0, 256, (4, 32))
    first = None
    for _ in range(60):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, loss = model(x[:, :-1], x[:, 1:])
        loss.backward()
        opt.step()
        opt.zero_grad()
        model.update_router_biases()
        first = first if first is not None else loss.item()
    assert loss.item() < first * 0.5
