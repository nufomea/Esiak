import numpy as np
import torch

from esiak.data.dataset import MemoryTaskDataset, write_shard
from esiak.inference import MemorySession
from esiak.model import Transformer
from esiak.optim import split_params

from test_model import tiny_cfg


def make_model(**kw):
    torch.manual_seed(0)
    return Transformer(tiny_cfg(**kw))


def test_fresh_state_equals_default_weights():
    model = make_model().eval()
    x = torch.randint(0, 256, (2, 16))
    a, _ = model(x)
    b, _ = model(x, memory=model.init_memory_state(2))
    assert torch.allclose(a, b, atol=1e-5)


def test_write_lowers_memory_loss_and_freezes_main_params():
    model = make_model()
    state = model.init_memory_state(2)
    chunk = torch.randint(0, 256, (2, 16))
    losses = [model.memory_write(state, chunk).mean().item() for _ in range(20)]
    assert losses[-1] < losses[0] - 0.5
    assert all(p.grad is None for p in model.parameters())   # 기록은 메인 파라미터에 기울기를 남기지 않음
    assert state.step == 20


def test_per_sequence_memories_are_independent():
    model = make_model()
    state = model.init_memory_state(3)
    a, b = torch.randint(0, 256, (1, 16)), torch.randint(0, 256, (1, 16))
    for _ in range(3):
        model.memory_write(state, torch.cat([a, a, b]))
    d = state.deltas[0]["w1"]
    assert torch.allclose(d[0], d[1])           # 같은 컨텍스트 → 같은 기억
    assert not torch.allclose(d[0], d[2])       # 다른 컨텍스트 → 다른 기억
    # 시퀀스 0 의 출력은 시퀀스 0 의 기억에만 의존
    x = torch.randint(0, 256, (3, 8))
    full, _ = model(x, memory=state)
    state.deltas[0]["w1"][1].add_(1.0)  # 레이어 0, 시퀀스 1 의 기억만 변경
    changed, _ = model(x, memory=state)
    assert torch.allclose(full[0], changed[0]) and not torch.allclose(full[1], changed[1])


def test_read_grad_flows_to_init_not_delta():
    model = make_model()
    state = model.init_memory_state(2)
    model.memory_write(state, torch.randint(0, 256, (2, 16)))
    x = torch.randint(0, 256, (2, 8))
    _, loss = model(x, x, memory=state)
    loss.backward()
    assert model.blocks[1].ffn.memory.w1.grad is not None
    assert not state.deltas[0]["w1"].requires_grad


def test_reset_restores_default():
    model = make_model()
    state = model.init_memory_state(1)
    model.memory_write(state, torch.randint(0, 256, (1, 16)))
    assert state.deltas[0]["w2"].abs().sum() > 0
    state.reset()
    assert state.step == 0 and all(t.abs().sum() == 0 for t in state.tensors())


def test_memory_init_is_muon_param():
    _, _, muon_names, _ = split_params(make_model())
    assert any("ffn.memory.w1" in n for n in muon_names)


def test_session_writes_overflow_to_memory():
    model = make_model().eval()
    sess = MemorySession(model, batch_size=1, window=32)
    sess.feed(torch.randint(0, 256, (1, 70)))
    # 70 토큰 → 윈도 32 를 넘는 앞부분이 16 토큰 청크 단위로 기억에 기록됨
    assert sess.buffer.shape[1] <= 32 and sess.state.step == 3
    out = sess.generate(torch.randint(0, 256, (1, 4)), max_new_tokens=5)
    assert out.shape == (1, 5)
    sess.reset()
    assert sess.state.step == 0 and sess.buffer.shape[1] == 0


def test_memory_task_sampler(tmp_path):
    rng = np.random.default_rng(0)
    docs = []
    for n in [40, 300, 15, 500, 90, 260]:   # 다양한 길이의 문서, bos=2
        docs.append(np.concatenate([[2], rng.integers(10, 250, n), [3]]))
    write_shard(str(tmp_path / "train_0000.bin"), np.concatenate(docs * 20))
    ds = MemoryTaskDataset(str(tmp_path), "train", seq_len=32, chunk_len=64, n_write=3,
                           min_distractor=1, min_target_len=16, bos_id=2, seed=0)
    write, x, y, n_ctx = ds.get_memory_batch(64)
    assert write.shape == (64, 3, 64) and x.shape == y.shape == (64, 32)
    assert torch.equal(x[:, 1:], y[:, :-1])
    assert n_ctx.max() <= 2 and n_ctx.max() > 0         # 방해 청크는 항상 최소 1개
    # 문맥이 있는 샘플: 첫 문맥 청크는 문서 시작(<bos>)으로 시작해야 한다
    i = int(torch.nonzero(n_ctx > 0)[0])
    assert (write[i, :, 0] == 2).any()


def test_fp16_memory_write_scaler_skips_overflow():
    model = make_model()
    state = model.init_memory_state(2)
    chunk = torch.randint(0, 256, (2, 16))
    model.memory_scaler.scale = 1e30  # 의도적으로 넘침을 일으킴
    with torch.autocast("cpu", dtype=torch.float16):
        model.memory_write(state, chunk)
    assert model.memory_scaler.skipped == 1 and model.memory_scaler.scale == 5e29
    assert state.step == 0 and all(t.abs().sum() == 0 for t in state.tensors())  # 갱신 건너뜀
    model.memory_scaler.scale = 2.0 ** 16
    with torch.autocast("cpu", dtype=torch.float16):
        model.memory_write(state, chunk)
    assert state.step == 1 and torch.isfinite(state.deltas[0]["w1"]).all()


def test_scaler_not_used_without_fp16():
    model = make_model()
    model.memory_scaler.scale = 1e30
    state = model.init_memory_state(1)
    model.memory_write(state, torch.randint(0, 256, (1, 16)))  # fp32: 스케일러 미사용
    assert state.step == 1 and model.memory_scaler.skipped == 0
