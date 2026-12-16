import torch

from esiak.inference import MemorySession
from esiak.model import Transformer
from esiak.sampling import apply_top_k, apply_top_p, generate_with, sample_next

from test_model import tiny_cfg


def test_greedy_when_temperature_zero():
    logits = torch.tensor([[0.1, 3.0, 0.5], [2.0, 0.0, 1.0]])
    assert sample_next(logits, temperature=0).flatten().tolist() == [1, 0]


def test_top_k_keeps_k_tokens():
    logits = torch.tensor([[1.0, 4.0, 3.0, 2.0]])
    kept = torch.isfinite(apply_top_k(logits, 2))
    assert kept.tolist() == [[False, True, True, False]]
    g = torch.Generator().manual_seed(0)
    draws = {sample_next(logits, 1.0, top_k=2, generator=g).item() for _ in range(200)}
    assert draws == {1, 2}


def test_top_p_keeps_nucleus():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    logits = probs.log()
    assert torch.isfinite(apply_top_p(logits, 0.7)).tolist() == [[True, True, False, False]]
    assert torch.isfinite(apply_top_p(logits, 0.85)).tolist() == [[True, True, True, False]]
    assert torch.isfinite(apply_top_p(logits, 0.01)).tolist() == [[True, False, False, False]]  # 최소 1개
    shuffled = logits[:, [2, 0, 3, 1]]  # 정렬 안 된 순서에서도 같은 토큰을 남겨야 함
    assert torch.isfinite(apply_top_p(shuffled, 0.7)).tolist() == [[False, True, False, True]]


def test_generate_stops_at_eos_and_pads():
    # 시퀀스 0 은 바로 eos(3), 시퀀스 1 은 계속 토큰 5 를 낸다
    step = {"n": 0}

    def next_logits():
        step["n"] += 1
        logits = torch.full((2, 10), -1e9)
        logits[0, 3] = 0
        logits[1, 5] = 0
        if step["n"] >= 4:
            logits[1, 5], logits[1, 3] = -1e9, 0
        return logits

    out = generate_with(next_logits, lambda t: None, 2, "cpu", max_new_tokens=10, temperature=0, eos_id=3, pad_id=0)
    assert out.tolist() == [[3, 0, 0, 0], [5, 5, 5, 3]]


def test_eos_list_and_max_tokens():
    out = generate_with(lambda: torch.zeros(1, 10), lambda t: None, 1, "cpu", max_new_tokens=7,
                        temperature=1.0, eos_id=[])
    assert out.shape == (1, 7)


def test_model_and_session_generate():
    torch.manual_seed(0)
    model = Transformer(tiny_cfg()).eval()
    idx = torch.randint(0, 256, (2, 5))
    out = model.generate(idx, 6, temperature=0.8, top_k=20, top_p=0.9, eos_id=3)
    assert out.shape[0] == 2 and 6 <= out.shape[1] <= 11 and torch.equal(out[:, :5], idx)
    sess = MemorySession(model, batch_size=1, window=32)
    new = sess.generate(torch.randint(0, 256, (1, 30)), 20, temperature=1.0, top_p=0.9)
    assert new.shape == (1, 20) and sess.state.step >= 1   # 윈도를 넘은 부분은 기억에 기록됨
