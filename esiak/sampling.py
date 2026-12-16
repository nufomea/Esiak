"""샘플링: temperature, top-k, top-p(nucleus), 최대 생성 토큰 수, 종료 토큰(eos_id).

* `sample_next(logits, ...)`  : 마지막 위치 logits (B, V) → 다음 토큰 (B, 1)
* `generate(model, idx, ...)` : 자기회귀 생성.  eos_id 가 나온 시퀀스는 그 뒤를 pad_id 로 채우고,
                                 모든 시퀀스가 끝나면 멈춘다.
* `generate_text(model, tok, text, ...)` : base 모델 형식 `<|시작|> 텍스트` 로 시작해 `<|종료|>` 에서 멈춘다.
"""
from __future__ import annotations

from typing import Callable, Sequence

import torch
import torch.nn.functional as F

EosType = int | Sequence[int] | None


def _eos_tensor(eos_id: EosType, device) -> torch.Tensor | None:
    if eos_id is None:
        return None
    ids = [eos_id] if isinstance(eos_id, int) else list(eos_id)
    return torch.tensor(ids, dtype=torch.long, device=device) if ids else None


def apply_top_k(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    if top_k is None or top_k <= 0 or top_k >= logits.size(-1):
        return logits
    kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


def apply_top_p(logits: torch.Tensor, top_p: float | None) -> torch.Tensor:
    """누적 확률이 top_p 에 도달하는 최소 토큰 집합만 남긴다 (최소 1개는 항상 유지)."""
    if top_p is None or top_p >= 1.0:
        return logits
    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
    probs = F.softmax(sorted_logits, dim=-1)
    # 자기 자신을 빼고 앞쪽 누적 확률이 이미 top_p 이상이면 제거
    remove = (probs.cumsum(dim=-1) - probs) >= top_p
    remove[..., 0] = False
    mask = torch.zeros_like(remove).scatter(-1, sorted_idx, remove)
    return logits.masked_fill(mask, float("-inf"))


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                top_p: float | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: (B, V) → (B, 1).  temperature <= 0 이면 greedy(argmax)."""
    logits = logits.float()
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator)


@torch.no_grad()
def generate_with(next_logits: Callable[[], torch.Tensor], feed: Callable[[torch.Tensor], None], batch_size: int,
                  device, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
                  top_p: float | None = None, eos_id: EosType = None, pad_id: int = 0,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """공통 생성 루프.  next_logits() 로 다음 logits 을 받고 feed(tokens) 로 컨텍스트에 추가한다.
    반환: 새로 생성한 토큰 (B, n).  eos 는 포함되고, eos 이후 위치는 pad_id."""
    eos = _eos_tensor(eos_id, device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    out = []
    for _ in range(max_new_tokens):
        nxt = sample_next(next_logits(), temperature, top_k, top_p, generator)
        nxt = nxt.masked_fill(finished[:, None], pad_id)
        out.append(nxt)
        if eos is not None:
            finished |= torch.isin(nxt[:, 0], eos)
        if bool(finished.all()):
            break
        feed(nxt)
    if not out:
        return torch.zeros(batch_size, 0, dtype=torch.long, device=device)
    return torch.cat(out, dim=1)


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
             top_p: float | None = None, eos_id: EosType = None, pad_id: int = 0, memory=None,
             generator: torch.Generator | None = None) -> torch.Tensor:
    """기억은 읽기만 하는 단순 생성 (어텐션 윈도 = max_seq_len).  반환: idx 뒤에 생성 토큰을 붙인 (B, T+n).
    추론 중 기억 기록까지 하려면 esiak.inference.MemorySession.generate 를 쓴다."""
    state = {"idx": idx}
    window = model.cfg.max_seq_len

    def next_logits():
        logits, _ = model(state["idx"][:, -window:], memory=memory)
        return logits[:, -1, :]

    def feed(tokens):
        state["idx"] = torch.cat([state["idx"], tokens], dim=1)

    new = generate_with(next_logits, feed, idx.shape[0], idx.device, max_new_tokens, temperature, top_k, top_p,
                        eos_id, pad_id, generator)
    return torch.cat([idx, new], dim=1)


@torch.no_grad()
def generate_text(model, tok, text: str, max_new_tokens: int = 256, temperature: float = 0.8,
                  top_k: int | None = 50, top_p: float | None = 0.95, session=None, add_sos: bool = True,
                  eos_id: EosType = "default") -> str:
    """base 모델 텍스트 생성: `<|시작|> text` 로 시작해 `<|종료|>` 가 나오면 멈춘다.
    session(MemorySession) 을 주면 그 세션의 기억을 쓰고, 윈도를 넘는 내용은 기억에 기록된다."""
    device = next(model.parameters()).device
    ids = torch.tensor([tok.encode(text, add_sos=add_sos)], dtype=torch.long, device=device)
    eos = tok.eos_id if eos_id == "default" else eos_id
    if session is not None:
        new = session.generate(ids, max_new_tokens, temperature, top_k, top_p, eos_id=eos, pad_id=tok.pad_id)
    else:
        new = generate(model, ids, max_new_tokens, temperature, top_k, top_p, eos_id=eos,
                       pad_id=tok.pad_id)[:, ids.shape[1]:]
    return tok.decode(new[0].tolist())
