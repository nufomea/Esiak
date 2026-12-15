"""추론 중에도 학습하는 기억 세션.

* 세션이 시작되면 기억은 기본값(W0, Δ=0)으로 초기화된다.  `reset()` 으로 새 세션을 시작한다.
* 어텐션은 최근 `window` 토큰만 본다.  버퍼가 window 를 넘으면 가장 오래된 청크(memory_chunk_len)를
  기억에 기록(별도 Adam 으로 학습)하고 버퍼에서 뺀다 → 컨텍스트 윈도를 넘어선 내용은 기억으로 이어진다.
  학습 때와 같이 "기억에 쓴 내용 바로 다음부터 어텐션이 시작" 하는 구조다.
* `memorize(tokens)` 로 문서/지식을 직접 기억에 쓸 수도 있다 (어텐션 버퍼에는 넣지 않음).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import Transformer


class MemorySession:
    def __init__(self, model: Transformer, batch_size: int = 1, window: int | None = None):
        assert model.cfg.use_memory
        self.model = model
        self.window = window or model.cfg.max_seq_len
        self.chunk = model.cfg.memory_chunk_len
        assert self.chunk <= self.window
        device = model.tok_emb.weight.device
        self.state = model.init_memory_state(batch_size, device)
        self.buffer = torch.zeros(batch_size, 0, dtype=torch.long, device=device)

    def reset(self) -> None:
        """새 세션: 기억과 기억 옵티마이저 상태, 어텐션 버퍼를 모두 초기화."""
        self.state.reset()
        self.buffer = self.buffer[:, :0]

    def memorize(self, tokens: torch.Tensor) -> None:
        """tokens (B, L) 를 청크 단위로 기억에 기록한다."""
        self.model.memory_write_sequence(self.state, tokens.to(self.buffer.device))

    def feed(self, tokens: torch.Tensor) -> None:
        """tokens (B, L) 를 컨텍스트에 추가. 윈도를 넘친 앞부분은 청크 단위로 기억에 기록된다."""
        self.buffer = torch.cat([self.buffer, tokens.to(self.buffer.device)], dim=1)
        while self.buffer.shape[1] > self.window:
            self.model.memory_write(self.state, self.buffer[:, :self.chunk])
            self.buffer = self.buffer[:, self.chunk:]

    @torch.no_grad()
    def next_logits(self) -> torch.Tensor:
        logits, _ = self.model(self.buffer, memory=self.state)
        return logits[:, -1, :]

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, eos_id: int | None = None) -> torch.Tensor:
        self.feed(prompt)
        out = []
        for _ in range(max_new_tokens):
            logits = self.next_logits() / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits.float(), dim=-1), 1)
            out.append(nxt)
            self.feed(nxt)
            if eos_id is not None and bool((nxt == eos_id).all()):
                break
        return torch.cat(out, dim=1) if out else prompt[:, :0]
