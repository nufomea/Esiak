"""Pre-norm Transformer (RMSNorm -> Attention / MoE -> residual)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .attention import Attention
from .layers import RMSNorm
from .memory import MEMORY_KEYS, MemoryAdam, MemoryGradScaler, MemoryState, fp16_autocast_active
from .moe import MoE, ZeroExpertRouter


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = MoE(cfg)

    def forward(self, x: torch.Tensor, memory_delta: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x), memory_delta)
        return x


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # 잔차 경로로 들어가는 출력 투영은 깊이에 따라 축소 (GPT-2 방식). 기억 신경망은 자체 초기화.
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
        self.memory_optimizer = (
            MemoryAdam(cfg.memory_lr, cfg.memory_betas, cfg.memory_eps, cfg.memory_weight_decay)
            if cfg.use_memory else None
        )
        self.memory_scaler = MemoryGradScaler()  # fp16 autocast 일 때만 쓰인다

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, memory: MemoryState | None = None):
        """memory 가 주어지면 각 레이어 기억 신경망이 W0 + Δ(detach, 프리즈) 로 동작한다.
        None 이면 기본값 W0 (= 새 세션) 로 동작한다."""
        x = self.tok_emb(idx)
        for i, block in enumerate(self.blocks):
            delta = None
            if memory is not None:
                delta = {k: v.detach() for k, v in memory.deltas[i].items()}
            x = block(x, delta)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        return logits, loss

    # ------------------------------------------------------------------ 기억 신경망 (TTT)
    def init_memory_state(self, batch_size: int, device=None) -> MemoryState:
        """새 세션의 기억 상태 (Δ=0 → 모든 시퀀스가 같은 기본값 W0)."""
        assert self.cfg.use_memory, "use_memory=False 인 모델입니다."
        device = device or self.tok_emb.weight.device
        return MemoryState.zeros([b.ffn.memory.shapes() for b in self.blocks], batch_size, device)

    def memory_write(self, state: MemoryState, tokens: torch.Tensor, steps: int | None = None) -> torch.Tensor:
        """한 청크(tokens: (B, C))를 기억에 기록한다.  메인 파라미터는 고정, Δ 만 기억 전용 Adam 으로 갱신.

        작은 기억 모델: 임베딩 → 1번 레이어 어텐션(잔차) → [RMSNorm → 기억_l → 잔차] x L → 최종 norm → lm_head.
        반환: 마지막 갱신 직전의 시퀀스별 NTP 로스 (B,).
        """
        assert state.batch_size == tokens.shape[0]
        steps = steps or self.cfg.memory_steps_per_chunk
        b0 = self.blocks[0]
        with torch.no_grad():
            x = self.tok_emb(tokens)
            x = (x + b0.attn(b0.attn_norm(x))).detach()
        targets = tokens[:, 1:].reshape(-1)
        lm_w = self.lm_head.weight.detach()
        per_sample = None
        scaler = self.memory_scaler if fp16_autocast_active(tokens.device.type) else None
        for _ in range(steps):
            leaves = [t.detach().requires_grad_(True) for t in state.tensors()]
            it = iter(leaves)
            deltas = [{k: next(it) for k in MEMORY_KEYS} for _ in self.blocks]
            with torch.enable_grad():
                h = x
                for block, d in zip(self.blocks, deltas):
                    h = h + block.ffn.memory(block.ffn_norm(h, detach_weight=True), d, detach_base=True).to(h.dtype)
                logits = F.linear(self.norm(h, detach_weight=True), lm_w)[:, :-1]
                tok_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets, reduction="none")
                per_sample = tok_loss.view(tokens.shape[0], -1).mean(1)
                # 합의 기울기 = 시퀀스별 로스의 기울기 (각 Δ 는 자기 시퀀스에만 영향)
                total = per_sample.sum()
                if scaler is not None:
                    total = total * scaler.scale
                grads = torch.autograd.grad(total, leaves)
            if scaler is not None:
                grads = [g.float() / scaler.scale for g in grads]
                finite = bool(torch.stack([torch.isfinite(g).all() for g in grads]).all())
                scaler.update(finite)
                if not finite:
                    continue  # 넘침(overflow): 이번 갱신은 건너뛰고 더 작은 scale 로 다음 스텝
            self.memory_optimizer.step(state, list(grads))
        per_sample = per_sample.detach()
        state.write_losses.append(per_sample.mean().item())
        return per_sample

    def memory_write_sequence(self, state: MemoryState, tokens: torch.Tensor) -> None:
        """긴 토큰열을 memory_chunk_len 단위 청크로 나눠 순서대로 기록 (RNN 처럼)."""
        C = self.cfg.memory_chunk_len
        for s in range(0, tokens.shape[1], C):
            chunk = tokens[:, s:s + C]
            if chunk.shape[1] >= 2:
                self.memory_write(state, chunk)

    # ------------------------------------------------------------------ MoE 균형 조정
    def routers(self) -> list[ZeroExpertRouter]:
        return [m for m in self.modules() if isinstance(m, ZeroExpertRouter)]

    @torch.no_grad()
    def update_router_biases(self) -> dict[str, float]:
        """모든 레이어 라우터의 bias 를 갱신하고 레이어 평균 통계를 반환한다."""
        all_stats = [r.update_bias() for r in self.routers()]
        all_stats = [s for s in all_stats if s]
        if not all_stats:
            return {}
        return {k: sum(s[k] for s in all_stats) / len(all_stats) for k in all_stats[0]}

    # ------------------------------------------------------------------ 파라미터 수
    def num_params(self) -> dict[str, int]:
        cfg = self.cfg
        total = sum(p.numel() for p in self.parameters())
        expert = sum(p.numel() for p in self.blocks[0].ffn.experts[0].parameters())
        # (기억 신경망 W0 는 공유 전문가처럼 항상 활성 → active 에 포함)
        routed_inactive_per_layer = expert * (cfg.n_experts - cfg.top_k)  # 최대 k 개 활성 가정
        active = total - routed_inactive_per_layer * cfg.n_layers
        return {"total": total, "active_max": active, "active_min": active - expert * cfg.top_k * cfg.n_layers}

    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None,
                 top_p: float | None = None, eos_id=None, pad_id: int = 0, memory: MemoryState | None = None):
        """샘플링 생성 (esiak.sampling.generate). 기억은 읽기만 한다.
        추론 중 기억 기록까지 하려면 esiak.inference.MemorySession 을 쓴다."""
        from ..sampling import generate

        return generate(self, idx, max_new_tokens, temperature, top_k, top_p, eos_id, pad_id, memory)
