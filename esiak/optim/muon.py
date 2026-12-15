"""Muon: MomentUm Orthogonalized by Newton-Schulz.

은닉층의 2D 가중치 행렬 전용. 모멘텀(Nesterov) 업데이트를 Newton-Schulz 반복으로 근사 직교화한 뒤 적용한다.
참고: Keller Jordan, "Muon: An optimizer for hidden layers in neural networks" (2024).
"""
from __future__ import annotations

import torch
from torch.optim import Optimizer


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """G 의 직교 성분(UV^T)을 5차 Newton-Schulz 반복으로 근사한다. bf16 으로 계산."""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - mom)
                update = g.lerp(buf, mom) if group["nesterov"] else buf
                if update.ndim > 2:  # conv 등은 2D 로 펼침
                    update = update.view(update.size(0), -1)
                update = zeropower_via_newtonschulz5(update, steps=group["ns_steps"])
                # 직사각 행렬의 업데이트 RMS 를 형태와 무관하게 맞추기 위한 스케일
                scale = max(1.0, p.size(0) / update.size(-1)) ** 0.5
                if wd != 0:
                    p.mul_(1 - lr * wd)
                p.add_(update.view_as(p).to(p.dtype), alpha=-lr * scale)
        return loss
