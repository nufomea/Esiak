"""Muon + AdamW 파라미터 분배, warmup + cosine 스케줄러."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..config import TrainConfig
from .muon import Muon

# 2D 이지만 관례상 AdamW 로 학습하는 파라미터 (이름 일부 일치)
ADAMW_2D_KEYWORDS = ("tok_emb", "lm_head", "router.gate",
                     # 게임 모델의 입력 임베딩과 출력 헤드
                     "patch_embed", "pos_emb", "readout_emb", "action_emb", "_head")


def split_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter], list[str], list[str]]:
    """(muon_params, adamw_params, muon_names, adamw_names). 묶인(tied) 파라미터는 한 번만 포함된다."""
    muon, adamw, muon_names, adamw_names = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and not any(k in name for k in ADAMW_2D_KEYWORDS):
            muon.append(p)
            muon_names.append(name)
        else:
            adamw.append(p)
            adamw_names.append(name)
    return muon, adamw, muon_names, adamw_names


class OptimizerBundle:
    """여러 옵티마이저를 하나처럼 다루는 래퍼 (step / zero_grad / state_dict / lr 스케줄)."""

    def __init__(self, optimizers: dict[str, torch.optim.Optimizer]):
        self.optimizers = optimizers
        for opt in optimizers.values():
            for g in opt.param_groups:
                g["initial_lr"] = g["lr"]

    def step(self) -> None:
        for opt in self.optimizers.values():
            opt.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers.values():
            opt.zero_grad(set_to_none=set_to_none)

    def set_lr_scale(self, scale: float) -> None:
        for opt in self.optimizers.values():
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * scale

    def lrs(self) -> dict[str, float]:
        return {k: opt.param_groups[0]["lr"] for k, opt in self.optimizers.items()}

    def state_dict(self) -> dict:
        return {k: opt.state_dict() for k, opt in self.optimizers.items()}

    def load_state_dict(self, sd: dict) -> None:
        for k, opt in self.optimizers.items():
            opt.load_state_dict(sd[k])
            for g in opt.param_groups:  # 설정 변경을 반영하도록 initial_lr 은 현재 설정을 유지
                g.setdefault("initial_lr", g["lr"])


def build_optimizer(model: nn.Module, cfg: TrainConfig, device_type: str = "cuda") -> OptimizerBundle:
    muon_params, adamw_params, _, _ = split_params(model)
    muon = Muon(
        muon_params,
        lr=cfg.muon_lr,
        momentum=cfg.muon_momentum,
        ns_steps=cfg.muon_ns_steps,
        weight_decay=cfg.muon_weight_decay,
    )
    adamw = torch.optim.AdamW(
        adamw_params,
        lr=cfg.adamw_lr,
        betas=cfg.adamw_betas,
        eps=cfg.adamw_eps,
        weight_decay=cfg.adamw_weight_decay,
        fused=(device_type == "cuda"),
    )
    return OptimizerBundle({"muon": muon, "adamw": adamw})


def lr_scale(step: int, warmup_steps: int, max_steps: int, min_lr_ratio: float) -> float:
    """선형 warmup 후 cosine 감쇠. peak 대비 배율을 반환한다 (1.0 -> min_lr_ratio)."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr_ratio
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine
