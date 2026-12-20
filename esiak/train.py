"""1단계: 교과서 플레이 시퀀스 예측 (지도학습) + 기억 시험 평가.

손실 = 다음 키 CE + frame_coef × 다음 화면 BCE(픽셀 평균).
평가 (고정 시드 세션):
  ce        전체 결정의 키 예측 CE
  ce_onset  "움직임 시작" 결정: 교과서가 window 결정 이상 가만히 있다가 처음 움직이는 순간.
            이때 키 규칙(inverted)을 알려 주는 정보는 어텐션 창 밖에만 있다 → 기억이 있어야 맞힐 수 있다.
            (세션 초반 32 결정, 직전 32 결정 안에 규칙이 바뀐 경우는 제외)
  flip_*    규칙이 바뀐 뒤 경과 결정 구간별 CE (적응 곡선)
  frame     다음 화면 BCE
기억 모델은 기억 갱신을 끈 결과(nowrite_*)도 함께 잰다.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import ModelConfig, PongModel, shift_keys
from .plot import line_plot
from .pong import generate_sessions

FLIP_BINS = [(0, 16), (16, 32), (32, 64), (64, 128)]


@dataclasses.dataclass
class TrainConfig:
    out: str = "runs/memory"
    seq_len: int = 256
    batch: int = 32
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup: int = 100
    steps: int = 0            # 0 이면 시간 제한까지
    minutes: float = 15.0
    frame_coef: float = 10.0
    eps: float = 0.1          # 교과서 무작위 키 확률
    flip_prob: float = 0.5
    eval_every: int = 250
    eval_n: int = 256
    onset_gap: int = 8        # 움직임 시작 판정: 직전 이만큼 가만히
    log_every: int = 50
    threads: int = 0
    seed: int = 0


def batch_tensors(d: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.from_numpy(d["frames"]), torch.from_numpy(d["keys"])


def step_losses(model: PongModel, frames: torch.Tensor, keys: torch.Tensor, write: bool = True):
    """(B, T) 키 CE, (B, T) 화면 BCE."""
    out = model(frames[:, :-1], shift_keys(keys), write=write)
    B, T = keys.shape
    ce = F.cross_entropy(out["logits"].reshape(B * T, -1), keys.reshape(-1), reduction="none").view(B, T)
    acc = (out["logits"].argmax(-1) == keys).float()
    pred = model.predict_frame(out["h"], keys)
    target = frames[:, 1:].reshape(B, T, -1).float()
    bce = F.binary_cross_entropy_with_logits(pred, target, reduction="none").mean(-1)
    return ce, bce, acc


def eval_masks(d: dict, gap: int) -> dict:
    intent, flip = d["intent"], d["flip_t"][:, None]
    n, T = intent.shape
    t = np.arange(T)[None]
    moving = intent != 0
    idle_before = np.ones_like(moving)
    for j in range(1, gap + 1):
        prev = np.zeros_like(moving)
        prev[:, j:] = moving[:, :-j]
        idle_before &= ~prev
    recent_flip = (flip >= 0) & (t - flip >= 0) & (t - flip < 32)
    masks = {"all": np.ones_like(moving), "onset": moving & idle_before & (t >= 32) & ~recent_flip}
    for a, b in FLIP_BINS:
        masks[f"flip_{a}_{b}"] = (flip >= 0) & (t - flip >= a) & (t - flip < b)
    return masks


@torch.no_grad()
def evaluate(model: PongModel, data: dict, masks: dict, write: bool = True, bs: int = 64) -> dict:
    model.eval()
    ces, bces, accs = [], [], []
    frames, keys = batch_tensors(data)
    for i in range(0, len(keys), bs):
        ce, bce, acc = step_losses(model, frames[i:i + bs], keys[i:i + bs], write=write)
        ces.append(ce), bces.append(bce), accs.append(acc)
    model.train()
    ce, bce, acc = torch.cat(ces).numpy(), torch.cat(bces).numpy(), torch.cat(accs).numpy()
    res = {"frame": float(bce.mean())}
    for name, m in masks.items():
        res[f"ce_{name}" if not name.startswith("flip") else name] = float(ce[m].mean()) if m.any() else float("nan")
        if name in ("all", "onset"):
            res[f"acc_{name}"] = float(acc[m].mean()) if m.any() else float("nan")
    res["n_onset"] = int(masks["onset"].sum())
    return res


def train(tc: TrainConfig, mc: ModelConfig) -> dict:
    if tc.threads:
        torch.set_num_threads(tc.threads)
    torch.manual_seed(tc.seed)
    os.makedirs(tc.out, exist_ok=True)
    rng = np.random.default_rng(tc.seed)
    model = PongModel(mc)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    ckpt_path = os.path.join(tc.out, "ckpt.pt")
    step, history = 0, {"train": [], "eval": []}
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["model_config"] == mc.to_dict():
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            step, history = ck["step"], ck["history"]
            rng = np.random.default_rng(tc.seed + step)
            print(f"[train] 이어서 학습: step {step}")
        else:
            print("[train] 체크포인트 모델 설정이 달라 새로 시작")
    with open(os.path.join(tc.out, "config.json"), "w") as f:
        json.dump({"train": dataclasses.asdict(tc), "model": mc.to_dict()}, f, indent=1)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] 파라미터 {n_params / 1e6:.2f}M  기억={mc.memory}  창={mc.window}  출력={tc.out}", flush=True)

    eval_data = generate_sessions(tc.eval_n, tc.seq_len, np.random.default_rng(12345), eps=tc.eps,
                                  flip_prob=1.0)
    masks = eval_masks(eval_data, tc.onset_gap)

    def do_eval():
        res = {"step": step, **evaluate(model, eval_data, masks)}
        if mc.memory:
            res.update({f"nowrite_{k}": v for k, v in evaluate(model, eval_data, masks, write=False).items()})
        history["eval"].append(res)
        keys = ["ce_all", "ce_onset", "acc_onset", "flip_0_16", "flip_16_32", "flip_64_128", "frame"]
        msg = "  ".join(f"{k} {res[k]:.4f}" for k in keys)
        if mc.memory:
            msg += f"  | 기록 끔: ce_onset {res['nowrite_ce_onset']:.4f} flip_0_16 {res['nowrite_flip_0_16']:.4f}"
        print(f"[eval] step {step}  {msg}", flush=True)

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "history": history,
                    "model_config": mc.to_dict(), "train_config": dataclasses.asdict(tc)}, ckpt_path)
        with open(os.path.join(tc.out, "metrics.json"), "w") as f:
            json.dump(history, f, indent=1)
        plot_history(history, os.path.join(tc.out, "curves.png"))

    t0 = time.time()
    acc_loss = {"ce": 0.0, "frame": 0.0, "n": 0}
    while True:
        elapsed = (time.time() - t0) / 60
        if (tc.steps and step >= tc.steps) or (not tc.steps and elapsed >= tc.minutes):
            break
        lr = tc.lr * min(1.0, (step + 1) / tc.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        d = generate_sessions(tc.batch, tc.seq_len, rng, eps=tc.eps, flip_prob=tc.flip_prob)
        frames, keys = batch_tensors(d)
        ce, bce, _ = step_losses(model, frames, keys)
        loss = ce.mean() + tc.frame_coef * bce.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        acc_loss["ce"] += ce.mean().item()
        acc_loss["frame"] += bce.mean().item()
        acc_loss["n"] += 1
        if step % tc.log_every == 0:
            n = acc_loss["n"]
            rec = {"step": step, "ce": acc_loss["ce"] / n, "frame": acc_loss["frame"] / n,
                   "grad": float(gn), "min": (time.time() - t0) / 60}
            history["train"].append(rec)
            print(f"[train] step {step}  ce {rec['ce']:.4f}  frame {rec['frame']:.5f}  grad {rec['grad']:.2f}"
                  f"  {rec['min']:.1f}분", flush=True)
            acc_loss = {"ce": 0.0, "frame": 0.0, "n": 0}
        if step % tc.eval_every == 0:
            do_eval()
            save()
    if not history["eval"] or history["eval"][-1]["step"] != step:
        do_eval()
    save()
    return history


def plot_history(history: dict, path: str) -> None:
    ev = history["eval"]
    if not ev:
        return
    series = {"train ce": [(r["step"], r["ce"]) for r in history["train"]],
              "eval ce": [(r["step"], r["ce_all"]) for r in ev],
              "eval ce onset": [(r["step"], r["ce_onset"]) for r in ev],
              "eval flip 0-16": [(r["step"], r["flip_0_16"]) for r in ev]}
    if "nowrite_ce_onset" in ev[0]:
        series["no-write ce onset"] = [(r["step"], r["nowrite_ce_onset"]) for r in ev]
    line_plot(series, path, title="key prediction CE", xlabel="step")


def parse(argv=None) -> tuple[TrainConfig, ModelConfig]:
    p = argparse.ArgumentParser(description="Esiak 1단계: 퐁 교과서 시퀀스 예측")
    for cls in (TrainConfig, ModelConfig):
        for f in dataclasses.fields(cls):
            typ = f.type if not isinstance(f.type, str) else {"int": int, "float": float, "str": str,
                                                               "bool": bool}[f.type]
            if typ is bool:
                p.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes", "on"),
                               default=f.default)
            else:
                p.add_argument(f"--{f.name}", type=typ, default=f.default)
    a = vars(p.parse_args(argv))
    tc = TrainConfig(**{f.name: a[f.name] for f in dataclasses.fields(TrainConfig)})
    mc = ModelConfig(**{f.name: a[f.name] for f in dataclasses.fields(ModelConfig)})
    return tc, mc


def main(argv=None) -> None:
    tc, mc = parse(argv)
    train(tc, mc)


if __name__ == "__main__":
    main()
