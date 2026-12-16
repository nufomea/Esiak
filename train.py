"""사전학습 스크립트 (Colab 단일 GPU 기준).

예)
  python train.py                                   # 기본 설정
  python train.py --config configs/base.json        # JSON 설정 파일
  python train.py --max_steps 200 --micro_batch_size 8 --out_dir checkpoints/debug
설정 키는 esiak/config.py 의 ModelConfig / TrainConfig 필드 이름을 그대로 쓴다.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import time
from contextlib import nullcontext

import torch

from esiak.config import Config, ModelConfig, TrainConfig
from esiak.data import MemoryTaskDataset, TokenShardDataset
from esiak.model import Transformer
from esiak.optim import build_optimizer, lr_scale
from esiak.utils import ensure_dir


# ---------------------------------------------------------------------------- 설정
def _parse_value(field: dataclasses.Field, raw: str):
    if raw.lower() in ("none", "null"):
        return None
    t = str(field.type)
    if "bool" in t:
        return raw.lower() in ("1", "true", "yes", "y")
    if "tuple" in t:
        return tuple(float(v) for v in raw.split(","))
    if "int" in t and "float" not in t:
        return int(float(raw))
    if "float" in t:
        return float(raw)
    return raw


def parse_config() -> Config:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="JSON 설정 파일 경로")
    fields = {}
    for cls in (ModelConfig, TrainConfig):
        for f in dataclasses.fields(cls):
            fields[f.name] = (cls, f)
            ap.add_argument(f"--{f.name}", default=None, type=str)
    args = ap.parse_args()

    cfg = Config.load(args.config) if args.config else Config()
    for name, (cls, f) in fields.items():
        raw = getattr(args, name)
        if raw is None:
            continue
        target = cfg.model if cls is ModelConfig else cfg.train
        setattr(target, name, _parse_value(f, raw))
    cfg.model.max_seq_len = max(cfg.model.max_seq_len, cfg.train.seq_len)
    return cfg


# ---------------------------------------------------------------------------- 유틸
def resolve_dtype(name: str, device_type: str) -> torch.dtype:
    """auto: bf16 지원 GPU(A100/L4 등)는 bf16, 아니면(T4/P100) fp16 + GradScaler.  CPU 는 bf16 autocast."""
    if name == "auto":
        name = "bfloat16" if (device_type != "cuda" or torch.cuda.is_bf16_supported()) else "float16"
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]
    if device_type != "cuda":
        return torch.bfloat16 if dtype != torch.float32 else torch.float32  # CPU autocast 는 bf16
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        print("[warn] 이 GPU 는 bf16 을 지원하지 않습니다 (예: T4). float16 + GradScaler 로 대체합니다.")
        return torch.float16
    return dtype


def memory_forward(model, raw_model, batch, ctx):
    """기억 과제 한 배치: (1) 새 세션 기억에 청크를 순서대로 기록 (2) 기억 프리즈 후 목표 구간 예측."""
    write, x, y, _ = batch
    state = raw_model.init_memory_state(x.shape[0])
    with ctx:
        for i in range(write.shape[1]):
            raw_model.memory_write(state, write[:, i])
        _, loss = model(x, y, memory=state)
    return loss, state


def get_batch(data, cfg: TrainConfig, device, use_memory: bool):
    if use_memory:
        return data.get_memory_batch(cfg.micro_batch_size, device)
    return data.get_batch(cfg.micro_batch_size, device)


@torch.no_grad()
def evaluate(model, raw_model, data, cfg: TrainConfig, ctx, device, use_memory: bool) -> dict[str, float]:
    """val loss.  기억 모델이면 같은 배치에서 '기억 사용' 과 '기억 없음(기본값 W0)' 을 비교한다."""
    model.eval()
    mem, nomem = [], []
    for _ in range(cfg.eval_steps):
        batch = get_batch(data, cfg, device, use_memory)
        if use_memory:
            loss, _ = memory_forward(model, raw_model, batch, ctx)
            mem.append(loss.item())
            x, y = batch[1], batch[2]
        else:
            x, y = batch
        with ctx:
            _, loss = model(x, y)
        nomem.append(loss.item())
    model.train()
    out = {"val_nomem": sum(nomem) / len(nomem)}
    if mem:
        out["val"] = sum(mem) / len(mem)
        out["mem_gain"] = out["val_nomem"] - out["val"]
    else:
        out["val"] = out["val_nomem"]
    return out


def save_checkpoint(path: str, raw_model, opt, scaler, step: int, cfg: Config, best_val: float) -> None:
    tmp = path + ".tmp"
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "step": step,
            "config": cfg.to_dict(),
            "best_val": best_val,
        },
        tmp,
    )
    os.replace(tmp, path)  # 저장 도중 끊겨도 기존 체크포인트가 깨지지 않도록


# ---------------------------------------------------------------------------- 메인
def main() -> None:
    cfg = parse_config()
    mc, tc = cfg.model, cfg.train
    torch.manual_seed(tc.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_type = "cuda" if device == "cuda" else "cpu"
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = resolve_dtype(tc.dtype, device_type)
    ctx = nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device_type, dtype=dtype)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None

    ensure_dir(tc.out_dir)
    meta_path = os.path.join(tc.data_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        if meta["vocab_size"] != mc.vocab_size:
            print(f"[info] vocab_size {mc.vocab_size} -> {meta['vocab_size']} (데이터 meta.json 기준)")
            mc.vocab_size = meta["vocab_size"]

    use_memory = mc.use_memory
    if use_memory:
        bos_id = meta["bos_id"] if os.path.exists(meta_path) else 2
        mk = lambda split, seed: MemoryTaskDataset(  # noqa: E731
            tc.data_dir, split, tc.seq_len, mc.memory_chunk_len, tc.n_write_chunks,
            tc.min_distractor_chunks, tc.min_target_len, bos_id=bos_id, seed=seed)
        train_data, val_data = mk("train", tc.seed), mk("val", tc.seed + 1)
    else:
        train_data = TokenShardDataset(tc.data_dir, "train", tc.seq_len, seed=tc.seed)
        val_data = TokenShardDataset(tc.data_dir, "val", tc.seq_len, seed=tc.seed + 1)

    model = Transformer(mc).to(device)
    opt = build_optimizer(model, tc, device_type)

    step, best_val = 0, float("inf")
    ckpt_path = os.path.join(tc.out_dir, "ckpt.pt")
    if tc.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        step, best_val = ckpt["step"], ckpt.get("best_val", float("inf"))
        print(f"[resume] {ckpt_path} step={step}")
    cfg.save(os.path.join(tc.out_dir, "config.json"))

    raw_model = model
    if tc.compile:
        model = torch.compile(model)

    n = raw_model.num_params()
    tokens_per_step = tc.micro_batch_size * tc.grad_accum_steps * tc.seq_len  # 목표(읽기) 토큰 기준
    print(f"[model] total {n['total']/1e6:.1f}M | active {n['active_min']/1e6:.1f}M~{n['active_max']/1e6:.1f}M")
    print(f"[data] train {train_data.num_tokens/1e6:.1f}M tok | val {val_data.num_tokens/1e6:.1f}M tok "
          f"| {tokens_per_step:,} tok/step | device={device} dtype={dtype}")
    if use_memory:
        print(f"[memory] 기록 {tc.n_write_chunks} 청크 x {mc.memory_chunk_len} 토큰 (방해 청크 >= {tc.min_distractor_chunks})"
              f" | 기억 Adam lr {mc.memory_lr} x {mc.memory_steps_per_chunk} step/청크")

    model.train()
    t0 = time.time()
    t_start = time.time()
    if tc.time_limit_hours > 0:
        print(f"[time] {tc.time_limit_hours:.2f}시간이 지나면 체크포인트를 저장하고 종료합니다.")
    while step < tc.max_steps:
        scale = lr_scale(step, tc.warmup_steps, tc.max_steps, tc.min_lr_ratio)
        opt.set_lr_scale(scale)

        loss_accum, write_first, write_last, ctx_frac = 0.0, 0.0, 0.0, 0.0
        for _ in range(tc.grad_accum_steps):
            batch = get_batch(train_data, tc, device, use_memory)
            if use_memory:
                loss, state = memory_forward(model, raw_model, batch, ctx)
                if state.write_losses:
                    write_first += state.write_losses[0] / tc.grad_accum_steps
                    write_last += state.write_losses[-1] / tc.grad_accum_steps
                ctx_frac += (batch[3] > 0).float().mean().item() / tc.grad_accum_steps
            else:
                x, y = batch
                with ctx:
                    _, loss = model(x, y)
            loss = loss / tc.grad_accum_steps
            loss_accum += loss.item()
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if scaler is not None:
            for o in opt.optimizers.values():
                scaler.unscale_(o)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tc.grad_clip)
        if scaler is not None:
            for o in opt.optimizers.values():
                scaler.step(o)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        moe_stats = raw_model.update_router_biases()  # 보조 로스 없는 MoE 균형 조정
        step += 1

        if step % tc.log_interval == 0 or step == 1:
            if device_type == "cuda":
                torch.cuda.synchronize()
            dt = time.time() - t0
            t0 = time.time()
            n_steps = 1 if step == 1 else tc.log_interval
            tok_s = tokens_per_step * n_steps / dt
            lrs = opt.lrs()
            print(
                f"step {step:6d} | loss {loss_accum:.4f} | gnorm {grad_norm:.2f} "
                f"| lr muon {lrs['muon']:.2e} adamw {lrs['adamw']:.2e} | {tok_s/1e3:.1f}k tok/s "
                f"| experts/tok {moe_stats.get('active_experts', float('nan')):.2f} "
                f"zero {moe_stats.get('zero_ratio', float('nan')):.2f} "
                f"maxload {moe_stats.get('max_load_ratio', float('nan')):.2f}"
                + (f" | write {write_first:.2f}->{write_last:.2f} ctx {ctx_frac:.2f}" if use_memory else "")
                + (f" | mem-scale {raw_model.memory_scaler.scale:.0f} skip {raw_model.memory_scaler.skipped}"
                   if (use_memory and dtype == torch.float16) else ""),
                flush=True,
            )
            if not math.isfinite(loss_accum):
                raise RuntimeError("loss 가 발산했습니다 (NaN/Inf).")

        if step % tc.eval_interval == 0 or step == tc.max_steps:
            ev = evaluate(model, raw_model, val_data, tc, ctx, device, use_memory)
            val = ev["val"]
            msg = f"[eval] step {step} | val loss {val:.4f} | ppl {math.exp(min(val, 20)):.2f}"
            if use_memory:
                msg += f" | 기억 없음 {ev['val_nomem']:.4f} | 기억 이득 {ev['mem_gain']:+.4f}"
            print(msg, flush=True)
            if val < best_val:
                best_val = val
                torch.save({"model": raw_model.state_dict(), "config": cfg.to_dict(), "step": step},
                           os.path.join(tc.out_dir, "best.pt"))

        if step % tc.save_interval == 0 or step == tc.max_steps:
            save_checkpoint(ckpt_path, raw_model, opt, scaler, step, cfg, best_val)

        if tc.time_limit_hours > 0 and time.time() - t_start > tc.time_limit_hours * 3600:
            save_checkpoint(ckpt_path, raw_model, opt, scaler, step, cfg, best_val)
            print(f"[time] 시간 제한 도달: step {step} 에서 체크포인트 저장 후 종료합니다. 다음 세션에서 이어서 학습하세요.")
            break
    else:
        print("training done.")


if __name__ == "__main__":
    main()
