"""A2C 학습 루프 (+ 다음 프레임 예측 보조 로스, 기억 신경망 온라인 기록).

한 업데이트
-----------
for t in rollout_len:
    정책 순전파(그래프 유지) → 행동 샘플 → 환경 진행
    실행된 행동으로 다음 프레임 예측 → 보조 로스
    memory_write_every 프레임마다: 모은 전이로 기억 기록 (메인 파라미터 고정, 기억 전용 Adam)
    세션이 바뀐 환경은 기억을 기본값으로 초기화
GAE 로 이점 계산 → 정책·가치·엔트로피·보조 로스로 메인 파라미터 갱신 (Muon + AdamW)

같은 루프를 '평가'(메인 파라미터 고정, 기억만 갱신)에도 쓴다: Runner(train=False).
"""
from __future__ import annotations

import math
import os
import time
from collections import deque
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F

from ..games.session import VecEnv
from ..optim import build_optimizer, lr_scale
from ..utils import ensure_dir
from .config import RLConfig
from .model import UNKNOWN_ACTION, GameModel


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def resolve_dtype(name: str, device: str) -> torch.dtype:
    if name == "auto":
        if device == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32  # CPU 는 fp32 가 가장 빠르고 안전
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]
    if device != "cuda" and dtype == torch.float16:
        return torch.bfloat16
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        return torch.float16
    return dtype


class SessionMetrics:
    """최근 세션들의 클리어율·클리어 시간 (게임별 포함)."""

    def __init__(self, window: int):
        self.records: deque = deque(maxlen=window)
        self.total = 0

    def add(self, records: list[dict]) -> None:
        self.records.extend(records)
        self.total += len(records)

    @staticmethod
    def summarize(records) -> dict:
        out: dict = {}
        if not records:
            return out
        out["sessions"] = len(records)
        out["clear_rate"] = float(np.mean([r["cleared"] for r in records]))
        times = [r["clear_time"] for r in records if r["cleared"]]
        out["clear_time"] = float(np.mean(times)) if times else float("nan")
        out["practice_frames"] = float(np.mean([r["practice_frames"] for r in records]))
        out["skip_rate"] = float(np.mean([r["skipped"] for r in records]))
        for g in sorted({r["game"] for r in records}):
            rs = [r for r in records if r["game"] == g]
            ts = [r["clear_time"] for r in rs if r["cleared"]]
            out[f"{g}/clear_rate"] = float(np.mean([r["cleared"] for r in rs]))
            out[f"{g}/clear_time"] = float(np.mean(ts)) if ts else float("nan")
            out[f"{g}/n"] = len(rs)
        return out

    def summary(self) -> dict:
        return self.summarize(list(self.records))


class Runner:
    """환경 + 관측 기록(최근 K 프레임) + 기억 상태를 들고 롤아웃을 진행한다."""

    def __init__(self, model: GameModel, cfg: RLConfig, device: str, ctx, n_envs: int, seed: int,
                 memory_writes: bool = True):
        self.model, self.cfg, self.device, self.ctx = model, cfg, device, ctx
        self.env = VecEnv(n_envs, cfg.env, seed=seed)
        self.n = n_envs
        K = cfg.vision.frames
        obs = torch.from_numpy(self.env.observe()).to(device)
        self.frames = obs[:, None].repeat(1, K, 1, 1, 1)                  # (N, K, 4, 64, 64)
        self.actions = torch.full((n_envs, K), UNKNOWN_ACTION, dtype=torch.long, device=device)
        self.use_memory = model.cfg.use_memory
        self.memory_writes = memory_writes and self.use_memory
        self.memory = model.init_memory_state(n_envs, device) if self.use_memory else None
        self._buf: list[tuple] = []           # 기억 기록용 전이 버퍼
        self._valid_from = torch.zeros(n_envs, dtype=torch.long, device=device)  # 버퍼에서 현재 세션 시작 위치
        self.frame_count = 0
        self.write_losses: list[float] = []

    def act(self, grad: bool, greedy: bool = False):
        with (nullcontext() if grad else torch.no_grad()), self.ctx:
            logits, value, patch_h = self.model(self.frames, self.actions, self.memory)
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(-1) if greedy else dist.sample()
        return action, dist, value, patch_h

    def step_env(self, action: torch.Tensor):
        obs, reward, executed, new_session, records = self.env.step(action.cpu().numpy())
        obs = torch.from_numpy(obs).to(self.device)
        executed_t = torch.from_numpy(executed).to(self.device)
        new_t = torch.from_numpy(new_session).to(self.device)
        prev_frames, prev_actions = self.frames, self.actions.clone()
        # 기억 기록용 전이 (현재 K 프레임, 행동 이력, 실행된 행동 → 다음 프레임)
        if self.memory_writes:
            self._buf.append((prev_frames, prev_actions, executed_t, obs))
        # 관측 기록 갱신: 마지막 프레임의 행동을 채우고 한 칸 민다
        acts = self.actions.clone()
        acts[:, -1] = executed_t
        self.actions = torch.cat([acts[:, 1:], torch.full_like(acts[:, :1], UNKNOWN_ACTION)], dim=1)
        self.frames = torch.cat([self.frames[:, 1:], obs[:, None]], dim=1)
        self.frame_count += 1
        if self.use_memory and bool(new_t.any()):
            self.memory.reset_rows(new_t)                      # 새 세션 → 기억은 기본값
            self._valid_from[new_t] = len(self._buf)           # 이전 세션의 전이는 기록하지 않음
        if self.memory_writes and len(self._buf) >= self.cfg.train.memory_write_every:
            self.flush_memory()
        return torch.from_numpy(reward).to(self.device), executed_t, obs, records

    def flush_memory(self) -> None:
        if not self._buf:
            return
        frames = torch.stack([b[0] for b in self._buf], 1)
        actions = torch.stack([b[1] for b in self._buf], 1)
        executed = torch.stack([b[2] for b in self._buf], 1)
        nxt = torch.stack([b[3] for b in self._buf], 1)
        W = len(self._buf)
        valid = torch.arange(W, device=self.device)[None, :] >= self._valid_from[:, None]
        if bool(valid.any()):
            with self.ctx:
                loss = self.model.memory_write(self.memory, frames, actions, executed, nxt, valid)
            self.write_losses.append(float(loss[valid.any(1)].mean()))
        self._buf.clear()
        self._valid_from.zero_()


def save_checkpoint(path: str, model, opt, scaler, update: int, cfg: RLConfig, extra: dict) -> None:
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "update": update, "config": cfg.to_dict(), **extra}, tmp)
    os.replace(tmp, path)


def train(cfg: RLConfig) -> None:
    tc = cfg.train
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    device = resolve_device(tc.device)
    dtype = resolve_dtype(tc.dtype, device)
    ctx = nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device, dtype=dtype)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    model = GameModel(cfg.model, cfg.vision).to(device)
    opt = build_optimizer(model, tc, device)
    ensure_dir(tc.out_dir)
    ckpt_path = os.path.join(tc.out_dir, "ckpt.pt")
    update = 0
    history: list[dict] = []
    if tc.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        update = ck["update"]
        history = ck.get("history", [])
        print(f"[resume] {ckpt_path} update={update}")
    cfg.save(os.path.join(tc.out_dir, "config.json"))

    runner = Runner(model, cfg, device, ctx, tc.n_envs, seed=tc.seed * 7919 + update)
    metrics = SessionMetrics(tc.metrics_window)
    kind = "기억 신경망" if cfg.model.use_memory else "비교(기억 없음)"
    print(f"[model] {kind} | params {model.num_params() / 1e6:.2f}M | device={device} dtype={dtype} "
          f"| envs {tc.n_envs} x rollout {tc.rollout_len}")

    model.train()
    t0 = t_start = time.time()
    frames0 = 0
    while update < tc.total_updates:
        opt.set_lr_scale(lr_scale(update, tc.warmup_updates, tc.total_updates, tc.min_lr_ratio))
        logps, values, ents, rewards, aux = [], [], [], [], []
        for _ in range(tc.rollout_len):
            action, dist, value, patch_h = runner.act(grad=True)
            reward, executed, obs, records = runner.step_env(action)
            metrics.add(records)
            with ctx:
                pred = model.predict_next(patch_h, executed)
            aux.append(F.mse_loss(pred, obs))
            logps.append(dist.log_prob(action))
            ents.append(dist.entropy())
            values.append(value)
            rewards.append(reward)
        with torch.no_grad():
            _, _, last_value, _ = runner.act(grad=False)
        values_t = torch.stack(values)                               # (T, N)
        rewards_t = torch.stack(rewards)
        adv = torch.zeros_like(rewards_t)
        gae = torch.zeros_like(last_value)
        next_v = last_value
        for t in reversed(range(tc.rollout_len)):
            delta = rewards_t[t] + tc.gamma * next_v - values_t[t].detach()
            gae = delta + tc.gamma * tc.gae_lambda * gae
            adv[t] = gae
            next_v = values_t[t].detach()
        returns = adv + values_t.detach()
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg_loss = -(torch.stack(logps) * adv_n).mean()
        vf_loss = F.mse_loss(values_t, returns)
        ent = torch.stack(ents).mean()
        aux_loss = torch.stack(aux).mean()
        loss = pg_loss + tc.vf_coef * vf_loss - tc.ent_coef * ent + tc.aux_coef * aux_loss

        if scaler is not None:
            scaler.scale(loss).backward()
            for o in opt.optimizers.values():
                scaler.unscale_(o)
        else:
            loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        if scaler is not None:
            for o in opt.optimizers.values():
                scaler.step(o)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        moe = model.update_router_biases()
        update += 1

        if update % tc.log_interval == 0 or update == 1:
            dt = time.time() - t0
            fps = (runner.frame_count - frames0) * tc.n_envs / max(dt, 1e-9)
            t0, frames0 = time.time(), runner.frame_count
            s = metrics.summary()
            wl = runner.write_losses[-20:]
            row = {"update": update, "frames": runner.frame_count * tc.n_envs, "sessions": metrics.total,
                   "loss_pg": pg_loss.item(), "loss_v": vf_loss.item(), "entropy": ent.item(),
                   "aux_mse": aux_loss.item(), "mem_write_mse": float(np.mean(wl)) if wl else None, **s}
            history.append(row)
            msg = (f"upd {update:7d} | frames {row['frames'] / 1e6:6.2f}M | {fps:6.0f} fps | pg {pg_loss.item():+.3f} "
                   f"v {vf_loss.item():.4f} ent {ent.item():.2f} aux {aux_loss.item():.4f}"
                   + (f" mem {row['mem_write_mse']:.4f}" if wl else "")
                   + f" | gnorm {float(gnorm):.2f} | experts/tok {moe.get('active_experts', float('nan')):.2f}")
            if s:
                msg += (f"\n           클리어율 {s['clear_rate']:.2f} 클리어시간 {s['clear_time']:.0f} "
                        f"스킵 {s['skip_rate']:.2f} 연습 {s['practice_frames']:.0f}f | "
                        + " ".join(f"{g} {s.get(g + '/clear_rate', float('nan')):.2f}/{s.get(g + '/clear_time', float('nan')):.0f}"
                                   for g in cfg.env.games))
            print(msg, flush=True)
            if not math.isfinite(loss.item()):
                raise RuntimeError("loss 발산 (NaN/Inf)")

        timed_out = tc.time_limit_hours > 0 and time.time() - t_start > tc.time_limit_hours * 3600
        if update % tc.save_interval == 0 or update == tc.total_updates or timed_out:
            save_checkpoint(ckpt_path, model, opt, scaler, update, cfg, {"history": history})
        if timed_out:
            print(f"[time] 시간 제한 도달: update {update} 저장 후 종료")
            return
    print("training done.")


@torch.no_grad()
def evaluate(model: GameModel, cfg: RLConfig, sessions: int, n_envs: int, seed: int, device: str,
             memory_writes: bool = True, greedy: bool = False, max_frames: int | None = None) -> dict:
    """메인 파라미터는 고정하고(학습 없음), 기억 신경망만 온라인으로 갱신하며 플레이한다.
    memory_writes=False 이면 기억도 기본값으로 고정 (기억 효과 확인용)."""
    dtype = resolve_dtype(cfg.train.dtype, device)
    ctx = nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device, dtype=dtype)
    model.eval()
    runner = Runner(model, cfg, device, ctx, n_envs, seed=seed, memory_writes=memory_writes)
    records: list[dict] = []
    max_frames = max_frames or sessions * (cfg.env.practice_frames + cfg.env.real_frames + 50) // n_envs + 1000
    for _ in range(max_frames):
        action, _, _, _ = runner.act(grad=False, greedy=greedy)
        _, _, _, recs = runner.step_env(action)
        records += recs
        if len(records) >= sessions:
            break
    summary = SessionMetrics.summarize(records[:sessions])
    summary["memory_writes"] = memory_writes and model.cfg.use_memory
    return summary
