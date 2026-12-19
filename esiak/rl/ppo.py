"""PPO 학습 루프 (+ 다음 프레임 예측 보조 로스, 기억 신경망 온라인 기록, 커리큘럼).

한 업데이트
-----------
롤아웃 (그래프 없음): for t in rollout_len
    정책 순전파 → 행동 샘플 → 환경 진행 (관측·행동·로그확률·가치·보상 저장)
    memory_write_every 프레임마다: 모은 전이로 기억 기록 (메인 파라미터 고정, 기억 전용 Adam)
    세션이 바뀐 환경은 기억을 기본값으로 초기화
    기억이 바뀔 때마다 그 상태를 스냅숏으로 저장 → 학습 때 각 프레임이 실제로 쓴 기억을 그대로 복원
보상 스케일 정규화 (할인 리턴의 이동 표준편차로 나눔) → GAE (세션이 이어지는 연속 과제로 취급)
ppo_epochs 번 × ppo_minibatches 개 미니배치: 클리핑 정책 로스 + 가치 + 엔트로피 + 다음 프레임 예측 로스
    → 메인 파라미터 갱신 (Muon + AdamW)

같은 Runner 를 '평가'(메인 파라미터 고정, 기억만 갱신)와 플레이 영상에도 쓴다.
"""
from __future__ import annotations

import math
import os
import time
from collections import defaultdict, deque
from contextlib import nullcontext
from types import SimpleNamespace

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


def bf16_native() -> bool:
    """GPU 가 bf16 을 하드웨어로 지원하는지 (Ampere 이상).  T4 등은 에뮬레이션이라 매우 느리다."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8


def resolve_dtype(name: str, device: str) -> torch.dtype:
    if name == "auto":
        if device == "cuda":
            return torch.bfloat16 if bf16_native() else torch.float16
        return torch.float32  # CPU 는 fp32 가 가장 빠르고 안전
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]
    if device != "cuda" and dtype == torch.float16:
        return torch.bfloat16
    if device == "cuda" and dtype == torch.bfloat16 and not bf16_native():
        print("[dtype] 이 GPU 는 bf16 을 하드웨어로 지원하지 않아 float16 을 씁니다.")
        return torch.float16
    return dtype


def autocast_ctx(dtype: torch.dtype, device: str):
    return nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device, dtype=dtype)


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
        out["demo_frames"] = float(np.mean([r.get("demo_frames", 0) for r in records]))
        out["mode_changes"] = float(np.mean([r.get("mode_changes", 0) for r in records]))
        for g in sorted({r["game"] for r in records}):
            rs = [r for r in records if r["game"] == g]
            ts = [r["clear_time"] for r in rs if r["cleared"]]
            out[f"{g}/clear_rate"] = float(np.mean([r["cleared"] for r in rs]))
            out[f"{g}/clear_time"] = float(np.mean(ts)) if ts else float("nan")
            out[f"{g}/n"] = len(rs)
        return out

    def summary(self) -> dict:
        return self.summarize(list(self.records))


class Curriculum:
    """(클리어 조건 단계, 규칙 변형 확률) 단계를 클리어율에 따라 올린다."""

    def __init__(self, cfg: RLConfig, stage: int = 0):
        env, tc = cfg.env, cfg.train
        stages = [(g, 0.0) for g in range(env.goal_level + 1)]
        if env.rule_prob > 0:
            stages += [(env.goal_level, env.rule_prob / 2), (env.goal_level, env.rule_prob)]
        # 클리어 조건이 최종이 되기 전 단계는 초반: 목표 근접 보상 + 연습 프레임을 시간에서 제외
        stages = [(g, p, tc.curriculum_early and g < env.goal_level) for g, p in stages]
        self.stages = stages if tc.curriculum else [(env.goal_level, env.rule_prob, False)]
        self.stage = min(stage, len(self.stages) - 1)
        self.window, self.threshold = tc.curriculum_window, tc.curriculum_threshold
        self.recent: deque = deque(maxlen=self.window)

    @property
    def current(self) -> tuple[int, float, bool]:
        return self.stages[self.stage]

    def update(self, records: list[dict]) -> bool:
        """이번 단계 설정으로 시작한 세션만 센다.  단계가 올라가면 True."""
        g, p, early = self.current
        self.recent.extend(r["cleared"] for r in records
                           if r["goal_level"] == g and r["rule_prob"] == p and r.get("early", False) == early)
        if (self.stage + 1 < len(self.stages) and len(self.recent) == self.window
                and np.mean(self.recent) >= self.threshold):
            self.stage += 1
            self.recent.clear()
            return True
        return False

    def describe(self) -> str:
        g, p, early = self.current
        extra = ", 초반 보상" if early else ""
        return f"단계 {self.stage + 1}/{len(self.stages)} (클리어 조건 {g}, 규칙 {p:.2f}{extra})"


def apply_stage(cfg: RLConfig, ck: dict, which: str) -> str:
    """평가·영상의 환경 단계: final = 설정의 최종 단계(원래 클리어 조건·규칙), current = 체크포인트의 커리큘럼 단계."""
    if which == "final":
        cfg.env.early = False
        return f"최종 단계 (클리어 조건 {cfg.env.goal_level}, 규칙 {cfg.env.rule_prob:.2f})"
    cur = Curriculum(cfg, ck.get("curriculum_stage", 0))
    cfg.env.goal_level, cfg.env.rule_prob, cfg.env.early = cur.current
    return "학습 중 " + cur.describe()


class Runner:
    """환경 + 관측 기록(최근 K 프레임) + 기억 상태를 들고 진행한다."""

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
        self._buf: list[tuple] = []           # 기억 기록용 전이 버퍼 (기록 입력, 실행된 행동, 다음 프레임)
        self._valid_from = torch.zeros(n_envs, dtype=torch.long, device=device)  # 버퍼에서 현재 세션 시작 위치
        self._write_x = None
        self.frame_count = 0
        self.write_losses: list[float] = []
        self.mem_version = 0                  # 기억 기록마다 1 증가 (PPO 스냅숏용)
        self.reset_since = torch.zeros(n_envs, dtype=torch.bool, device=device)  # 마지막 스냅숏 이후 초기화된 행
        self.timing: dict[str, float] = defaultdict(float)

    def act(self, grad: bool, greedy: bool = False):
        t = time.perf_counter()
        with (nullcontext() if grad else torch.no_grad()), self.ctx:
            out = self.model(self.frames, self.actions, self.memory, return_write_input=self.memory_writes)
        logits, value, patch_h = out[:3]
        self._write_x = out[3] if self.memory_writes else None
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(-1) if greedy else dist.sample()
        self.timing["act"] += time.perf_counter() - t
        return action, dist, value, patch_h

    def step_env(self, action: torch.Tensor):
        """act() 직후에 호출한다 (그때 계산한 기억 기록 입력을 쓴다)."""
        t = time.perf_counter()
        obs, reward, executed, new_session, records = self.env.step(action.cpu().numpy())
        self.timing["env"] += time.perf_counter() - t
        obs = torch.from_numpy(obs).to(self.device)
        executed_t = torch.from_numpy(executed).to(self.device)
        new_t = torch.from_numpy(new_session).to(self.device)
        if self.memory_writes:
            self._buf.append((self._write_x, executed_t, obs))
        # 관측 기록 갱신: 마지막 프레임의 행동을 채우고 한 칸 민다
        acts = self.actions.clone()
        acts[:, -1] = executed_t
        self.actions = torch.cat([acts[:, 1:], torch.full_like(acts[:, :1], UNKNOWN_ACTION)], dim=1)
        self.frames = torch.cat([self.frames[:, 1:], obs[:, None]], dim=1)
        self.frame_count += 1
        if self.use_memory and bool(new_session.any()):
            self.memory.reset_rows(new_t)                      # 새 세션 → 기억은 기본값
            self.reset_since |= new_t
            self._valid_from[new_t] = len(self._buf)           # 이전 세션의 전이는 기록하지 않음
        if self.memory_writes and len(self._buf) >= self.cfg.train.memory_write_every:
            self.flush_memory()
        return torch.from_numpy(reward).to(self.device), executed_t, obs, records

    def flush_memory(self) -> None:
        if not self._buf:
            return
        t = time.perf_counter()
        write_x = torch.stack([b[0] for b in self._buf], 1)
        executed = torch.stack([b[1] for b in self._buf], 1)
        nxt = torch.stack([b[2] for b in self._buf], 1)
        W = len(self._buf)
        valid = torch.arange(W, device=self.device)[None, :] >= self._valid_from[:, None]
        if bool(valid.any()):
            with self.ctx:
                loss = self.model.memory_write(self.memory, write_x, executed, nxt, valid)
            self.write_losses.append(float(loss[valid.any(1)].mean()))
            self.mem_version += 1
        self._buf.clear()
        self._valid_from.zero_()
        self.timing["mem"] += time.perf_counter() - t


    def snapshot(self) -> list[dict[str, torch.Tensor]]:
        """현재 기억 Δ 의 복사본 (PPO 학습 때 롤아웃 당시의 기억을 복원하는 데 쓴다)."""
        self.reset_since.zero_()
        return [{k: v.detach().clone() for k, v in layer.items()} for layer in self.memory.deltas]


class RunningMeanStd:
    """보상 스케일 정규화용 이동 평균/분산 (할인 리턴 기준)."""

    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: np.ndarray) -> None:
        bm, bv, bc = float(x.mean()), float(x.var()), x.size
        delta, tot = bm - self.mean, self.count + bc
        self.mean += delta * bc / tot
        self.var = (self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot) / tot
        self.count = tot

    def state_dict(self) -> dict:
        return {"mean": self.mean, "var": self.var, "count": self.count}

    def load_state_dict(self, d: dict) -> None:
        self.mean, self.var, self.count = d["mean"], d["var"], d["count"]


def save_checkpoint(path: str, model, opt, scaler, update: int, cfg: RLConfig, extra: dict) -> None:
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "update": update, "config": cfg.to_dict(), **extra}, tmp)
    os.replace(tmp, path)


def fmt(x: float, spec: str) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def train(cfg: RLConfig) -> None:
    tc = cfg.train
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    if tc.threads > 0:
        torch.set_num_threads(tc.threads)
    device = resolve_device(tc.device)
    dtype = resolve_dtype(tc.dtype, device)
    ctx = autocast_ctx(dtype, device)
    scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    model = GameModel(cfg.model, cfg.vision).to(device)
    opt = build_optimizer(model, tc, device)
    ensure_dir(tc.out_dir)
    ckpt_path = os.path.join(tc.out_dir, "ckpt.pt")
    update, stage = 0, 0
    history: list[dict] = []
    rms_state = None
    if tc.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        update = ck["update"]
        history = ck.get("history", [])
        stage = ck.get("curriculum_stage", 0)
        rms_state = ck.get("ret_rms")
        print(f"[resume] {ckpt_path} update={update}")
    cfg.save(os.path.join(tc.out_dir, "config.json"))

    runner = Runner(model, cfg, device, ctx, tc.n_envs, seed=tc.seed * 7919 + update)
    curriculum = Curriculum(cfg, stage)
    runner.env.set_stage(*curriculum.current)
    metrics = SessionMetrics(tc.metrics_window)
    kind = "기억 신경망" if cfg.model.use_memory else "비교(기억 없음)"
    print(f"[model] {kind} | params {model.num_params() / 1e6:.2f}M | device={device} dtype={dtype} "
          f"threads={torch.get_num_threads()} | PPO envs {tc.n_envs} x rollout {tc.rollout_len}, "
          f"epochs {tc.ppo_epochs} x minibatches {tc.ppo_minibatches}")
    print(f"[curriculum] {curriculum.describe()}")

    model.train()
    N, T, K = tc.n_envs, tc.rollout_len, cfg.vision.frames
    use_mem = cfg.model.use_memory
    ret_rms = RunningMeanStd()
    if rms_state:
        ret_rms.load_state_dict(rms_state)
    disc_ret = np.zeros(N)
    t0 = t_start = time.time()
    frames0 = 0
    learn_time = 0.0
    try:
        while update < tc.total_updates:
            opt.set_lr_scale(lr_scale(update, tc.warmup_updates, tc.total_updates, tc.min_lr_ratio))
            # ------------------------------------------------------------ 롤아웃 (그래프 없음)
            seq = [runner.frames[:, k] for k in range(K)]                    # 관측 열: 스텝 t 의 입력 = seq[t:t+K]
            hist, acts, logp_old, values, rewards, executed_l = [], [], [], [], [], []
            snaps, snap_idx, mem_mask, version = [], [], [], None
            for _ in range(T):
                if use_mem:
                    if runner.mem_version != version:
                        snaps.append(runner.snapshot())
                        version = runner.mem_version
                    snap_idx.append(len(snaps) - 1)
                    mem_mask.append(~runner.reset_since)                   # 스냅숏 뒤 초기화된 행은 Δ=0
                hist.append(runner.actions.clone())
                action, dist, value, _ = runner.act(grad=False)
                reward, executed, obs, records = runner.step_env(action)
                metrics.add(records)
                if curriculum.update(records):
                    runner.env.set_stage(*curriculum.current)
                    print(f"[curriculum] update {update}: {curriculum.describe()} 로 올라감", flush=True)
                r = reward.cpu().numpy().astype(np.float64)
                disc_ret = disc_ret * tc.gamma + r
                ret_rms.update(disc_ret)
                seq.append(obs)
                acts.append(action)
                logp_old.append(dist.log_prob(action))
                values.append(value.float())
                rewards.append(reward.float() / math.sqrt(ret_rms.var + 1e-8))
                executed_l.append(executed)
            t_learn = time.perf_counter()
            with torch.no_grad():
                _, _, last_value, _ = runner.act(grad=False)
            values_t, rewards_t = torch.stack(values), torch.stack(rewards)  # (T, N)
            adv = torch.zeros_like(rewards_t)
            gae, next_v = torch.zeros_like(last_value), last_value.float()
            for t in reversed(range(T)):
                delta = rewards_t[t] + tc.gamma * next_v - values_t[t]
                gae = delta + tc.gamma * tc.gae_lambda * gae
                adv[t] = gae
                next_v = values_t[t]
            returns = adv + values_t
            if tc.norm_adv:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            seq_t = torch.stack(seq)                                         # (T+K, N, 4, 64, 64)
            hist_t, acts_t = torch.stack(hist), torch.stack(acts)            # (T, N, K), (T, N)
            logp_t, exe_t = torch.stack(logp_old), torch.stack(executed_l)
            if use_mem:
                snap_t = [{k: torch.stack([sn[i][k] for sn in snaps]) for k in snaps[0][i]} for i in range(len(snaps[0]))]
                sidx_t = torch.tensor(snap_idx, device=device)
                mask_t = torch.stack(mem_mask).float()                       # (T, N)

            # ------------------------------------------------------------ PPO 갱신
            total = T * N
            mb = max(1, total // tc.ppo_minibatches)
            kl_sum, clip_sum, n_mb = 0.0, 0.0, 0
            for _ in range(tc.ppo_epochs):
                perm = torch.randperm(total, device=device)
                for s0 in range(0, total, mb):
                    idx = perm[s0:s0 + mb]
                    ti, ni = idx // N, idx % N
                    frames = seq_t[ti[:, None] + torch.arange(K, device=device), ni[:, None]]   # (B, K, 4, 64, 64)
                    memory = None
                    if use_mem:
                        si, m = sidx_t[ti], mask_t[ti, ni][:, None, None]
                        memory = SimpleNamespace(deltas=[{k: v[si, ni] * m for k, v in layer.items()}
                                                         for layer in snap_t])
                    with ctx:
                        logits, value, patch_h = model(frames, hist_t[ti, ni], memory)
                        pred = model.predict_next(patch_h, exe_t[ti, ni])
                    dist = torch.distributions.Categorical(logits=logits)
                    logp = dist.log_prob(acts_t[ti, ni])
                    ratio = torch.exp(logp - logp_t[ti, ni])
                    a = adv[ti, ni]
                    pg_loss = -torch.min(ratio * a, ratio.clamp(1 - tc.clip_eps, 1 + tc.clip_eps) * a).mean()
                    vf_loss = F.mse_loss(value, returns[ti, ni])
                    ent = dist.entropy().mean()
                    aux_loss = F.mse_loss(pred, seq_t[ti + K, ni])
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
                    with torch.no_grad():
                        kl_sum += float((logp_t[ti, ni] - logp).mean())
                        clip_sum += float(((ratio - 1).abs() > tc.clip_eps).float().mean())
                    n_mb += 1
            update += 1
            learn_time += time.perf_counter() - t_learn

            if update % tc.log_interval == 0 or update == 1:
                dt = time.time() - t0
                fps = (runner.frame_count - frames0) * tc.n_envs / max(dt, 1e-9)
                tm = {k: v / max(dt, 1e-9) for k, v in runner.timing.items()}
                tm["learn"] = learn_time / max(dt, 1e-9)
                t0, frames0, learn_time = time.time(), runner.frame_count, 0.0
                runner.timing.clear()
                s = metrics.summary()
                wl = runner.write_losses[-20:]
                row = {"update": update, "frames": runner.frame_count * tc.n_envs, "sessions": metrics.total,
                       "stage": curriculum.stage, "goal_level": curriculum.current[0], "rule_prob": curriculum.current[1],
                       "early": curriculum.current[2],
                       "loss_pg": pg_loss.item(), "loss_v": vf_loss.item(), "entropy": ent.item(),
                       "approx_kl": kl_sum / n_mb, "clip_frac": clip_sum / n_mb,
                       "aux_mse": aux_loss.item(), "mem_write_mse": float(np.mean(wl)) if wl else None,
                       "fps": fps, "time_share": tm, **s}
                history.append(row)
                msg = (f"upd {update:7d} | frames {row['frames'] / 1e6:6.2f}M | {fps:6.0f} fps | pg {pg_loss.item():+.3f} "
                       f"v {vf_loss.item():.4f} ent {ent.item():.2f} kl {kl_sum / n_mb:.4f} clip {clip_sum / n_mb:.2f} "
                       f"aux {aux_loss.item():.4f}"
                       + (f" mem {row['mem_write_mse']:.4f}" if wl else "")
                       + f" | gnorm {float(gnorm):.2f} | experts/tok {moe.get('active_experts', float('nan')):.2f}"
                       + " | 시간비중 " + " ".join(f"{k} {v:.0%}" for k, v in tm.items()))
                msg += f"\n           {curriculum.describe()} | 세션 {metrics.total}"
                if s:
                    msg += (f" | 클리어율 {s['clear_rate']:.2f} 클리어시간 {fmt(s['clear_time'], '.0f')} "
                            f"스킵 {s['skip_rate']:.2f} 연습 {s['practice_frames']:.0f}f(교과서 {s['demo_frames']:.0f}f) "
                            f"변경 {s['mode_changes']:.1f} | "
                            + " ".join(f"{g} {fmt(s.get(g + '/clear_rate'), '.2f')}/{fmt(s.get(g + '/clear_time'), '.0f')}"
                                       for g in cfg.env.games))
                print(msg, flush=True)
                if not math.isfinite(loss.item()):
                    raise RuntimeError("loss 발산 (NaN/Inf)")

            timed_out = tc.time_limit_hours > 0 and time.time() - t_start > tc.time_limit_hours * 3600
            if update % tc.save_interval == 0 or update == tc.total_updates or timed_out:
                save_checkpoint(ckpt_path, model, opt, scaler, update, cfg,
                                {"history": history, "curriculum_stage": curriculum.stage, "ret_rms": ret_rms.state_dict()})
            if timed_out:
                print(f"[time] 시간 제한 도달: update {update} 저장 후 종료")
                return
    except KeyboardInterrupt:  # 중지(Ctrl+C, Pydroid 정지 버튼): 저장하고 끝낸다
        opt.zero_grad(set_to_none=True)
        save_checkpoint(ckpt_path, model, opt, scaler, update, cfg,
                        {"history": history, "curriculum_stage": curriculum.stage, "ret_rms": ret_rms.state_dict()})
        print(f"\n[stop] 중지됨: update {update} 저장 후 종료")
        return
    print("training done.")


@torch.no_grad()
def evaluate(model: GameModel, cfg: RLConfig, sessions: int, n_envs: int, seed: int, device: str,
             memory_writes: bool = True, greedy: bool = False, max_frames: int | None = None) -> dict:
    """메인 파라미터는 고정하고(학습 없음), 기억 신경망만 온라인으로 갱신하며 플레이한다.
    memory_writes=False 이면 기억도 기본값으로 고정 (기억 효과 확인용).  환경은 cfg.env 그대로 (커리큘럼 없음)."""
    dtype = resolve_dtype(cfg.train.dtype, device)
    model.eval()
    runner = Runner(model, cfg, device, autocast_ctx(dtype, device), n_envs, seed=seed, memory_writes=memory_writes)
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
    summary["goal_level"], summary["rule_prob"] = cfg.env.goal_level, cfg.env.rule_prob
    return summary
