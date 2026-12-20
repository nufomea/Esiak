"""PPO 학습 루프 (+ 다음 프레임 예측 보조 로스, 기억 신경망 온라인 기록, 커리큘럼).

한 업데이트
-----------
롤아웃 (그래프 없음): for t in rollout_len (모델 결정 단위, 키는 action_repeat 프레임 동안 유지)
    정책 순전파 → 행동 샘플 → 환경 진행 (관측·행동·로그확률·가치·보상 저장)
    단기 기억 기록 (매 결정, 앞쪽 레이어만) / memory_long_every 결정마다 장기 기억 기록 (모델 전체)
      (메인 파라미터 고정, 기억 전용 Adam, 로스 = 다음 프레임 + 다음 행동)
    세션이 바뀐 환경은 단기·장기 기억을 기본값으로 초기화
    결정마다 단기 기억, 장기 기억이 바뀔 때마다 그 상태를 저장 → 학습 때 각 결정이 실제로 쓴 기억을 그대로 복원
보상 스케일 정규화 (할인 리턴의 이동 표준편차로 나눔) → GAE (세션이 이어지는 연속 과제로 취급)
ppo_epochs 번 × ppo_minibatches 개 미니배치: 클리핑 정책 로스 + 엔트로피 (모델이 조작한 실전 결정만)
    + 가치 + 다음 프레임 예측 로스 + 연습 교과서 키 모방 (bc_coef, 행동 기록을 가린 입력) → 메인 파라미터 갱신 (Muon + AdamW)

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
from .model import UNKNOWN_ACTION, GameModel, combine_deltas
from .plot import plot_curves

CKPT_FORMAT = 3  # 행동 토큰·패치 위치/시간 분리 (이전 형식 체크포인트는 이어서 학습하지 않는다)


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
        out["fails"] = float(np.mean([r["fails"] for r in records]))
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
    """환경 + 관측 기록(최근 K 프레임) + 기억 상태(단기·장기)를 들고 진행한다."""

    def __init__(self, model: GameModel, cfg: RLConfig, device: str, ctx, n_envs: int, seed: int,
                 memory_writes: bool = True):
        self.model, self.cfg, self.device, self.ctx = model, cfg, device, ctx
        self.env = VecEnv(n_envs, cfg.env, seed=seed)
        self.n = n_envs
        tc = cfg.train
        K = cfg.vision.frames
        obs = torch.from_numpy(self.env.observe()).to(device)
        self.frames = obs[:, None].repeat(1, K, 1, 1, 1)                  # (N, K, 3, 64, 64)
        self.actions = torch.full((n_envs, cfg.vision.actions), UNKNOWN_ACTION, dtype=torch.long, device=device)  # 지난 M 개 키
        self.practice = torch.from_numpy(self.env.practice()).to(device)  # (N,) 지금 관측이 연습 구간인지
        self.use_memory = model.cfg.use_memory
        self.memory_writes = memory_writes and self.use_memory
        self.n_layers = len(model.blocks)
        if self.use_memory:
            self.long = model.init_memory_state(n_envs, device)
            self.short = model.init_memory_state(n_envs, device, n_layers=min(tc.memory_short_layers, self.n_layers))
        else:
            self.long = self.short = None
        self.action_w = torch.tensor([0.0, tc.memory_action_practice, tc.memory_action_real], device=device)
        self._buf: list[tuple] = []           # 장기 기록용 전이 버퍼
        self._valid_from = torch.zeros(n_envs, dtype=torch.long, device=device)  # 버퍼에서 현재 세션 시작 위치
        self._attn0 = None
        self.short_used = None                # 마지막 act() 가 쓴 단기 Δ (복사본, PPO 재현용)
        self.frame_count = 0                  # 결정 수 (환경마다)
        self.game_frames = 0                  # 진행한 게임 프레임 수 (모든 환경 합)
        self.short_losses: list[float] = []
        self.long_losses: list[float] = []
        self.mem_version = 0                  # 장기 기록마다 1 증가 (PPO 스냅숏용)
        self.reset_since = torch.zeros(n_envs, dtype=torch.bool, device=device)  # 마지막 스냅숏 이후 초기화된 행
        self.timing: dict[str, float] = defaultdict(float)

    def deltas(self):
        """지금 기억 Δ (레이어별 장기 + 단기).  기록을 하지 않으면 Δ 는 늘 0 이므로 None (기본값 W0)."""
        if not self.memory_writes:
            return None
        return combine_deltas(self.long.deltas, self.short.deltas, self.n_layers)

    def act(self, grad: bool, greedy: bool = False):
        t = time.perf_counter()
        if self.memory_writes:
            self.short_used = [{k: v.clone() for k, v in layer.items()} for layer in self.short.deltas]
        with (nullcontext() if grad else torch.no_grad()), self.ctx:
            out = self.model(self.frames, self.actions, self.practice, self.deltas(), return_attn0=self.memory_writes)
        logits, value, patch_h = out[:3]
        self._attn0 = out[3] if self.memory_writes else None
        dist = torch.distributions.Categorical(logits=logits)
        action = logits.argmax(-1) if greedy else dist.sample()
        self.timing["act"] += time.perf_counter() - t
        return action, dist, value, patch_h

    def step_env(self, action: torch.Tensor) -> SimpleNamespace:
        """act() 직후에 호출한다 (그때 계산한 기억 기록 입력을 쓴다).
        반환: reward, executed, obs, records, kind (0 키 무시 / 1 교과서 / 2 실전 조작), frames (진행한 게임 프레임)."""
        t = time.perf_counter()
        res = self.env.step(action.cpu().numpy())
        self.timing["env"] += time.perf_counter() - t
        dev = self.device
        obs = torch.from_numpy(res.obs).to(dev)
        executed = torch.from_numpy(res.executed).to(dev)
        new = torch.from_numpy(res.new_session).to(dev)
        kind = torch.from_numpy(res.kind).to(dev)
        if self.memory_writes:
            t = time.perf_counter()
            aw = self.action_w[kind]
            tc = self.cfg.train
            valid = ~new                                       # 세션이 바뀐 전이는 기록하지 않음
            if bool(valid.any()):
                with self.ctx:
                    loss = self.model.write_short(self.short, self.long, self._attn0, executed, obs, aw, valid,
                                                  tc.memory_frame_coef)
                self.short_losses.append(float(loss[valid].mean()))
            self._buf.append((self._attn0, executed, obs, aw, self.short_used))
            self.timing["mem_short"] += time.perf_counter() - t
        # 관측 기록 갱신: 행동·프레임 기록을 한 칸 밀고 최신 것을 붙인다
        self.actions = torch.cat([self.actions[:, 1:], executed[:, None]], dim=1)
        self.frames = torch.cat([self.frames[:, 1:], obs[:, None]], dim=1)
        self.practice = torch.from_numpy(res.practice).to(dev)
        self.frame_count += 1
        self.game_frames += int(res.frames.sum())
        if self.use_memory and bool(res.new_session.any()):
            self.long.reset_rows(new)                          # 새 세션 → 기억은 기본값
            self.short.reset_rows(new)
            self.reset_since |= new
            self._valid_from[new] = len(self._buf)             # 이전 세션의 전이는 장기 기록에 쓰지 않음
        if self.memory_writes and len(self._buf) >= self.cfg.train.memory_long_every:
            self.flush_memory()
        return SimpleNamespace(reward=torch.from_numpy(res.reward).to(dev), executed=executed, obs=obs,
                               records=res.records, kind=kind, frames=res.frames)

    def flush_memory(self) -> None:
        """버퍼의 전이로 장기 기억을 기록한다 (모델 전체 가동)."""
        if not self._buf:
            return
        t = time.perf_counter()
        attn0 = torch.stack([b[0] for b in self._buf], 1)
        executed = torch.stack([b[1] for b in self._buf], 1)
        nxt = torch.stack([b[2] for b in self._buf], 1)
        aw = torch.stack([b[3] for b in self._buf], 1)
        short = [{k: torch.stack([b[4][i][k] for b in self._buf], 1) for k in self._buf[0][4][i]}
                 for i in range(len(self._buf[0][4]))]
        W = len(self._buf)
        valid = torch.arange(W, device=self.device)[None, :] >= self._valid_from[:, None]
        if bool(valid.any()):
            with self.ctx:
                loss = self.model.write_long(self.long, short, attn0, executed, nxt, aw, valid,
                                             self.cfg.train.memory_frame_coef)
            self.long_losses.append(float(loss[valid.any(1)].mean()))
            self.mem_version += 1
        self._buf.clear()
        self._valid_from.zero_()
        self.timing["mem_long"] += time.perf_counter() - t

    def snapshot(self) -> list[dict[str, torch.Tensor]]:
        """현재 장기 기억 Δ 의 복사본 (PPO 학습 때 롤아웃 당시의 기억을 복원하는 데 쓴다)."""
        self.reset_since.zero_()
        return [{k: v.detach().clone() for k, v in layer.items()} for layer in self.long.deltas]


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
                "update": update, "config": cfg.to_dict(), "format": CKPT_FORMAT, **extra}, tmp)
    os.replace(tmp, path)


def fmt(x: float, spec: str) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask.float()
    return (x * m).sum() / m.sum().clamp(min=1.0)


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
    curve_path = os.path.join(tc.out_dir, "train_curves.png")
    update, stage = 0, 0
    history: list[dict] = []
    curve: list[dict] = []          # 업데이트마다 로스 (그래프용)
    session_log: list[list] = []    # 세션마다 [클리어 여부, 클리어 프레임(-1 = 실패), 커리큘럼 단계] (그래프용)
    rms_state = None
    if tc.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ck.get("format") != CKPT_FORMAT:
            print(f"[resume] {ckpt_path} 는 이전 형식(입력·기억 구조가 다름)이라 이어서 학습하지 않고 처음부터 학습합니다.")
        else:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            if scaler is not None and ck.get("scaler"):
                scaler.load_state_dict(ck["scaler"])
            update = ck["update"]
            history = ck.get("history", [])
            curve = ck.get("curve", [])
            session_log = ck.get("session_log", [])
            stage = ck.get("curriculum_stage", 0)
            rms_state = ck.get("ret_rms")
            print(f"[resume] {ckpt_path} update={update}")
    cfg.save(os.path.join(tc.out_dir, "config.json"))

    runner = Runner(model, cfg, device, ctx, tc.n_envs, seed=tc.seed * 7919 + update)
    curriculum = Curriculum(cfg, stage)
    runner.env.set_stage(*curriculum.current)
    metrics = SessionMetrics(tc.metrics_window)
    metrics.total = len(session_log)
    kind = "기억 신경망" if cfg.model.use_memory else "비교(기억 없음)"
    print(f"[model] {kind} | params {model.num_params() / 1e6:.2f}M | device={device} dtype={dtype} "
          f"threads={torch.get_num_threads()} | PPO envs {tc.n_envs} x rollout {tc.rollout_len} 결정 "
          f"(키 반복 {cfg.env.action_repeat} 프레임), epochs {tc.ppo_epochs} x minibatches {tc.ppo_minibatches}")
    if cfg.model.use_memory:
        print(f"[memory] 단기: 앞쪽 {runner.short and len(runner.short.deltas)} 레이어, 매 결정 | "
              f"장기: 전체 {len(model.blocks)} 레이어, {tc.memory_long_every} 결정마다 | "
              f"로스 = 프레임 x{tc.memory_frame_coef} + 행동 CE x{tc.memory_action_practice}(연습)/x{tc.memory_action_real}(실전)")
    print(f"[curriculum] {curriculum.describe()}")

    def save(final: bool = False) -> None:
        save_checkpoint(ckpt_path, model, opt, scaler, update, cfg,
                        {"history": history, "curve": curve, "session_log": session_log,
                         "curriculum_stage": curriculum.stage, "ret_rms": ret_rms.state_dict()})
        try:
            plot_curves(curve, session_log, curve_path)
        except Exception as e:  # 그래프 실패로 학습이 멈추지 않게
            print(f"[plot] 그래프를 그리지 못함: {e}")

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
            seq = [runner.frames[:, k] for k in range(K)]                    # 관측 열: 결정 t 의 입력 = seq[t:t+K]
            prac = []                                                        # 결정 t 의 연습 토큰
            hist, acts, logp_old, values, rewards, executed_l, kinds = [], [], [], [], [], [], []
            snaps, snap_idx, mem_mask, shorts, version = [], [], [], [], None
            for _ in range(T):
                if use_mem:
                    if runner.mem_version != version:
                        snaps.append(runner.snapshot())
                        version = runner.mem_version
                    snap_idx.append(len(snaps) - 1)
                    mem_mask.append(~runner.reset_since)                   # 스냅숏 뒤 초기화된 행은 Δ_장기=0
                hist.append(runner.actions.clone())
                prac.append(runner.practice.clone())
                action, dist, value, _ = runner.act(grad=False)
                if use_mem:
                    shorts.append(runner.short_used)
                st = runner.step_env(action)
                metrics.add(st.records)
                session_log.extend([bool(r["cleared"]), int(r["clear_time"]) if r["cleared"] else -1, curriculum.stage]
                                   for r in st.records)
                if curriculum.update(st.records):
                    runner.env.set_stage(*curriculum.current)
                    print(f"[curriculum] update {update}: {curriculum.describe()} 로 올라감", flush=True)
                r = st.reward.cpu().numpy().astype(np.float64)
                disc_ret = disc_ret * tc.gamma + r
                ret_rms.update(disc_ret)
                seq.append(st.obs)
                acts.append(action)
                logp_old.append(dist.log_prob(action))
                values.append(value.float())
                rewards.append(st.reward.float() / math.sqrt(ret_rms.var + 1e-8))
                executed_l.append(st.executed)
                kinds.append(st.kind)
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
            kind_t = torch.stack(kinds)                                      # (T, N)
            ctrl_t = kind_t == 2                                             # 모델이 조작한 실전 결정
            demo_t = kind_t == 1                                             # 교과서 플레이 (연습)
            if tc.norm_adv and bool(ctrl_t.any()):
                a_c = adv[ctrl_t]
                adv = (adv - a_c.mean()) / (a_c.std() + 1e-8) if a_c.numel() > 1 else adv - a_c.mean()
            seq_t = torch.stack(seq)                                         # (T+K, N, 3, 64, 64)
            prac_t = torch.stack(prac)                                       # (T, N)
            hist_t, acts_t = torch.stack(hist), torch.stack(acts)            # (T, N, M), (T, N)
            logp_t, exe_t = torch.stack(logp_old), torch.stack(executed_l)
            if use_mem:
                snap_t = [{k: torch.stack([sn[i][k] for sn in snaps]) for k in snaps[0][i]} for i in range(len(snaps[0]))]
                sidx_t = torch.tensor(snap_idx, device=device)
                mask_t = torch.stack(mem_mask).float()                       # (T, N)
                short_t = [{k: torch.stack([sh[i][k] for sh in shorts]) for k in shorts[0][i]}
                           for i in range(len(shorts[0]))]                   # 레이어별 (T, N, out, in)
                del snaps, shorts

            # ------------------------------------------------------------ PPO 갱신
            total = T * N
            mb = max(1, total // tc.ppo_minibatches)
            kl_sum, clip_sum, n_mb = 0.0, 0.0, 0
            bc_sum, bc_n = 0.0, 0
            for _ in range(tc.ppo_epochs):
                perm = torch.randperm(total, device=device)
                for s0 in range(0, total, mb):
                    idx = perm[s0:s0 + mb]
                    ti, ni = idx // N, idx % N
                    frames = seq_t[ti[:, None] + torch.arange(K, device=device), ni[:, None]]   # (B, K, 3, 64, 64)
                    deltas = None
                    if use_mem:
                        si, m = sidx_t[ti], mask_t[ti, ni][:, None, None]
                        long_d = [{k: v[si, ni] * m for k, v in layer.items()} for layer in snap_t]
                        short_d = [{k: v[ti, ni] for k, v in layer.items()} for layer in short_t]
                        deltas = combine_deltas(long_d, short_d, len(model.blocks))
                    with ctx:
                        logits, value, patch_h = model(frames, hist_t[ti, ni], prac_t[ti, ni], deltas)
                        pred = model.predict_next(patch_h, exe_t[ti, ni])
                    ctrl, demo = ctrl_t[ti, ni], demo_t[ti, ni]
                    dist = torch.distributions.Categorical(logits=logits)
                    logp = dist.log_prob(acts_t[ti, ni])
                    ratio = torch.exp(logp - logp_t[ti, ni])
                    a = adv[ti, ni]
                    pg_loss = -masked_mean(torch.min(ratio * a, ratio.clamp(1 - tc.clip_eps, 1 + tc.clip_eps) * a), ctrl)
                    vf_loss = F.mse_loss(value, returns[ti, ni])
                    ent = masked_mean(dist.entropy(), ctrl)
                    aux_loss = F.mse_loss(pred, seq_t[ti + K, ni])
                    loss = pg_loss + tc.vf_coef * vf_loss - tc.ent_coef * ent + tc.aux_coef * aux_loss
                    if tc.bc_coef > 0 and bool(demo.any()):
                        # 교과서 키 모방: 행동 기록을 '모름'으로 가린 입력으로 (직전 키 따라 하기 지름길 차단)
                        di = demo.nonzero(as_tuple=True)[0]
                        d_deltas = None if deltas is None else [
                            {k: v[di] for k, v in layer.items()} if layer is not None else None for layer in deltas]
                        masked = torch.full_like(hist_t[ti[di], ni[di]], UNKNOWN_ACTION)
                        with ctx:
                            d_logits = model(frames[di], masked, prac_t[ti[di], ni[di]], d_deltas)[0]
                        bc_loss = F.cross_entropy(d_logits, exe_t[ti[di], ni[di]])
                        loss = loss + tc.bc_coef * bc_loss
                        bc_sum, bc_n = bc_sum + bc_loss.item(), bc_n + 1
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
                        kl_sum += float(masked_mean(logp_t[ti, ni] - logp, ctrl))
                        clip_sum += float(masked_mean(((ratio - 1).abs() > tc.clip_eps).float(), ctrl))
                    n_mb += 1
            update += 1
            bc_mean = bc_sum / bc_n if bc_n else float("nan")
            learn_time += time.perf_counter() - t_learn
            sl, ll = runner.short_losses[-T:], runner.long_losses[-max(1, T // max(1, tc.memory_long_every)):]
            curve.append({"update": update, "sessions": len(session_log), "loss": loss.item(),
                          "pg": pg_loss.item(), "v": vf_loss.item(), "aux": aux_loss.item(), "bc": bc_mean,
                          "mem_short": float(np.mean(sl)) if sl else None,
                          "mem_long": float(np.mean(ll)) if ll else None})

            if update % tc.log_interval == 0 or update == 1:
                dt = time.time() - t0
                fps = (runner.game_frames - frames0) / max(dt, 1e-9)
                tm = {k: v / max(dt, 1e-9) for k, v in runner.timing.items()}
                tm["learn"] = learn_time / max(dt, 1e-9)
                t0, frames0, learn_time = time.time(), runner.game_frames, 0.0
                runner.timing.clear()
                s = metrics.summary()
                c = curve[-1]
                row = {"update": update, "frames": runner.game_frames, "sessions": metrics.total,
                       "stage": curriculum.stage, "goal_level": curriculum.current[0], "rule_prob": curriculum.current[1],
                       "early": curriculum.current[2],
                       "loss_pg": pg_loss.item(), "loss_v": vf_loss.item(), "entropy": ent.item(),
                       "approx_kl": kl_sum / n_mb, "clip_frac": clip_sum / n_mb, "bc": bc_mean,
                       "aux_mse": aux_loss.item(), "mem_short": c["mem_short"], "mem_long": c["mem_long"],
                       "fps": fps, "time_share": tm, **s}
                history.append(row)
                msg = (f"upd {update:7d} | frames {row['frames'] / 1e6:6.2f}M | {fps:6.0f} fps | pg {pg_loss.item():+.3f} "
                       f"v {vf_loss.item():.4f} ent {ent.item():.2f} kl {kl_sum / n_mb:.4f} clip {clip_sum / n_mb:.2f} "
                       f"aux {aux_loss.item():.4f}"
                       + (f" bc {fmt(bc_mean, '.3f')}" if tc.bc_coef > 0 else "")
                       + (f" mem 단기 {c['mem_short']:.3f} 장기 {fmt(c['mem_long'], '.3f')}" if c["mem_short"] is not None else "")
                       + f" | gnorm {float(gnorm):.2f} | experts/tok {moe.get('active_experts', float('nan')):.2f}"
                       + " | 시간비중 " + " ".join(f"{k} {v:.0%}" for k, v in tm.items()))
                msg += f"\n           {curriculum.describe()} | 세션 {metrics.total}"
                if s:
                    msg += (f" | 클리어율 {s['clear_rate']:.2f} 클리어프레임 {fmt(s['clear_time'], '.0f')} "
                            f"실패 {s['fails']:.1f}회 | "
                            + " ".join(f"{g} {fmt(s.get(g + '/clear_rate'), '.2f')}/{fmt(s.get(g + '/clear_time'), '.0f')}"
                                       for g in cfg.env.games))
                print(msg, flush=True)
                if not math.isfinite(loss.item()):
                    raise RuntimeError("loss 발산 (NaN/Inf)")

            timed_out = tc.time_limit_hours > 0 and time.time() - t_start > tc.time_limit_hours * 3600
            if update % tc.save_interval == 0 or update == tc.total_updates or timed_out:
                save()
            if timed_out:
                print(f"[time] 시간 제한 도달: update {update} 저장 후 종료")
                return
    except KeyboardInterrupt:  # 중지(Ctrl+C, Pydroid 정지 버튼): 저장하고 끝낸다
        opt.zero_grad(set_to_none=True)
        save()
        print(f"\n[stop] 중지됨: update {update} 저장 후 종료")
        return
    print(f"training done. 그래프: {curve_path}")


@torch.no_grad()
def evaluate(model: GameModel, cfg: RLConfig, sessions: int, n_envs: int, seed: int, device: str,
             memory_writes: bool = True, greedy: bool = False, max_frames: int | None = None) -> dict:
    """메인 파라미터는 고정하고(학습 없음), 기억 신경망만 온라인으로 갱신하며 플레이한다.
    memory_writes=False 이면 기억도 기본값으로 고정 (기억 효과 확인용).  환경은 cfg.env 그대로 (커리큘럼 없음)."""
    dtype = resolve_dtype(cfg.train.dtype, device)
    model.eval()
    runner = Runner(model, cfg, device, autocast_ctx(dtype, device), n_envs, seed=seed, memory_writes=memory_writes)
    records: list[dict] = []
    max_frames = max_frames or sessions * (cfg.env.practice_frames + cfg.env.real_frames + 50) // n_envs + 1000  # 결정 수 상한
    for _ in range(max_frames):
        action, _, _, _ = runner.act(grad=False, greedy=greedy)
        records += runner.step_env(action).records
        if len(records) >= sessions:
            break
    summary = SessionMetrics.summarize(records[:sessions])
    summary["memory_writes"] = memory_writes and model.cfg.use_memory
    summary["goal_level"], summary["rule_prob"] = cfg.env.goal_level, cfg.env.rule_prob
    return summary
