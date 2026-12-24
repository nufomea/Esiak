"""미로 탈출 PPO (일반 Transformer 및 ANP 비교).

* 판 n_envs 개를 동시에 진행하고, 세션이 끝난 판의 기록만 학습에 쓴다.  세션이 끝나면 각 프레임의 할인 누적 보상
  G_t = r_t + γ r_{t+1} + … (γ = 0.97, 세션 끝에서 끊음) 을 계산해 저장하고, 끝난 세션의 프레임이 batch 개 이상
  모이면 PPO 로 갱신한다 (이점 = G − 가치, 가치 목표 = G).
* sequence_training: 고정 rollout 프레임 예산으로 완료 세션만 시간 순서대로 재현한다. 미완료 세션은 갱신 전에 종료하고 새로 시작한다.
* 보조 손실: 누른 키에 따른 다음 시야 예측 (BCE, 세션 마지막 프레임 제외).
* 커리큘럼: 시작점→탈출점 경로 길이 path_len 에서 시작, 현재 길이의 최근 curriculum_window 세션 클리어율이
  curriculum_threshold 이상이면 ×curriculum_factor (최대 max_path_len).  평가는 현재 길이로.
* 학습 중 행동은 정책 확률 그대로 샘플링, 평가·영상은 top-p(0.9) 샘플링 (확률 상위 90% 안에서만 뽑음).
* 출력: loss.png, clear.png, clear_frames.png, play.gif (플레이 영상), metrics.json, ckpt.pt
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .maze import N_ACTIONS, MazeConfig, MazeEnv, VIEW
from .maze_model import ACT_DIM, OBS_DIM, MazeModelConfig, MazeNet
from .plot import line_plot


@dataclasses.dataclass
class TrainConfig:
    out: str = "runs/maze4"
    n_envs: int = 64
    batch: int = 8192           # 끝난 세션의 프레임이 이만큼 모이면 갱신
    gamma: float = 0.97
    clip: float = 0.2
    epochs: int = 2
    minibatch: int = 1024
    lr: float = 3e-4
    ent_coef: float = 0.003
    vf_coef: float = 0.5
    view_coef: float = 1.0
    max_grad: float = 0.5
    curriculum: bool = True
    curriculum_threshold: float = 0.8
    curriculum_window: int = 200
    curriculum_factor: float = 1.5
    max_path_len: int = 400
    minutes: float = 15.0
    updates: int = 0
    top_p: float = 0.9          # 평가·영상의 top-p 샘플링
    eval_every: int = 10
    eval_sessions: int = 64
    bin_sessions: int = 100
    video_sessions: int = 3
    threads: int = 0
    seed: int = 0
    sequence_training: bool = False  # 같은 정책으로 수집한 완료 세션을 순서대로 학습
    eval_seed: int = 777


class History:
    """판마다 최근 시야 16개·행동 16개 (빈 칸은 '기록 없음' 표시)."""

    def __init__(self, n: int, F_: int, A: int):
        self.obs = np.zeros((n, F_, OBS_DIM), np.uint8)
        self.act = np.zeros((n, A, ACT_DIM), np.uint8)

    def reset(self, mask: np.ndarray, view: np.ndarray) -> None:
        self.obs[mask] = 0
        self.obs[mask, :, -1] = 1
        self.obs[mask, -1, :-1] = view[mask].reshape(int(mask.sum()), -1)
        self.obs[mask, -1, -1] = 0
        self.act[mask] = 0
        self.act[mask, :, -1] = 1

    def push(self, view: np.ndarray, keys: np.ndarray, done: np.ndarray) -> None:
        n = len(keys)
        o = np.zeros((n, 1, OBS_DIM), np.uint8)
        o[:, 0, :-1] = view.reshape(n, -1)
        a = np.zeros((n, 1, ACT_DIM), np.uint8)
        a[np.arange(n), 0, keys] = 1
        self.obs = np.concatenate([self.obs[:, 1:], o], 1)
        self.act = np.concatenate([self.act[:, 1:], a], 1)
        if done.any():
            self.reset(done, view)

    def tensors(self):
        return torch.from_numpy(self.obs.copy()), torch.from_numpy(self.act.copy())


def top_p_sample(logits: torch.Tensor, p: float, gen: torch.Generator | None = None) -> torch.Tensor:
    """확률이 큰 행동부터 누적 확률이 p 에 이를 때까지만 남기고 (최소 1개) 그 안에서 다시 정규화해 샘플링."""
    probs = torch.softmax(logits, -1)
    sp, si = probs.sort(-1, descending=True)
    keep = (sp.cumsum(-1) - sp) < p
    sp = sp * keep
    k = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1, generator=gen).squeeze(1)
    return si.gather(1, k[:, None]).squeeze(1)


def run_policy(model: MazeNet | None, mc: MazeConfig, n: int, seed: int, policy: str = "model",
               video_sessions: int = 0, top_p: float = 0.9):
    """각 판에서 세션 하나씩 (model 은 top-p 샘플링).  video_sessions > 0 이면 판 0 에서 그만큼 세션을 이어 영상 프레임 수집."""
    env = MazeEnv(n, np.random.default_rng(seed), mc)
    mcfg = model.cfg if model is not None else MazeModelConfig()
    hist = History(n, mcfg.frames, mcfg.actions)
    hist.reset(np.ones(n, bool), env.obs())
    rng = np.random.default_rng(seed + 1)
    heading = np.zeros(n, np.int64)
    gen = torch.Generator().manual_seed(seed)
    active = np.ones(n, bool)
    won, frames, ret = np.zeros(n, bool), np.zeros(n), np.zeros(n)
    start_dist = env.start_dist.copy()
    video, sess, total = [], 0, 0.0
    state = None
    while active.any() or (video_sessions and sess < video_sessions):
        if policy == "model":
            with torch.no_grad():
                logits, _, _, state = model.step(*hist.tensors(), state)
            keys = top_p_sample(logits, top_p, gen).numpy()
        elif policy == "random":
            keys = rng.integers(0, N_ACTIONS, n)
        else:
            keys = env.wall_follower(heading)
            heading = keys
        if video_sessions and sess < video_sessions:
            video.append(snapshot(env, sess, total))
        r = env.step(keys)
        total += r[0]
        ret += active * r
        frames += active
        won |= env.done & env.won & active
        if video_sessions and env.done[0]:
            sess += 1
            total = 0.0
            heading[0] = 0
        active &= ~env.done
        hist.push(env.obs(), keys, env.done)
        if model is not None:
            state = model.reset_state(state, torch.from_numpy(env.done))
    res = {"clear": float(won.mean()), "clear_frames": float(frames[won].mean()) if won.any() else float("nan"),
           "return": float(ret.mean()), "path_len": mc.path_len,
           "spl": float((won * start_dist / np.maximum(frames, start_dist)).mean())}
    return (res, video) if video_sessions else res


def snapshot(env: MazeEnv, sess: int, total: float) -> dict:
    S, P = env.cfg.size, VIEW
    return {"grid": env.grid[0, P:P + S, P:P + S].copy(), "seen": env.seen[0, P:P + S, P:P + S].copy(),
            "visits": env.visits[0].copy(), "pos": env.pos[0].copy(), "frame": int(env.frame[0]),
            "limit": int(env.limit[0]), "hint": bool(env.hint[0]), "view": env.obs()[0],
            "route": env.route[0, P:P + S, P:P + S].copy(),
            "sess": sess, "total": total, "dist": int(env.cur[0]), "start": int(env.start_dist[0])}


def episode_batches(lengths: list[int], minibatch: int, shuffle: bool = True):
    """완료 세션을 섞되 각 세션 내부의 시간 순서는 보존한다.
    세션 단위로 묶고 마지막에 -1 로 패딩한 (B, T) 인덱스를 반환한다.
    """
    offsets = np.cumsum([0, *lengths])
    order = torch.randperm(len(lengths)).tolist() if shuffle else list(range(len(lengths)))
    group, count = [], 0
    for i in order:
        if group and count + lengths[i] > minibatch:
            yield torch.nn.utils.rnn.pad_sequence(group, batch_first=True, padding_value=-1)
            group, count = [], 0
        group.append(torch.arange(offsets[i], offsets[i + 1]))
        count += lengths[i]
    if group:
        yield torch.nn.utils.rnn.pad_sequence(group, batch_first=True, padding_value=-1)


def ordered_forward(model, bo, ba, padded):
    valid = padded >= 0
    idx = padded[valid]
    safe = padded.clamp(min=0)
    lg, val, h = model.replay(bo[safe], ba[safe], valid)
    return idx, lg, val, h


def train(tc: TrainConfig, mcfg: MazeModelConfig, mc: MazeConfig) -> dict:
    if mcfg.memory_mode != "none" and not tc.sequence_training:
        raise ValueError("ANP/기록 없음 비교에는 --sequence_training true 가 필요합니다.")
    if tc.sequence_training and (tc.batch < tc.n_envs or tc.batch % tc.n_envs):
        raise ValueError("순서 학습의 batch 는 n_envs 의 양의 배수여야 합니다.")
    if tc.threads:
        torch.set_num_threads(tc.threads)
    torch.manual_seed(tc.seed)
    os.makedirs(tc.out, exist_ok=True)
    model = MazeNet(mcfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=0.0)
    ckpt_path = os.path.join(tc.out, "ckpt.pt")
    update, frames_seen = 0, 0
    history = {"train": [], "sessions": [], "eval": [], "baselines": {}, "level": mc.path_len}
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["model"]["obs_in.0.weight"].shape[1] != OBS_DIM:
            raise ValueError("미로 관측 채널 수가 다른 체크포인트입니다. 기존 결과를 보존하려면 새 --out 을 사용하세요.")
        if bool(ck.get("train_config", {}).get("sequence_training", False)) != tc.sequence_training:
            raise ValueError("학습 방식이 다른 체크포인트입니다. 새 --out 을 사용하세요.")
        if MazeModelConfig(**ck["model_config"]).to_dict() == mcfg.to_dict():
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            update, frames_seen, history = ck["update"], ck["frames"], ck["history"]
            print(f"[maze] 이어서 학습: update {update}, 경로 길이 {history['level']}", flush=True)
        else:
            raise ValueError("모델 설정이 다른 체크포인트입니다. 새 --out 을 사용하세요.")
    with open(os.path.join(tc.out, "config.json"), "w") as f:
        json.dump({"train": dataclasses.asdict(tc), "model": mcfg.to_dict(), "maze": dataclasses.asdict(mc)}, f,
                  indent=1)
    print(f"[maze] 파라미터 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  출력={tc.out}", flush=True)

    def level_cfg() -> MazeConfig:
        return dataclasses.replace(mc, path_len=history["level"])

    def baselines():
        key = str(history["level"])
        if key not in history["baselines"]:
            history["baselines"][key] = {p: run_policy(None, level_cfg(), tc.eval_sessions, tc.eval_seed, p)
                                         for p in ("random", "wall_follower")}
            for p, r in history["baselines"][key].items():
                print(f"[maze] 기준 {p} (길이 {key}): 클리어 {r['clear']:.2f}  클리어 프레임 {r['clear_frames']:.0f}"
                      f"  보상 {r['return']:.2f}", flush=True)

    baselines()
    N, Fm, A = tc.n_envs, mcfg.frames, mcfg.actions
    env = MazeEnv(N, np.random.default_rng(tc.seed + 1000 + update), level_cfg())
    hist = History(N, Fm, A)
    hist.reset(np.ones(N, bool), env.obs())
    episodes = [[] for _ in range(N)]      # 진행 중인 세션의 프레임 기록
    pool = []                              # 끝난 세션의 프레임 (G 포함)
    pool_n = 0
    ep_ret = np.zeros(N)
    state = None
    rollout_frames = 0
    sample_gen = torch.Generator().manual_seed(tc.seed + 9000 + update)

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "update": update, "frames": frames_seen,
                    "history": history, "model_config": mcfg.to_dict(), "maze_config": dataclasses.asdict(mc),
                    "train_config": dataclasses.asdict(tc)}, ckpt_path)
        with open(os.path.join(tc.out, "metrics.json"), "w") as f:
            json.dump(history, f, indent=1)
        plot(history, tc)

    def do_eval():
        r = {"update": update, "frames": frames_seen, "sessions": len(history["sessions"]),
             **run_policy(model, level_cfg(), tc.eval_sessions, tc.eval_seed, top_p=tc.top_p)}
        history["eval"].append(r)
        print(f"[eval] update {update}  길이 {r['path_len']}  클리어 {r['clear']:.2f}"
              f"  클리어 프레임 {r['clear_frames']:.0f}  보상 {r['return']:.2f}", flush=True)

    t0 = time.time()
    tu = time.time()
    model.eval()
    while True:
        if (tc.updates and update >= tc.updates) or (not tc.updates and (time.time() - t0) / 60 >= tc.minutes):
            break
        # ---- 한 프레임 진행
        o, a = hist.tensors()
        with torch.no_grad():
            logits, v, _, state = model.step(o, a, state)
        dist = torch.distributions.Categorical(logits=logits)
        keys = torch.multinomial(dist.probs, 1, generator=sample_gen).squeeze(1) if tc.sequence_training else dist.sample()
        logp = dist.log_prob(keys).numpy()
        kn = keys.numpy()
        r = env.step(kn)
        done = env.done.copy()
        nxt = env.obs()
        frames_seen += N
        rollout_frames += N
        ep_ret += r
        vn = v.numpy()
        for i in range(N):
            episodes[i].append((hist.obs[i].copy(), hist.act[i].copy(), kn[i], logp[i], vn[i], r[i],
                                nxt[i].reshape(-1), not done[i]))
        for i in np.flatnonzero(done):
            ep = episodes[i]
            G, g = np.zeros(len(ep), np.float32), 0.0
            for t in range(len(ep) - 1, -1, -1):
                g = ep[t][5] + tc.gamma * g
                G[t] = g
            pool.append((ep, G))
            pool_n += len(ep)
            history["sessions"].append({"clear": bool(env.won[i]), "frames": int(env.last_frames[i]),
                                        "return": float(ep_ret[i]), "level": history["level"]})
            episodes[i] = []
            ep_ret[i] = 0
        hist.push(nxt, kn, done)
        state = model.reset_state(state, torch.from_numpy(done))
        if (rollout_frames if tc.sequence_training else pool_n) < tc.batch:
            continue
        if not pool:
            raise ValueError("완료 세션이 없습니다. 고정 rollout batch 를 늘리세요.")
        lengths = [len(ep) for ep, _ in pool]
        # ---- PPO 갱신
        steps = [s for ep, _ in pool for s in ep]
        bo = torch.from_numpy(np.stack([s[0] for s in steps]))
        ba = torch.from_numpy(np.stack([s[1] for s in steps]))
        bk = torch.tensor([s[2] for s in steps])
        blogp = torch.tensor(np.array([s[3] for s in steps]))
        bv = torch.tensor(np.array([s[4] for s in steps]))
        bnext = torch.from_numpy(np.stack([s[6] for s in steps])).float()
        bvalid = torch.tensor([s[7] for s in steps], dtype=torch.float32)
        bret = torch.from_numpy(np.concatenate([G for _, G in pool]))
        adv = bret - bv
        adv = (adv - adv.mean()) / (adv.std(unbiased=adv.numel() > 1) + 1e-8)
        M = len(steps)
        pool, pool_n = [], 0
        replay_error = None
        if tc.sequence_training and update < 2:
            # 처음 두 갱신 전, 수집한 정책과 순서 재현의 행동 로그 확률이 일치하는지 검사.
            with torch.no_grad():
                replay_error = 0.0
                for padded in episode_batches(lengths, tc.minibatch, shuffle=False):
                    idx, lg, _, _ = ordered_forward(model, bo, ba, padded)
                    lp = F.log_softmax(lg, -1).gather(1, bk[idx, None]).squeeze(1)
                    replay_error = max(replay_error, (lp - blogp[idx]).abs().max().item())
                if replay_error > 1e-4:
                    raise RuntimeError(f"rollout/replay 불일치: {replay_error:.6g}")
                print(f"[maze] rollout/replay 최대 로그확률 오차 {replay_error:.6g}", flush=True)
        model.train()
        st = {"pi": 0.0, "v": 0.0, "view": 0.0, "ent": 0.0, "kl": 0.0, "n": 0}
        for _ in range(tc.epochs):
            batches = (episode_batches(lengths, tc.minibatch) if tc.sequence_training
                       else torch.randperm(M).split(tc.minibatch))
            for batch_idx in batches:
                if tc.sequence_training:
                    idx, lg, val, h = ordered_forward(model, bo, ba, batch_idx)
                else:
                    idx = batch_idx
                    lg, val, h = model(bo[idx], ba[idx])
                lp_all = F.log_softmax(lg, -1)
                lp = lp_all.gather(1, bk[idx, None]).squeeze(1)
                ratio = (lp - blogp[idx]).exp()
                pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - tc.clip, 1 + tc.clip) * adv[idx]).mean()
                vl = F.mse_loss(val, bret[idx])
                ent = -(lp_all.exp() * lp_all).sum(-1).mean()
                vw = F.binary_cross_entropy_with_logits(model.predict_view(h, bk[idx]), bnext[idx],
                                                        reduction="none").mean(-1)
                vw = (vw * bvalid[idx]).sum() / bvalid[idx].sum().clamp(min=1)
                loss = pg + tc.vf_coef * vl - tc.ent_coef * ent + tc.view_coef * vw
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), tc.max_grad)
                opt.step()
                st["pi"] += pg.item()
                st["v"] += vl.item()
                st["view"] += vw.item()
                st["ent"] += ent.item()
                st["kl"] += (blogp[idx] - lp).mean().item()
                st["n"] += 1
        model.eval()
        update += 1
        # ---- 커리큘럼
        lvl = history["level"]
        cur = [s for s in history["sessions"][-tc.curriculum_window:] if s["level"] == lvl]
        if (tc.curriculum and lvl < tc.max_path_len and len(cur) == tc.curriculum_window
                and np.mean([s["clear"] for s in cur]) >= tc.curriculum_threshold):
            history["level"] = min(int(round(lvl * tc.curriculum_factor)), tc.max_path_len)
            env.cfg = level_cfg()
            print(f"[maze] 커리큘럼: 경로 길이 {lvl} → {history['level']} (update {update})", flush=True)
            baselines()
        n = st.pop("n")
        recent = [s for s in history["sessions"][-tc.curriculum_window:] if s["level"] == history["level"]]
        rec = {"update": update, "frames": frames_seen, "sessions": len(history["sessions"]),
               "level": history["level"], "batch": M, **{k: v / n for k, v in st.items()}, "sec": time.time() - tu}
        if recent:
            cl = [s for s in recent if s["clear"]]
            rec.update(clear=len(cl) / len(recent), ret=float(np.mean([s["return"] for s in recent])),
                       clear_frames=float(np.mean([s["frames"] for s in cl])) if cl else float("nan"))
        if tc.sequence_training:
            rec["rollout_frames"] = rollout_frames
            rec["discarded_frames"] = rollout_frames - M
            if replay_error is not None:
                rec["replay_error"] = replay_error
            # 미완료 기록을 다음 정책의 세션/기억과 섞지 않는다.
            env.reset(np.ones(N, bool))
            hist.reset(np.ones(N, bool), env.obs())
            episodes = [[] for _ in range(N)]
            ep_ret.fill(0)
            state = None
        rollout_frames = 0
        history["train"].append(rec)
        print(f"[maze] update {update}  길이 {rec['level']}  세션 {rec['sessions']}"
              f"  클리어 {rec.get('clear', float('nan')):.2f}  클리어 프레임 {rec.get('clear_frames', float('nan')):.0f}"
              f"  보상 {rec.get('ret', float('nan')):.2f}  | pi {rec['pi']:.3f} v {rec['v']:.3f} view {rec['view']:.4f}"
              f" ent {rec['ent']:.2f} kl {rec['kl']:.4f}  {rec['sec']:.1f}s", flush=True)
        tu = time.time()
        if update % tc.eval_every == 0:
            do_eval()
            save()
    if not history["eval"] or history["eval"][-1]["update"] != update:
        do_eval()
    save()
    if tc.video_sessions:
        _, video = run_policy(model, level_cfg(), 1, 4242, video_sessions=tc.video_sessions, top_p=tc.top_p)
        save_video(video, os.path.join(tc.out, "play.gif"))
        print(f"[maze] 플레이 영상 저장: {os.path.join(tc.out, 'play.gif')} ({len(video)} 프레임)", flush=True)
    return history


def plot(history: dict, tc: TrainConfig) -> None:
    out, b = tc.out, tc.bin_sessions
    tr = history["train"]
    if tr:
        line_plot({"policy": [(r["update"], r["pi"]) for r in tr], "value": [(r["update"], r["v"]) for r in tr],
                   "view x10": [(r["update"], 10 * r["view"]) for r in tr]},
                  os.path.join(out, "loss.png"), title="loss", xlabel="update")
    ss = history["sessions"]
    bins = [ss[i:i + b] for i in range(0, len(ss) - b + 1, b)]
    if not bins:
        return
    xs = [(i + 1) * b for i in range(len(bins))]
    ev = history["eval"]
    base = history["baselines"]
    clear = {f"train (per {b} sessions)": [(x, np.mean([s["clear"] for s in g])) for x, g in zip(xs, bins)],
             f"eval (top-p {tc.top_p})": [(r["sessions"], r["clear"]) for r in ev],
             "wall follower": [(r["sessions"], base.get(str(r["path_len"]), {}).get("wall_follower", {})
                                .get("clear", float("nan"))) for r in ev],
             "random": [(r["sessions"], base.get(str(r["path_len"]), {}).get("random", {}).get("clear", float("nan")))
                        for r in ev],
             f"path length / {tc.max_path_len}": [(x, g[-1]["level"] / tc.max_path_len) for x, g in zip(xs, bins)]}
    line_plot(clear, os.path.join(out, "clear.png"), title="clear rate", xlabel="sessions")
    cf = {f"train (per {b} sessions)": [(x, float(np.mean([s["frames"] for s in g if s["clear"]])))
                                        for x, g in zip(xs, bins) if any(s["clear"] for s in g)],
          f"eval (top-p {tc.top_p})": [(r["sessions"], r["clear_frames"]) for r in ev],
          "shortest path": [(x, g[-1]["level"]) for x, g in zip(xs, bins)]}
    line_plot(cf, os.path.join(out, "clear_frames.png"), title="frames to escape (cleared sessions)",
              xlabel="sessions")


def save_video(video: list, path: str, scale: int = 5, fps: int = 20, max_frames: int = 1200) -> None:
    """전체 미로(밝힌 곳만 밝게) + 오른쪽에 모델이 보는 9×9 시야."""
    from PIL import Image, ImageDraw

    imgs = []
    for s in video[:max_frames]:
        g, seen, visits = s["grid"], s["seen"], s["visits"]
        S = g.shape[0]
        rgb = np.full((S, S, 3), 35, np.uint8)                        # 아직 못 본 곳
        rgb[seen & (g == 1)] = (170, 170, 170)                        # 본 벽
        rgb[seen & (g != 1)] = (0, 0, 0)                              # 본 통로
        rgb[(visits > 0) & (g != 1)] = (30, 60, 130)                 # 지나간 칸
        if s["hint"]:
            rgb[s["route"]] = (220, 200, 40)                          # 탈출로
        rgb[g == 2] = (40, 200, 60)                                   # 탈출점 (항상 표시)
        y, x = s["pos"]
        rgb[y, x] = (230, 40, 40)
        big = Image.fromarray(rgb).resize((S * scale, S * scale), Image.NEAREST)
        w = 2 * VIEW + 1
        v = s["view"].astype(bool)                                    # 모델 입력 그대로: 벽, 탈출점, 지나온 길, 탈출로
        vr = np.zeros((w, w, 3), np.uint8)
        vr[v[2]] = (30, 60, 130)
        vr[v[3]] = (220, 200, 40)
        vr[v[0]] = (170, 170, 170)
        vr[v[1]] = (40, 200, 60)
        vr[VIEW, VIEW] = (230, 40, 40)
        vs = 12
        view = Image.fromarray(vr).resize((w * vs, w * vs), Image.NEAREST)
        W, H = S * scale + w * vs + 30, S * scale + 30
        canvas = Image.new("RGB", (W, H), (0, 0, 0))
        canvas.paste(big, (0, 30))
        canvas.paste(view, (S * scale + 15, 50))
        d = ImageDraw.Draw(canvas)
        d.text((4, 3), f"session {s['sess'] + 1}  frame {s['frame']}/{s['limit']}  path {s['dist']}/{s['start']}", fill=(255,) * 3)
        d.text((4, 16), f"reward {s['total']:+.2f}", fill=(200,) * 3)
        d.text((S * scale + 15, 32), "model view", fill=(200,) * 3)
        imgs.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=32))
    if imgs:
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)


def parse(argv=None):
    p = argparse.ArgumentParser(description="Esiak: 미로 탈출 PPO")
    classes = (TrainConfig, MazeModelConfig, MazeConfig)
    for cls in classes:
        for f in dataclasses.fields(cls):
            typ = {"int": int, "float": float, "str": str, "bool": bool}.get(f.type, f.type) \
                if isinstance(f.type, str) else f.type
            if typ is bool:
                typ = lambda v: str(v).lower() in ("1", "true", "yes", "on")  # noqa: E731
            p.add_argument(f"--{f.name}", type=typ, default=f.default)
    a = vars(p.parse_args(argv))
    return tuple(cls(**{f.name: a[f.name] for f in dataclasses.fields(cls)}) for cls in classes)


def main(argv=None) -> None:
    train(*parse(argv))


if __name__ == "__main__":
    main()
