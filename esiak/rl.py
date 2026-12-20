"""PPO 로 ViT 가 일반 퐁을 클리어하도록 학습 (데모·모방 없음, 보상만).

경기: 먼저 goal(3)점을 내면 클리어, 상대가 먼저 내거나 max_frames 를 넘기면 실패.
보상: 득점 +1, 실점 −1, 받아치기 +0.1 (환경 그대로).
평가: 고정 시드의 판 eval_episodes 개를 탐욕(argmax) 정책으로 한 판씩 → 클리어율, 내 점수, 상대 점수, 판 길이.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from .plot import line_plot
from .pong import VecPong
from .vit import START, ViTConfig, ViTPolicy


@dataclasses.dataclass
class RLConfig:
    out: str = "runs/rl"
    n_envs: int = 64
    rollout: int = 128
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 1024
    lr: float = 3e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad: float = 0.5
    goal: int = 3
    opp_period: int = 3
    max_frames: int = 3000
    minutes: float = 15.0
    updates: int = 0          # 0 이면 시간 제한까지
    eval_every: int = 20
    eval_episodes: int = 64
    threads: int = 0
    seed: int = 0


class History:
    """판마다 최근 프레임 K 장·행동 A 개.  새 판은 빈(검은) 프레임과 START 로 채운다."""

    def __init__(self, n: int, K: int, A: int, size: int):
        self.frames = np.zeros((n, K, size, size), np.uint8)
        self.actions = np.full((n, A), START, np.int64)

    def push(self, obs: np.ndarray, action: np.ndarray | None, done: np.ndarray | None = None) -> None:
        if action is not None:
            self.actions = np.concatenate([self.actions[:, 1:], action[:, None]], 1)
        self.frames = np.concatenate([self.frames[:, 1:], obs[:, None]], 1)
        if done is not None and done.any():
            self.frames[done] = 0
            self.frames[done, -1] = obs[done]
            self.actions[done] = START

    def tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.frames.copy()), torch.from_numpy(self.actions.copy())


def make_env(cfg: RLConfig, n: int, seed: int) -> VecPong:
    return VecPong(n, np.random.default_rng(seed), opp_period=cfg.opp_period, goal=cfg.goal,
                   max_frames=cfg.max_frames)


@torch.no_grad()
def evaluate(model: ViTPolicy | None, cfg: RLConfig, policy: str = "model") -> dict:
    """policy: model(탐욕) | random | demo."""
    n = cfg.eval_episodes
    env = make_env(cfg, n, 777)
    hist = History(n, model.cfg.frames if model else 1, model.cfg.actions if model else 1, env.S)
    hist.push(env.obs(), None)
    rng = np.random.default_rng(778)
    active = np.ones(n, bool)
    won, me, opp, length = np.zeros(n, bool), np.zeros(n), np.zeros(n), np.zeros(n)
    while active.any():
        if policy == "model":
            logits, _ = model(*hist.tensors())
            act = logits.argmax(-1).numpy()
        elif policy == "random":
            act = rng.integers(0, 3, n)
        else:
            act = env.key_for(env.demo_intent())
        r = env.step(act)
        me += active * (r >= 0.9)
        opp += active * (r <= -0.9)
        length += active
        done = env.last_done & active
        won |= env.last_won & active
        active &= ~done
        hist.push(env.obs(), act, env.last_done)
    return {"clear": float(won.mean()), "points": float(me.mean()), "lost_points": float(opp.mean()),
            "length": float(length.mean())}


def train(cfg: RLConfig, vc: ViTConfig) -> dict:
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    os.makedirs(cfg.out, exist_ok=True)
    model = ViTPolicy(vc)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0)
    ckpt_path = os.path.join(cfg.out, "ckpt.pt")
    update, frames_seen, history = 0, 0, {"train": [], "eval": [], "baselines": {}}
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["vit_config"] == vc.to_dict():
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            update, frames_seen, history = ck["update"], ck["frames"], ck["history"]
            print(f"[rl] 이어서 학습: update {update}", flush=True)
        else:
            print("[rl] 체크포인트 모델 설정이 달라 새로 시작", flush=True)
    with open(os.path.join(cfg.out, "config.json"), "w") as f:
        json.dump({"rl": dataclasses.asdict(cfg), "vit": vc.to_dict()}, f, indent=1)
    print(f"[rl] 파라미터 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  출력={cfg.out}", flush=True)
    if not history["baselines"]:
        history["baselines"] = {p: evaluate(None, cfg, p) for p in ("random", "demo")}
    for p, r in history["baselines"].items():
        print(f"[rl] 기준 {p}: 클리어 {r['clear']:.2f}  점수 {r['points']:.2f}:{r['lost_points']:.2f}"
              f"  길이 {r['length']:.0f}", flush=True)

    N, T, K, A = cfg.n_envs, cfg.rollout, vc.frames, vc.actions
    env = make_env(cfg, N, cfg.seed + 1000 * update)
    hist = History(N, K, A, env.S)
    hist.push(env.obs(), None)
    ep_ret, ep_len, ep_me, ep_opp = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
    recent = deque(maxlen=100)
    buf_f = torch.zeros(T, N, K, env.S, env.S, dtype=torch.uint8)
    buf_a = torch.zeros(T, N, A, dtype=torch.long)
    buf_act, buf_logp = torch.zeros(T, N, dtype=torch.long), torch.zeros(T, N)
    buf_v, buf_r, buf_d = torch.zeros(T, N), torch.zeros(T, N), torch.zeros(T, N)

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "update": update, "frames": frames_seen,
                    "history": history, "vit_config": vc.to_dict(), "rl_config": dataclasses.asdict(cfg)},
                   ckpt_path)
        with open(os.path.join(cfg.out, "metrics.json"), "w") as f:
            json.dump(history, f, indent=1)
        plot(history, cfg.out)

    def do_eval():
        r = {"update": update, "frames": frames_seen, **evaluate(model, cfg)}
        history["eval"].append(r)
        print(f"[eval] update {update}  클리어 {r['clear']:.2f}  점수 {r['points']:.2f}:{r['lost_points']:.2f}"
              f"  길이 {r['length']:.0f}", flush=True)

    t0 = time.time()
    while True:
        if (cfg.updates and update >= cfg.updates) or (not cfg.updates and (time.time() - t0) / 60 >= cfg.minutes):
            break
        tu = time.time()
        model.eval()
        with torch.no_grad():
            for t in range(T):
                f, a = hist.tensors()
                logits, v = model(f, a)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
                buf_f[t], buf_a[t], buf_act[t], buf_logp[t], buf_v[t] = f, a, act, dist.log_prob(act), v
                an = act.numpy()
                r = env.step(an)
                done = env.last_done.copy()
                buf_r[t], buf_d[t] = torch.from_numpy(r), torch.from_numpy(done.astype(np.float32))
                ep_ret += r
                ep_len += 1
                ep_me += r >= 0.9
                ep_opp += r <= -0.9
                for i in np.flatnonzero(done):
                    recent.append((bool(env.last_won[i]), ep_ret[i], ep_len[i], ep_me[i], ep_opp[i]))
                ep_ret[done] = ep_len[done] = ep_me[done] = ep_opp[done] = 0
                hist.push(env.obs(), an, done)
            _, last_v = model(*hist.tensors())
        frames_seen += T * N
        # GAE
        adv = torch.zeros(T, N)
        gae = torch.zeros(N)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + cfg.gamma * nv * nonterm - buf_v[t]
            gae = delta + cfg.gamma * cfg.lam * nonterm * gae
            adv[t] = gae
        ret = adv + buf_v
        bf, ba = buf_f.view(T * N, K, env.S, env.S), buf_a.view(T * N, A)
        bact, blogp, badv, bret = buf_act.view(-1), buf_logp.view(-1), adv.view(-1), ret.view(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        model.train()
        stats = {"pi": 0.0, "v": 0.0, "ent": 0.0, "kl": 0.0, "n": 0}
        for _ in range(cfg.epochs):
            perm = torch.randperm(T * N)
            for i in range(0, T * N, cfg.minibatch):
                idx = perm[i:i + cfg.minibatch]
                logits, v = model(bf[idx], ba[idx])
                logp_all = F.log_softmax(logits, -1)
                logp = logp_all.gather(1, bact[idx, None]).squeeze(1)
                ratio = (logp - blogp[idx]).exp()
                pg = -torch.min(ratio * badv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * badv[idx]).mean()
                vl = F.mse_loss(v, bret[idx])
                ent = -(logp_all.exp() * logp_all).sum(-1).mean()
                loss = pg + cfg.vf_coef * vl - cfg.ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad)
                opt.step()
                stats["pi"] += pg.item()
                stats["v"] += vl.item()
                stats["ent"] += ent.item()
                stats["kl"] += (blogp[idx] - logp).mean().item()
                stats["n"] += 1
        update += 1
        n = stats.pop("n")
        rec = {"update": update, "frames": frames_seen, **{k: v / n for k, v in stats.items()},
               "sec": time.time() - tu}
        if recent:
            arr = np.array(recent, dtype=np.float64)
            rec.update(clear=arr[:, 0].mean(), ret=arr[:, 1].mean(), length=arr[:, 2].mean(),
                       points=arr[:, 3].mean(), lost_points=arr[:, 4].mean(), episodes=len(recent))
        history["train"].append(rec)
        print(f"[rl] update {update}  프레임 {frames_seen}  클리어 {rec.get('clear', float('nan')):.2f}"
              f"  점수 {rec.get('points', float('nan')):.2f}:{rec.get('lost_points', float('nan')):.2f}"
              f"  보상 {rec.get('ret', float('nan')):.2f}  길이 {rec.get('length', float('nan')):.0f}"
              f"  ent {rec['ent']:.3f}  v {rec['v']:.3f}  kl {rec['kl']:.4f}  {rec['sec']:.1f}s", flush=True)
        if update % cfg.eval_every == 0:
            do_eval()
            save()
    if not history["eval"] or history["eval"][-1]["update"] != update:
        do_eval()
    save()
    return history


def plot(history: dict, out: str) -> None:
    tr, ev = [r for r in history["train"] if "clear" in r], history["eval"]
    series = {"train clear (last 100)": [(r["frames"] / 1e6, r["clear"]) for r in tr],
              "eval clear (greedy)": [(r["frames"] / 1e6, r["clear"]) for r in ev]}
    for p, r in history.get("baselines", {}).items():
        if tr:
            series[f"{p} clear"] = [(tr[0]["frames"] / 1e6, r["clear"]), (tr[-1]["frames"] / 1e6, r["clear"])]
    line_plot(series, os.path.join(out, "clear.png"), title="clear rate", xlabel="frames (M)")
    line_plot({"my points": [(r["frames"] / 1e6, r["points"]) for r in tr],
               "lost points": [(r["frames"] / 1e6, r["lost_points"]) for r in tr]},
              os.path.join(out, "points.png"), title="points per match (train, last 100)", xlabel="frames (M)")


def parse(argv=None) -> tuple[RLConfig, ViTConfig]:
    p = argparse.ArgumentParser(description="Esiak: ViT + PPO 퐁")
    for cls in (RLConfig, ViTConfig):
        for f in dataclasses.fields(cls):
            typ = {"int": int, "float": float, "str": str}.get(f.type, f.type) if isinstance(f.type, str) else f.type
            p.add_argument(f"--{f.name}", type=typ, default=f.default)
    a = vars(p.parse_args(argv))
    return (RLConfig(**{f.name: a[f.name] for f in dataclasses.fields(RLConfig)}),
            ViTConfig(**{f.name: a[f.name] for f in dataclasses.fields(ViTConfig)}))


def main(argv=None) -> None:
    train(*parse(argv))


if __name__ == "__main__":
    main()
