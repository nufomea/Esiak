"""PPO + 다음 프레임 예측 보조 손실로 ViT 가 네 막대 퐁을 클리어하도록 학습.

세션: 400 프레임, 먼저 5점이면 승리(클리어) → 세션 종료.  패배하면 재시작(같은 세션, 타이머 계속).
커리큘럼 (curriculum): 학습 세션의 공 개수를 1~단계 로 뽑는다.  단계 1(공 1개)에서 시작해, 현재 단계의 최근
  curriculum_window 세션 클리어율이 curriculum_threshold 이상이면 한 단계 올린다 (최대 PongConfig.max_balls).
  평가는 항상 원래 설정(공 1~4개)으로 한다.
행동: 키 5개 독립 베르누이 (모두 꺼짐 = 없음).
보조 손실: 누른 키를 반영해 다음 화면(원래 화면, 잔상 없음)을 예측하는 BCE (세션이 끝나는 프레임은 제외).
학습이 끝나면 loss.png (로스), clear.png (클리어율), clear_frames.png (클리어 프레임 수), play.gif (플레이 영상).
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

from .plot import line_plot
from .pong4 import N_KEYS, Pong4, PongConfig
from .vit import ACTION_DIM, ViT, ViTConfig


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
    ent_coef: float = 0.003
    vf_coef: float = 0.5
    frame_coef: float = 1.0
    max_grad: float = 0.5
    trail_decay: float = 0.5   # 잔상: 중첩 = max(현재, decay × 직전 중첩)
    minutes: float = 15.0
    updates: int = 0           # 0 이면 시간 제한까지
    curriculum: bool = True    # 공 개수 커리큘럼: 공 1개에서 시작해 클리어율이 오르면 최대 개수를 하나씩 늘림
    curriculum_threshold: float = 0.7
    curriculum_window: int = 200
    eval_every: int = 20
    eval_sessions: int = 64
    bin_sessions: int = 100    # 그래프: 이 세션 수씩 묶어 평균
    video_sessions: int = 3
    threads: int = 0
    seed: int = 0


class Observer:
    """세션별 잔상 중첩 프레임 2개와 최근 행동 8개."""

    def __init__(self, n: int, K: int, A: int, decay: float):
        self.decay = decay
        self.frames = np.zeros((n, K, 32, 32), np.float32)
        self.actions = np.zeros((n, A, ACTION_DIM), np.float32)
        self.actions[:, :, N_KEYS] = 1

    def reset(self, mask: np.ndarray, frame: np.ndarray) -> None:
        self.frames[mask] = 0
        self.frames[mask, -1] = frame[mask]
        self.actions[mask] = 0
        self.actions[mask, :, N_KEYS] = 1

    def push(self, frame: np.ndarray, keys: np.ndarray, done: np.ndarray) -> None:
        comp = np.maximum(frame, self.decay * self.frames[:, -1])
        self.frames = np.concatenate([self.frames[:, 1:], comp[:, None]], 1)
        act = np.zeros((len(keys), 1, ACTION_DIM), np.float32)
        act[:, 0, :N_KEYS] = keys
        self.actions = np.concatenate([self.actions[:, 1:], act], 1)
        self.reset(done, frame)

    def tensors(self):
        return torch.from_numpy(self.frames.copy()), torch.from_numpy(self.actions.copy())


def bern(logits: torch.Tensor, keys: torch.Tensor):
    """독립 베르누이: (log prob 합, 엔트로피 합)."""
    logp = -F.binary_cross_entropy_with_logits(logits, keys.float(), reduction="none").sum(-1)
    p = torch.sigmoid(logits)
    ent = F.binary_cross_entropy_with_logits(logits, p, reduction="none").sum(-1)
    return logp, ent


def play(model: ViT | None, pc: PongConfig, rc: RLConfig, n: int, seed: int, policy: str = "model",
         record: bool = False):
    """각 판에서 세션 하나씩 끝까지 (model 은 탐욕: 확률 > 0.5 인 키를 누름).  record=True 면 판 0 의 영상 프레임."""
    env = Pong4(n, np.random.default_rng(seed), pc)
    vc = model.cfg if model is not None else ViTConfig()
    obs = Observer(n, vc.frames, vc.actions, rc.trail_decay)
    obs.reset(np.ones(n, bool), env.render())
    rng = np.random.default_rng(seed + 1)
    active = np.ones(n, bool)
    ret, won, frames = np.zeros(n), np.zeros(n, bool), np.zeros(n)
    restarts = np.zeros(n)
    video, sess, total = [], 0, 0.0
    target_sessions = rc.video_sessions if record else 1
    while active.any() or (record and sess < target_sessions):
        if policy == "model":
            with torch.no_grad():
                logits, _, _ = model(*obs.tensors())
            keys = (logits > 0).numpy().astype(np.int64)
        elif policy == "random":
            keys = rng.integers(0, 2, (n, N_KEYS))
        else:
            keys = env.heuristic_keys()
        score = (int(env.score_me[0]), int(env.score_opp[0]))
        frame0 = int(env.frame[0])
        r = env.step(keys)
        if record and sess < target_sessions:
            total += r[0]
            video.append((obs.frames[0, -1].copy(), keys[0].copy(), score, frame0 + 1, sess, total))
        done = env.done
        ret += active * r
        restarts += active * env.restarted
        frames += active
        won |= done & env.won & active
        if record and done[0]:
            sess += 1
            total = 0.0
        active &= ~done
        obs.push(env.render(), keys, done)
    res = {"clear": float(won.mean()), "return": float(ret.mean()), "restarts": float(restarts.mean()),
           "clear_frames": float(frames[won].mean()) if won.any() else float("nan"), "frames": float(frames.mean())}
    return (res, video) if record else res


def train(rc: RLConfig, vc: ViTConfig, pc: PongConfig) -> dict:
    if rc.threads:
        torch.set_num_threads(rc.threads)
    torch.manual_seed(rc.seed)
    os.makedirs(rc.out, exist_ok=True)
    model = ViT(vc)
    opt = torch.optim.AdamW(model.parameters(), lr=rc.lr, weight_decay=0.0)
    ckpt_path = os.path.join(rc.out, "ckpt.pt")
    update, frames_seen = 0, 0
    history = {"train": [], "sessions": [], "eval": [], "baselines": {}, "level": pc.min_balls}
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["vit_config"] == vc.to_dict() and ck["pong_config"] == dataclasses.asdict(pc):
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            update, frames_seen, history = ck["update"], ck["frames"], ck["history"]
            print(f"[rl] 이어서 학습: update {update}", flush=True)
        else:
            print("[rl] 체크포인트 설정이 달라 새로 시작", flush=True)
    with open(os.path.join(rc.out, "config.json"), "w") as f:
        json.dump({"rl": dataclasses.asdict(rc), "vit": vc.to_dict(), "pong": dataclasses.asdict(pc)}, f, indent=1)
    print(f"[rl] 파라미터 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M  출력={rc.out}", flush=True)
    if not history["baselines"]:
        history["baselines"] = {p: play(None, pc, rc, rc.eval_sessions, 777, p) for p in ("random", "heuristic")}
    for p, r in history["baselines"].items():
        print(f"[rl] 기준 {p}: 클리어 {r['clear']:.2f}  클리어 프레임 {r['clear_frames']:.0f}  보상 {r['return']:.2f}"
              f"  재시작 {r['restarts']:.2f}", flush=True)

    N, T, K, A = rc.n_envs, rc.rollout, vc.frames, vc.actions
    if not rc.curriculum:
        history["level"] = pc.max_balls
    train_pc = dataclasses.replace(pc, max_balls=history["level"])
    env = Pong4(N, np.random.default_rng(rc.seed + 1000 + update), train_pc)
    print(f"[rl] 커리큘럼 단계: 공 {pc.min_balls}~{history['level']}개", flush=True)
    obs = Observer(N, K, A, rc.trail_decay)
    obs.reset(np.ones(N, bool), env.render())
    ep_ret, ep_restarts = np.zeros(N), np.zeros(N)
    buf_f = torch.zeros(T, N, K, 32, 32)
    buf_a = torch.zeros(T, N, A, ACTION_DIM)
    buf_k = torch.zeros(T, N, N_KEYS)
    buf_next = torch.zeros(T, N, 32, 32)
    buf_logp, buf_v, buf_r, buf_d = (torch.zeros(T, N) for _ in range(4))

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "update": update, "frames": frames_seen,
                    "history": history, "vit_config": vc.to_dict(), "pong_config": dataclasses.asdict(pc),
                    "rl_config": dataclasses.asdict(rc)}, ckpt_path)
        with open(os.path.join(rc.out, "metrics.json"), "w") as f:
            json.dump(history, f, indent=1)
        plot(history, rc)

    def do_eval():
        r = {"update": update, "frames": frames_seen, "sessions": len(history["sessions"]),
             **play(model, pc, rc, rc.eval_sessions, 777)}
        history["eval"].append(r)
        print(f"[eval] update {update}  클리어 {r['clear']:.2f}  클리어 프레임 {r['clear_frames']:.0f}"
              f"  보상 {r['return']:.2f}  재시작 {r['restarts']:.2f}", flush=True)

    t0 = time.time()
    while True:
        if (rc.updates and update >= rc.updates) or (not rc.updates and (time.time() - t0) / 60 >= rc.minutes):
            break
        tu = time.time()
        model.eval()
        with torch.no_grad():
            for t in range(T):
                f, a = obs.tensors()
                logits, v, _ = model(f, a)
                keys = torch.bernoulli(torch.sigmoid(logits))
                logp, _ = bern(logits, keys)
                kn = keys.numpy().astype(np.int64)
                frame_before = env.frame.copy()
                r = env.step(kn)
                done = env.done.copy()
                nxt = env.render()
                buf_f[t], buf_a[t], buf_k[t], buf_logp[t], buf_v[t] = f, a, keys, logp, v
                buf_r[t], buf_d[t] = torch.from_numpy(r), torch.from_numpy(done.astype(np.float32))
                buf_next[t] = torch.from_numpy(nxt)
                ep_ret += r
                ep_restarts += env.restarted
                for i in np.flatnonzero(done):
                    history["sessions"].append({"clear": bool(env.won[i]), "frames": int(frame_before[i] + 1),
                                                "return": float(ep_ret[i]), "restarts": int(ep_restarts[i]),
                                                "level": history["level"]})
                ep_ret[done] = 0
                ep_restarts[done] = 0
                obs.push(nxt, kn, done)
            _, last_v, _ = model(*obs.tensors())
        frames_seen += T * N
        adv = torch.zeros(T, N)
        gae = torch.zeros(N)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            gae = buf_r[t] + rc.gamma * nv * nonterm - buf_v[t] + rc.gamma * rc.lam * nonterm * gae
            adv[t] = gae
        ret = adv + buf_v
        M = T * N
        bf, ba, bk, bn = buf_f.view(M, K, 32, 32), buf_a.view(M, A, ACTION_DIM), buf_k.view(M, -1), buf_next.view(M, -1)
        blogp, bret, bvalid = buf_logp.view(-1), ret.view(-1), 1.0 - buf_d.view(-1)
        badv = adv.view(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        model.train()
        st = {"pi": 0.0, "v": 0.0, "frame": 0.0, "ent": 0.0, "kl": 0.0, "n": 0}
        for _ in range(rc.epochs):
            perm = torch.randperm(M)
            for i in range(0, M, rc.minibatch):
                idx = perm[i:i + rc.minibatch]
                logits, v, h = model(bf[idx], ba[idx])
                logp, ent = bern(logits, bk[idx])
                ratio = (logp - blogp[idx]).exp()
                pg = -torch.min(ratio * badv[idx], ratio.clamp(1 - rc.clip, 1 + rc.clip) * badv[idx]).mean()
                vl = F.mse_loss(v, bret[idx])
                fl = F.binary_cross_entropy_with_logits(model.predict_frame(h, bk[idx]), bn[idx],
                                                        reduction="none").mean(-1)
                fl = (fl * bvalid[idx]).sum() / bvalid[idx].sum().clamp(min=1)
                loss = pg + rc.vf_coef * vl - rc.ent_coef * ent.mean() + rc.frame_coef * fl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), rc.max_grad)
                opt.step()
                st["pi"] += pg.item()
                st["v"] += vl.item()
                st["frame"] += fl.item()
                st["ent"] += ent.mean().item()
                st["kl"] += (blogp[idx] - logp).mean().item()
                st["n"] += 1
        update += 1
        lvl = history["level"]
        cur = [s for s in history["sessions"][-rc.curriculum_window:] if s["level"] == lvl]
        if (rc.curriculum and lvl < pc.max_balls and len(cur) == rc.curriculum_window
                and np.mean([s["clear"] for s in cur]) >= rc.curriculum_threshold):
            history["level"] = lvl + 1
            env.cfg = dataclasses.replace(pc, max_balls=lvl + 1)   # 새로 시작하는 세션부터 적용
            print(f"[rl] 커리큘럼 단계 상승: 공 {pc.min_balls}~{lvl + 1}개 (update {update})", flush=True)
        n = st.pop("n")
        rec = {"update": update, "frames": frames_seen, "sessions": len(history["sessions"]), "level": history["level"],
               **{k: v / n for k, v in st.items()}, "sec": time.time() - tu}
        recent = history["sessions"][-100:]
        if recent:
            cl = [s for s in recent if s["clear"]]
            rec.update(clear=len(cl) / len(recent), ret=float(np.mean([s["return"] for s in recent])),
                       clear_frames=float(np.mean([s["frames"] for s in cl])) if cl else float("nan"),
                       restarts=float(np.mean([s["restarts"] for s in recent])))
        history["train"].append(rec)
        print(f"[rl] update {update}  공≤{rec['level']}  세션 {rec['sessions']}  클리어 {rec.get('clear', float('nan')):.2f}"
              f"  클리어 프레임 {rec.get('clear_frames', float('nan')):.0f}  보상 {rec.get('ret', float('nan')):.2f}"
              f"  재시작 {rec.get('restarts', float('nan')):.2f}  | pi {rec['pi']:.3f} v {rec['v']:.3f}"
              f" frame {rec['frame']:.4f} ent {rec['ent']:.2f} kl {rec['kl']:.4f}  {rec['sec']:.1f}s", flush=True)
        if update % rc.eval_every == 0:
            do_eval()
            save()
    if not history["eval"] or history["eval"][-1]["update"] != update:
        do_eval()
    save()
    if rc.video_sessions:
        res, video = play(model, pc, rc, 1, 4242, record=True)
        save_video(video, os.path.join(rc.out, "play.gif"))
        print(f"[rl] 플레이 영상 저장: {os.path.join(rc.out, 'play.gif')} ({len(video)} 프레임)", flush=True)
    return history


def plot(history: dict, rc: RLConfig) -> None:
    out, b = rc.out, rc.bin_sessions
    tr = history["train"]
    if tr:
        line_plot({"policy": [(r["update"], r["pi"]) for r in tr], "value": [(r["update"], r["v"]) for r in tr],
                   "frame x10": [(r["update"], 10 * r["frame"]) for r in tr]},
                  os.path.join(out, "loss.png"), title="loss", xlabel="update")
    ss = history["sessions"]
    bins = [ss[i:i + b] for i in range(0, len(ss) - b + 1, b)]
    if not bins:
        return
    xs = [(i + 1) * b for i in range(len(bins))]
    clear = {f"train (per {b} sessions)": [(x, np.mean([s["clear"] for s in g])) for x, g in zip(xs, bins)],
             "eval (greedy)": [(r["sessions"], r["clear"]) for r in history["eval"]]}
    for p, r in history["baselines"].items():
        clear[p] = [(xs[0], r["clear"]), (xs[-1], r["clear"])]
    clear["ball level / 4"] = [(x, g[-1].get("level", 4) / 4) for x, g in zip(xs, bins)]
    line_plot(clear, os.path.join(out, "clear.png"), title="clear rate", xlabel="sessions")
    cf = {f"train (per {b} sessions)": [(x, float(np.mean([s["frames"] for s in g if s["clear"]])))
                                        for x, g in zip(xs, bins) if any(s["clear"] for s in g)],
          "eval (greedy)": [(r["sessions"], r["clear_frames"]) for r in history["eval"]]}
    for p, r in history["baselines"].items():
        cf[p] = [(xs[0], r["clear_frames"]), (xs[-1], r["clear_frames"])]
    line_plot(cf, os.path.join(out, "clear_frames.png"), title="frames to clear (cleared sessions)",
              xlabel="sessions")


def save_video(video: list, path: str, scale: int = 8, fps: int = 30) -> None:
    """모델이 보는 잔상 중첩 화면 + 위쪽 정보줄 (세션, 프레임, 점수, 누른 키, 누적 보상)."""
    from PIL import Image, ImageDraw

    from .pong4 import KEY_NAMES  # noqa: F401  (키 이름은 영문 약자로 표시)

    names = ["U", "D", "L", "R", "S"]
    imgs = []
    for frame, keys, score, fno, sess, total in video:
        g = (np.clip(frame, 0, 1) * 255).astype(np.uint8)
        img = Image.fromarray(g, "L").resize((32 * scale, 32 * scale), Image.NEAREST)
        canvas = Image.new("L", (32 * scale, 32 * scale + 34), 0)
        canvas.paste(img, (0, 34))
        d = ImageDraw.Draw(canvas)
        pressed = "".join(n if k else "." for n, k in zip(names, keys))
        d.text((4, 3), f"session {sess + 1}  frame {fno}/400  score {score[0]}:{score[1]}", fill=255)
        d.text((4, 18), f"keys {pressed}  reward {total:+.2f}", fill=200)
        d.line([(0, 33), (32 * scale, 33)], fill=90)
        imgs.append(canvas.convert("P"))
    if imgs:
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)


def parse(argv=None):
    p = argparse.ArgumentParser(description="Esiak: ViT + PPO 네 막대 퐁")
    classes = (RLConfig, ViTConfig, PongConfig)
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
