"""학습된 게임 모델 평가: 메인 파라미터는 고정, 기억 신경망만 온라인으로 갱신하며 플레이한다.

예)
  python scripts/eval_rl.py --ckpt checkpoints/rl/memory/ckpt.pt --sessions 300
  python scripts/eval_rl.py --ckpt checkpoints/rl/memory/ckpt.pt --no_memory_write   # 기억 기록 끔 (기억 효과 확인)
  python scripts/eval_rl.py --ckpt checkpoints/rl/baseline/ckpt.pt                   # 비교 모델
결과는 화면과 --out JSON 으로 저장된다.  환경 설정(규칙 등)은 `--필드이름 값` 으로 덮어쓸 수 있다.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from esiak.rl.a2c import evaluate, resolve_device  # noqa: E402
from esiak.rl.config import RLConfig, _parse  # noqa: E402
from esiak.rl.model import GameModel  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Esiak 게임 모델 평가")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sessions", type=int, default=300, help="평가할 세션 수")
    ap.add_argument("--n_envs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--greedy", action="store_true", help="샘플링 대신 argmax 행동")
    ap.add_argument("--no_memory_write", action="store_true", help="기억 신경망 기록을 끈다 (기본값 고정)")
    ap.add_argument("--out", default=None, help="결과 JSON 경로 (기본: ckpt 옆 eval_*.json)")
    args, rest = ap.parse_known_args(argv)

    device = resolve_device(args.device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = RLConfig.from_dict(ck["config"])
    # 환경 설정 덮어쓰기: --practice_frames 64 --rule_prob 1.0 등
    env_fields = {f.name: f for f in dataclasses.fields(cfg.env)}
    it = iter(rest)
    for tok in it:
        name = tok.lstrip("-")
        if not tok.startswith("--") or name not in env_fields:
            raise SystemExit(f"알 수 없는 인자: {tok}")
        setattr(cfg.env, name, _parse(env_fields[name], getattr(cfg.env, name), next(it)))
    if cfg.train.dtype == "auto" and device == "cpu":
        cfg.train.dtype = "float32"

    model = GameModel(cfg.model, cfg.vision).to(device)
    model.load_state_dict(ck["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    res = evaluate(model, cfg, args.sessions, args.n_envs, args.seed, device,
                   memory_writes=not args.no_memory_write, greedy=args.greedy)
    res.update({"ckpt": args.ckpt, "update": ck.get("update"), "use_memory": cfg.model.use_memory,
                "greedy": args.greedy})
    print(json.dumps(res, indent=2, ensure_ascii=False))
    out = args.out or os.path.join(os.path.dirname(args.ckpt),
                                   f"eval{'' if not cfg.model.use_memory else '_mem' if res['memory_writes'] else '_nomem'}"
                                   f"{'_greedy' if args.greedy else ''}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
