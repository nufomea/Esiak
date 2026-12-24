"""고정 난이도 미로에서 일반 Transformer와 ANP를 순차 비교한다.

모든 모델의 환경 프레임 수·난이도·힌트·시드를 맞추고, 훈련 중 사용하지 않은
동일 미로에서 클리어율과 SPL(성공 여부를 반영한 경로 효율)을 평가한다.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from esiak.maze_model import MazeNet
from esiak.maze_rl import parse, run_policy, train


def main(argv=None):
    p = argparse.ArgumentParser(description="ANP 미로 비교 (기본 50 갱신씩, 길이 22)")
    p.add_argument("--out", required=True, help="새 비교 결과 디렉터리")
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--path_len", type=int, default=22)
    p.add_argument("--heldout_sessions", type=int, default=256)
    p.add_argument("--heldout_seed", type=int, default=2027)
    p.add_argument("--frozen", action="store_true", help="동일 기억 모듈의 기록 비활성 대조군도 학습")
    a, rest = p.parse_known_args(argv)
    if a.updates <= 0 or a.heldout_sessions <= 0:
        p.error("updates 와 heldout_sessions 는 양수여야 합니다.")
    root = Path(a.out)
    if root.exists() and any(root.iterdir()):
        p.error("기존 실험을 덮어쓰지 않도록 비어 있는 --out 을 사용하세요.")
    root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for mode in ("none", "anp", "frozen") if a.frozen else ("none", "anp"):
        tc, mcfg, mc = parse(["--batch", "8448", *rest, "--out", str(root / mode), "--memory_mode", mode,
                              "--updates", str(a.updates), "--path_len", str(a.path_len),
                              "--curriculum", "false", "--sequence_training", "true"])
        if tc.eval_seed == a.heldout_seed:
            p.error("heldout_seed 는 학습 중 eval_seed 와 달라야 합니다.")
        hist = train(tc, mcfg, mc)
        model = MazeNet(mcfg)
        ck = torch.load(root / mode / "ckpt.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        model.eval()
        result = {}
        for hint in (0.0, 1.0):
            r = run_policy(model, dataclasses.replace(mc, hint_prob=hint),
                           a.heldout_sessions, a.heldout_seed, top_p=tc.top_p)
            if math.isnan(r["clear_frames"]):
                r["clear_frames"] = None
            result[str(hint)] = r
        summary[mode] = {"parameters": sum(x.numel() for x in model.parameters()),
                         "frames": ck["frames"], "trained_frames": sum(r["batch"] for r in hist["train"]),
                         "seconds": sum(r["sec"] for r in hist["train"]), "heldout": result}
        print(f"[compare] {mode}: {json.dumps(summary[mode], ensure_ascii=False)}", flush=True)
        (root / "comparison.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    assert len({r["frames"] for r in summary.values()}) == 1


if __name__ == "__main__":
    main()
