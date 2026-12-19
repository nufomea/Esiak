"""학습된 모델이 한 세션을 플레이하는 모습을 GIF 로 저장한다 (낮은 fps 로 천천히 보기).

예)
  python scripts/play_video.py --ckpt checkpoints/rl/memory/ckpt.pt                     # 8 fps, 첫 세션
  python scripts/play_video.py --ckpt ... --fps 2 --skip_sessions 3 --real_only         # 4번째 세션의 실전만
  python scripts/play_video.py --ckpt ... --sessions 6                                  # 연속 6 세션 + 요약 화면
  python scripts/play_video.py --ckpt ... --games snake --goal_level 0 --rule_prob 0    # 환경 설정 덮어쓰기
왼쪽은 모델이 본 화면, 오른쪽은 모델이 (실행된 키로) 예측한 다음 화면이다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from esiak.rl.ppo import apply_stage, resolve_device  # noqa: E402
from esiak.rl.config import RLConfig, apply_env_overrides  # noqa: E402
from esiak.rl.model import GameModel  # noqa: E402
from esiak.rl.video import make_video, summary_lines  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Esiak 플레이 영상 (GIF)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None, help="GIF 경로 (기본: ckpt 옆 play_s<seed>.gif)")
    ap.add_argument("--fps", type=float, default=8.0, help="재생 속도 (게임 프레임/초). 낮을수록 천천히")
    ap.add_argument("--scale", type=int, default=4, help="화면 확대 배율 (64 → 64*scale 픽셀)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sessions", type=int, default=1, help="연속으로 녹화할 세션 수 (2 이상이면 끝에 요약 화면)")
    ap.add_argument("--skip_sessions", type=int, default=0, help="이만큼 세션을 건너뛰고 녹화 시작")
    ap.add_argument("--real_only", action="store_true", help="실전 구간만 녹화 (연습 구간 생략)")
    ap.add_argument("--greedy", action="store_true", help="샘플링 대신 argmax 행동")
    ap.add_argument("--no_memory_write", action="store_true", help="기억 신경망 기록을 끈다")
    ap.add_argument("--hold_end", type=float, default=2.0, help="마지막 프레임을 보여주는 시간(초)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--env_stage", choices=["final", "current"], default="current",
                    help="환경 단계: final = 원래 클리어 조건·규칙 변형, current = 체크포인트의 커리큘럼 단계")
    args, rest = ap.parse_known_args(argv)

    device = resolve_device(args.device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = RLConfig.from_dict(ck["config"])
    print(f"[env] {apply_stage(cfg, ck, args.env_stage)}")
    apply_env_overrides(cfg, rest)
    model = GameModel(cfg.model, cfg.vision).to(device)
    model.load_state_dict(ck["model"])
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"play_s{args.seed}.gif")
    frames, records = make_video(model, cfg, device, out, sessions=args.sessions, fps=args.fps,
                                 hold_end=args.hold_end, seed=args.seed, skip_sessions=args.skip_sessions,
                                 greedy=args.greedy, real_only=args.real_only,
                                 memory_writes=not args.no_memory_write, scale=args.scale)
    for line in summary_lines(records):
        print(line)
    with open(os.path.splitext(out)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"saved {out}  ({frames} 프레임, {args.fps} fps → 약 {frames / args.fps:.0f}초)")


if __name__ == "__main__":
    main()
