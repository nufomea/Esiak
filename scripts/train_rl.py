"""게임 강화학습 (PPO).

예)
  python scripts/train_rl.py --config configs/rl_gpu.json                               # 기억 신경망 모델
  python scripts/train_rl.py --config configs/rl_gpu.json --use_memory false \
         --out_dir checkpoints/rl/baseline                                              # 비교 모델 (기억 없음)
  python scripts/train_rl.py --config configs/rl_cpu.json                               # CPU 용 작은 설정
설정 파일의 어떤 필드든 `--필드이름 값` 으로 덮어쓸 수 있다.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from esiak.rl.ppo import train  # noqa: E402
from esiak.rl.config import parse_rl_config  # noqa: E402


def main(argv=None) -> None:
    cfg, args = parse_rl_config(argv, description="Esiak 게임 강화학습 (PPO)")
    if args.rest:
        raise SystemExit(f"알 수 없는 인자: {args.rest}")
    train(cfg)


if __name__ == "__main__":
    main()
