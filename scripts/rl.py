"""ViT + PPO 로 일반 퐁 클리어 학습.

예) python scripts/rl.py --out runs/rl --minutes 30
RLConfig / ViTConfig 의 모든 필드를 --필드 값 으로 바꿀 수 있다.  같은 --out 이면 이어서 학습.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from esiak.rl import main  # noqa: E402

if __name__ == "__main__":
    main()
