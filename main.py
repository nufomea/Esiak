"""Esiak 실행기 (Pydroid 3 등 휴대폰 파이썬용).

이 파일을 실행하면 ViT + PPO 로 네 막대 퐁을 15분 학습한다 (runs/rl, 같은 폴더면 이어서).  인자를 주면 scripts/rl.py 와 같다.
  예) main.py --out runs/rl --minutes 60
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from esiak.rl import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:] or ["--out", "runs/rl", "--minutes", "15"])
