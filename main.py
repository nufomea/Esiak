"""Esiak 실행기 (Pydroid 3 등 휴대폰 파이썬용).

이 파일을 실행하면 트랜스포머 + PPO 로 64×64 미로 탈출을 15분 학습한다 (runs/maze4, 같은 폴더면 이어서).
인자를 주면 scripts/maze.py 와 같다.
  예) main.py --out runs/maze4 --minutes 60
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from esiak.maze_rl import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:] or ["--out", "runs/maze4", "--minutes", "15"])
