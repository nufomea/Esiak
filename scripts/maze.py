"""미로 탈출 PPO 학습 (기억 신경망 없는 기준 모델).

예) python scripts/maze.py --out runs/maze4 --minutes 30
TrainConfig / MazeModelConfig / MazeConfig 의 모든 필드를 --필드 값 으로 바꿀 수 있다.  같은 --out 이면 이어서 학습.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from esiak.maze_rl import main  # noqa: E402

if __name__ == "__main__":
    main()
