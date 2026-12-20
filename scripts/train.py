"""1단계 학습 (퐁 교과서 시퀀스 예측).

예) python scripts/train.py --out runs/memory --minutes 15                     # 기억 모델
    python scripts/train.py --out runs/nomem --memory false --minutes 15       # 기억 없음 (같은 창)
    python scripts/train.py --out runs/full --memory false --window 0          # 전체 어텐션 (상한 기준선)
TrainConfig / ModelConfig 의 모든 필드를 --필드 값 으로 바꿀 수 있다.  같은 --out 이면 이어서 학습.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from esiak.train import main  # noqa: E402

if __name__ == "__main__":
    main()
