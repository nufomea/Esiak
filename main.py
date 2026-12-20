"""Esiak 실행기 (Pydroid 3 등 휴대폰 파이썬용).

이 파일을 실행하면 기억 모델을 15분 학습한다.  인자를 주면 scripts/train.py 와 같다.
  예) main.py --out runs/nomem --memory false --minutes 30
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from esiak.train import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1:] or ["--out", "runs/memory", "--minutes", "15"])
