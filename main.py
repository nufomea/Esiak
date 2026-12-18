"""Esiak 실행기 (Pydroid 3 등 휴대폰 파이썬용 대화형 명령줄).

저장소 폴더 맨 위에 있는 이 파일을 실행하면 같은 폴더의 esiak 패키지를 불러와 명령어를 입력받는다.
준비 (Pydroid 3): 메뉴 → Pip 에서 torch, numpy, pillow 설치 → 저장소 폴더를 폰에 복사 → 이 파일 실행.
  help                  명령어 목록
  train memory 1        기억 모델 1시간 학습 (정지 버튼을 누르면 저장 후 멈춤)
  status / eval / video 학습 기록, 평가, 플레이 영상
체크포인트·결과는 이 파일 옆 esiak_runs/ 폴더에 저장된다.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from esiak.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
