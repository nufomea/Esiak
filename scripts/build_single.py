"""esiak 패키지를 하나의 실행 파일(pydroid/main.py)로 합친다 (Pydroid 등 휴대폰 파이썬용).

  python scripts/build_single.py            # pydroid/main.py 생성
  python scripts/build_single.py --check    # 최신인지 확인 (다르면 종료 코드 1)

모듈을 의존 순서대로 이어 붙이고, 패키지 내부(상대) import 와 `from __future__` 줄만 빼낸다.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "pydroid", "main.py")
MODULES = [
    "esiak/config.py", "esiak/utils.py",
    "esiak/model/layers.py", "esiak/model/attention.py", "esiak/model/memory.py", "esiak/model/moe.py",
    "esiak/model/block.py",
    "esiak/optim/muon.py", "esiak/optim/builder.py",
    "esiak/games/base.py", "esiak/games/pong.py", "esiak/games/snake.py", "esiak/games/dodge.py",
    "esiak/games/session.py",
    "esiak/rl/model.py", "esiak/rl/config.py", "esiak/rl/a2c.py", "esiak/rl/video.py",
    "esiak/cli.py",
]
HEADER = '''"""Esiak 단일 실행 파일 (Pydroid 3 등 휴대폰 파이썬용) — 기억 신경망 게임 강화학습.

자동 생성 파일입니다. 직접 고치지 말고 저장소에서 `python scripts/build_single.py` 로 다시 만드세요.

준비 (Pydroid 3): 메뉴 → Pip 에서 torch, numpy, pillow 설치.
실행: 이 파일을 열고 실행 버튼 → 명령어 입력 (help 로 목록).
  train memory 1        기억 모델 1시간 학습 (정지 버튼을 누르면 저장 후 멈춤)
  train baseline 1      비교 모델(기억 없음) 학습
  status                학습 기록 요약
  eval memory 100       평가 (메인 고정, 기억만 갱신)
  video memory fps=2    한 세션 플레이 영상 (GIF)
체크포인트·결과는 이 파일 옆 esiak_runs/ 폴더에 저장됩니다.
Kaggle 에서 학습한 rl/memory/ckpt.pt 를 esiak_runs/memory/ 에 복사하면 이어서 쓸 수 있습니다.
"""
from __future__ import annotations
'''
REL_IMPORT = re.compile(r"^\s*from \.+[\w.]* import .*$")


def build() -> str:
    parts = [HEADER]
    for rel in MODULES:
        src = open(os.path.join(REPO, rel), encoding="utf-8").read()
        lines = []
        for line in src.split("\n"):
            if line.strip() == "from __future__ import annotations":
                continue
            if REL_IMPORT.match(line):
                assert not line.rstrip().endswith("("), f"여러 줄 상대 import 는 지원하지 않음: {rel}: {line}"
                continue
            lines.append(line)
        body = "\n".join(lines).strip("\n")
        parts.append(f"\n\n# {'=' * 100}\n# {rel}\n# {'=' * 100}\n{body}\n")
    return "".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    text = build()
    if args.check:
        cur = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
        if cur != text:
            print("pydroid/main.py 가 최신이 아닙니다: python scripts/build_single.py")
            sys.exit(1)
        print("pydroid/main.py 최신")
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"생성: {OUT} ({len(text.splitlines())} 줄)")


if __name__ == "__main__":
    main()
