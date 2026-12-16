"""인터넷에서 한/영 혼합 문서를 받아 corpus.jsonl 로 저장한다 (토크나이저 + base 학습 공용).

예)
  python scripts/download_corpus.py --num_docs 1500000 --ko_ratio 0.6 --out data/corpus.jsonl
중단 후 다시 실행하면 이미 저장된 문서 수를 세어 그 다음부터 이어서 받는다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from esiak.data.sources import make_sources, mixed_text_stream  # noqa: E402
from esiak.utils import ensure_dir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corpus.jsonl")
    ap.add_argument("--num_docs", type=int, default=1_500_000)
    ap.add_argument("--ko_ratio", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ensure_dir(os.path.dirname(args.out) or ".")
    done = 0
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            done = sum(1 for line in f if line.strip())
        print(f"[corpus] 기존 {done:,} 문서 발견 → 이어서 수집")
    if done >= args.num_docs:
        print("[corpus] 이미 완료됨")
        return

    t0, n, counts = time.time(), 0, {}
    stream = mixed_text_stream(make_sources(args.ko_ratio), seed=args.seed, max_docs=args.num_docs)
    with open(args.out, "a", encoding="utf-8") as f:
        for lang, text in stream:
            n += 1
            if n <= done:  # 같은 seed 이므로 같은 순서 → 이미 받은 문서는 건너뜀
                continue
            f.write(json.dumps({"lang": lang, "text": text}, ensure_ascii=False) + "\n")
            counts[lang] = counts.get(lang, 0) + 1
            if n % 10000 == 0:
                print(f"  {n:,}/{args.num_docs:,} docs {counts} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[corpus] 완료: {args.out}  새로 받은 문서 {counts}")


if __name__ == "__main__":
    main()
