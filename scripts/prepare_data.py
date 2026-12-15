"""인터넷 텍스트를 스트리밍해 토큰화한 뒤 uint16 샤드(.bin)로 저장한다.

각 문서는 `<bos> 문서 <eos>` 형태로 이어 붙인다.
예)
  python scripts/prepare_data.py --train_tokens 2e9 --val_tokens 5e6 --out_dir data/tokens
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
import sentencepiece as spm  # noqa: E402

from esiak.data.dataset import write_meta, write_shard  # noqa: E402
from esiak.data.sources import make_sources, mixed_text_stream  # noqa: E402


def batched(it, n):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="tokenizer/esiak_bpe32k.model")
    ap.add_argument("--out_dir", default="data/tokens")
    ap.add_argument("--input_file", default=None, help="지정 시 인터넷 대신 로컬 텍스트(빈 줄로 문서 구분)")
    ap.add_argument("--train_tokens", type=float, default=2e9)
    ap.add_argument("--val_tokens", type=float, default=5e6)
    ap.add_argument("--shard_tokens", type=float, default=1e8)
    ap.add_argument("--en_ratio", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1, help="토크나이저 학습(seed=0)과 다른 문서 순서를 사용")
    ap.add_argument("--batch_docs", type=int, default=512)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    vocab = sp.get_piece_size()
    assert vocab <= 65536, "uint16 샤드는 vocab <= 65536 만 지원"
    bos, eos = sp.bos_id(), sp.eos_id()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.input_file:
        with open(args.input_file, encoding="utf-8") as f:
            docs = (d.strip() for d in f.read().split("\n\n") if d.strip())
    else:
        docs = mixed_text_stream(make_sources(args.en_ratio), seed=args.seed)

    targets = [("val", int(args.val_tokens)), ("train", int(args.train_tokens))]
    shard_size = int(args.shard_tokens)
    split_idx, written, shard_id = 0, 0, 0
    buf: list[np.ndarray] = []
    buf_len = 0
    t0 = time.time()

    def flush(split: str, sid: int, arrays: list[np.ndarray]) -> None:
        path = os.path.join(args.out_dir, f"{split}_{sid:04d}.bin")
        write_shard(path, np.concatenate(arrays))
        print(f"  wrote {path} ({sum(len(a) for a in arrays):,} tokens)", flush=True)

    for docs_batch in batched(docs, args.batch_docs):
        if split_idx >= len(targets):
            break
        for ids in sp.encode(docs_batch, num_threads=args.threads):
            split, target = targets[split_idx]
            arr = np.asarray([bos] + ids + [eos], dtype=np.uint16)
            arr = arr[: target - written]  # 목표 토큰 수에서 정확히 자름
            buf.append(arr)
            buf_len += len(arr)
            written += len(arr)
            if buf_len >= shard_size or written >= target:
                flush(split, shard_id, buf)
                buf, buf_len, shard_id = [], 0, shard_id + 1
            if written >= target:
                split_idx, written, shard_id = split_idx + 1, 0, 0
                if split_idx >= len(targets):
                    break
        if split_idx < len(targets):
            elapsed = time.time() - t0
            print(f"[{targets[split_idx][0]}] {written:,}/{targets[split_idx][1]:,} tokens ({elapsed:.0f}s)", flush=True)

    if buf and split_idx < len(targets):  # 소스가 먼저 끝난 경우
        flush(targets[split_idx][0], shard_id, buf)
    write_meta(args.out_dir, {"vocab_size": vocab, "dtype": "uint16", "bos_id": bos, "eos_id": eos,
                              "tokenizer": args.tokenizer, "en_ratio": args.en_ratio})
    print("done.")


if __name__ == "__main__":
    main()
