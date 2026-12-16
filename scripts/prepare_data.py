"""corpus.jsonl (토크나이저 학습과 같은 코퍼스) 를 토큰화해 uint16 샤드(.bin)로 저장한다.

각 문서는 `<|시작|> 문서 <|종료|>` 로 이어 붙인다 (<|시작|> 위치로 문서 경계를 복원해 기억 과제를 만든다).
코퍼스 앞쪽 문서들로 검증 세트(--val_tokens)를 만들고, 나머지는 전부 학습 세트가 된다.
예)
  python scripts/prepare_data.py --corpus data/corpus.jsonl --out_dir data/tokens
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from esiak.data.dataset import write_meta, write_shard  # noqa: E402
from esiak.data.sources import iter_corpus  # noqa: E402
from esiak.tokenizer import Tokenizer  # noqa: E402
from esiak.utils import ensure_dir  # noqa: E402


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
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    ap.add_argument("--tokenizer", default="tokenizer/esiak_bpe32k.model")
    ap.add_argument("--out_dir", default="data/tokens")
    ap.add_argument("--val_tokens", type=float, default=5e6)
    ap.add_argument("--max_train_tokens", type=float, default=0, help="0 이면 코퍼스 전체")
    ap.add_argument("--shard_tokens", type=float, default=1e8)
    ap.add_argument("--batch_docs", type=int, default=512)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    tok = Tokenizer(args.tokenizer)
    vocab = tok.vocab_size
    assert vocab <= 65536, "uint16 샤드는 vocab <= 65536 만 지원"
    bos, eos = tok.sos_id, tok.eos_id  # <|시작|>, <|종료|>
    ensure_dir(args.out_dir)

    val_target = int(args.val_tokens)
    train_target = int(args.max_train_tokens) or None
    shard_size = int(args.shard_tokens)
    split, written, shard_id = "val", 0, 0
    totals = {"val": 0, "train": 0}
    buf: list[np.ndarray] = []
    buf_len = 0
    t0 = time.time()

    def flush() -> None:
        nonlocal buf, buf_len, shard_id
        if not buf:
            return
        path = os.path.join(args.out_dir, f"{split}_{shard_id:04d}.bin")
        write_shard(path, np.concatenate(buf))
        print(f"  wrote {path} ({buf_len:,} tokens, {time.time() - t0:.0f}s)", flush=True)
        buf, buf_len, shard_id = [], 0, shard_id + 1

    texts = (t for _, t in iter_corpus(args.corpus))
    done = False
    for docs in batched(texts, args.batch_docs):
        for ids in tok.encode_batch(docs, num_threads=args.threads):
            arr = np.asarray([bos] + ids + [eos], dtype=np.uint16)  # 문서는 자르지 않는다
            buf.append(arr)
            buf_len += len(arr)
            written += len(arr)
            totals[split] += len(arr)
            if split == "val" and written >= val_target:
                flush()
                split, written, shard_id = "train", 0, 0
            elif buf_len >= shard_size:
                flush()
            if split == "train" and train_target and written >= train_target:
                done = True
                break
        if done:
            break
    flush()
    write_meta(args.out_dir, {"vocab_size": vocab, "dtype": "uint16", "bos_id": bos, "eos_id": eos,
                              "pad_id": tok.pad_id, "special_ids": tok.special_ids, "tokenizer": args.tokenizer, "corpus": args.corpus,
                              "tokens": totals})
    print(f"done. {totals}")
    if totals["train"] == 0:
        raise SystemExit("[error] 학습용 토큰이 0 입니다. 코퍼스가 --val_tokens 보다 작습니다. --val_tokens 를 줄이세요.")


if __name__ == "__main__":
    main()
