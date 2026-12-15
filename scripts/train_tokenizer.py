"""SentencePiece BPE 토크나이저 학습 (한/영 혼합, 기본 vocab 32k).

예)
  python scripts/train_tokenizer.py --num_docs 300000 --out tokenizer/esiak_bpe32k
  python scripts/train_tokenizer.py --input_file my_corpus.txt   # 로컬 텍스트 사용
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sentencepiece as spm  # noqa: E402

from esiak.data.sources import make_sources, mixed_text_stream  # noqa: E402

# 특수 토큰 id: pad=0, unk=1, bos=2, eos=3
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def dump_corpus(path: str, num_docs: int, en_ratio: float, max_chars: int, seed: int) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for text in mixed_text_stream(make_sources(en_ratio), seed=seed, max_docs=num_docs):
            # SentencePiece 는 줄 단위로 읽으므로 문단 단위로 기록, 문서 길이는 max_chars 로 자름
            for line in text[:max_chars].splitlines():
                line = line.strip()
                if line:
                    f.write(line + "\n")
            n += 1
            if n % 10000 == 0:
                print(f"  {n} docs dumped", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tokenizer/esiak_bpe32k", help="출력 prefix (.model/.vocab)")
    ap.add_argument("--vocab_size", type=int, default=32000)
    ap.add_argument("--input_file", default=None, help="지정 시 인터넷 대신 이 텍스트 파일로 학습")
    ap.add_argument("--corpus_file", default="data/tokenizer_corpus.txt")
    ap.add_argument("--num_docs", type=int, default=300_000)
    ap.add_argument("--en_ratio", type=float, default=0.5)
    ap.add_argument("--max_chars", type=int, default=20_000)
    ap.add_argument("--input_sentence_size", type=int, default=5_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    corpus = args.input_file
    if corpus is None:
        corpus = args.corpus_file
        print(f"[tokenizer] 인터넷에서 {args.num_docs} 문서 수집 -> {corpus}")
        dump_corpus(corpus, args.num_docs, args.en_ratio, args.max_chars, args.seed)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=corpus,
        model_prefix=args.out,
        model_type="bpe",
        vocab_size=args.vocab_size,
        character_coverage=0.9995,      # 한글/한자 등 다양한 문자 커버
        byte_fallback=True,             # 미등록 문자는 바이트로 분해 -> UNK 없음
        split_digits=True,
        allow_whitespace_only_pieces=True,
        remove_extra_whitespaces=False,
        normalization_rule_name="identity",
        pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        input_sentence_size=args.input_sentence_size,
        shuffle_input_sentence=True,
        num_threads=args.threads,
        train_extremely_large_corpus=False,
    )
    sp = spm.SentencePieceProcessor(model_file=args.out + ".model")
    print(f"[tokenizer] 완료: {args.out}.model  vocab={sp.get_piece_size()}")
    for s in ["Hello, world! Neural plasticity.", "안녕하세요, 신경 가소성을 연구합니다."]:
        print("  ", s, "->", sp.encode(s, out_type=str))


if __name__ == "__main__":
    main()
