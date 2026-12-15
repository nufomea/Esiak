"""SentencePiece BPE 토크나이저 학습 (corpus.jsonl 사용, 기본 vocab 32k).

예)
  python scripts/train_tokenizer.py --corpus data/corpus.jsonl --out tokenizer/esiak_bpe32k
코퍼스 전체 중 최대 --max_docs 문서를 줄 단위로 풀어 쓰고, SentencePiece 가 그중
--input_sentence_size 문장을 무작위 표본으로 학습한다.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sentencepiece as spm  # noqa: E402

from esiak.data.sources import iter_corpus  # noqa: E402

# 특수 토큰 id: pad=0, unk=1, bos=2, eos=3
PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def corpus_to_lines(corpus: str, out_txt: str, max_docs: int, max_chars: int) -> None:
    os.makedirs(os.path.dirname(out_txt) or ".", exist_ok=True)
    with open(out_txt, "w", encoding="utf-8") as f:
        for i, (_, text) in enumerate(iter_corpus(corpus)):
            if i >= max_docs:
                break
            for line in text[:max_chars].splitlines():
                line = line.strip()
                if line:
                    f.write(line + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.jsonl")
    ap.add_argument("--out", default="tokenizer/esiak_bpe32k", help="출력 prefix (.model/.vocab)")
    ap.add_argument("--vocab_size", type=int, default=32000)
    ap.add_argument("--lines_file", default="data/tokenizer_lines.txt")
    ap.add_argument("--max_docs", type=int, default=1_500_000)
    ap.add_argument("--max_chars", type=int, default=20_000)
    ap.add_argument("--input_sentence_size", type=int, default=5_000_000)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    print(f"[tokenizer] {args.corpus} → {args.lines_file}")
    corpus_to_lines(args.corpus, args.lines_file, args.max_docs, args.max_chars)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=args.lines_file,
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
    )
    sp = spm.SentencePieceProcessor(model_file=args.out + ".model")
    print(f"[tokenizer] 완료: {args.out}.model  vocab={sp.get_piece_size()}")
    for s in ["Hello, world! Neural plasticity.", "안녕하세요, 신경 가소성을 연구합니다."]:
        print("  ", s, "->", sp.encode(s, out_type=str))


if __name__ == "__main__":
    main()
