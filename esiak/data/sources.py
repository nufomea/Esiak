"""인터넷(HuggingFace Hub) 텍스트 소스: 한/영 혼합 스트리밍 + 문서 코퍼스(jsonl) 입출력.

기본 소스 (한국어 6 : 영어 4)
* 한국어: HuggingFaceFW/fineweb-2    (config: kor_Hang)
* 영어:   HuggingFaceFW/fineweb-edu  (config: sample-10BT)

수집한 문서는 `data/corpus.jsonl` (한 줄에 {"lang":..., "text":...}) 하나로 저장되며,
토크나이저 학습과 base 모델 학습이 모두 이 코퍼스를 사용한다.
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Iterator


@dataclass
class TextSource:
    lang: str              # 표시용 언어 태그
    name: str              # HF dataset 경로
    config: str | None     # HF dataset config 이름
    weight: float          # 혼합 비율
    split: str = "train"
    text_field: str = "text"


def make_sources(ko_ratio: float = 0.6) -> list[TextSource]:
    return [
        TextSource("ko", "HuggingFaceFW/fineweb-2", "kor_Hang", weight=ko_ratio),
        TextSource("en", "HuggingFaceFW/fineweb-edu", "sample-10BT", weight=1.0 - ko_ratio),
    ]


DEFAULT_SOURCES = make_sources(0.6)


def _stream(src: TextSource, seed: int) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(src.name, src.config, split=src.split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    for ex in ds:
        text = ex.get(src.text_field)
        if text:
            yield text


def mixed_text_stream(
    sources: list[TextSource], seed: int = 0, max_docs: int | None = None
) -> Iterator[tuple[str, str]]:
    """가중치 비율에 따라 여러 소스에서 문서를 섞어 (lang, text) 로 내보낸다."""
    rng = random.Random(seed)
    iters = [_stream(s, seed) for s in sources]
    langs = [s.lang for s in sources]
    weights = [s.weight for s in sources]
    n = 0
    while iters and (max_docs is None or n < max_docs):
        i = rng.choices(range(len(iters)), weights=weights)[0]
        try:
            yield langs[i], next(iters[i])
            n += 1
        except StopIteration:
            del iters[i], weights[i], langs[i]


def iter_corpus(path: str) -> Iterator[tuple[str, str]]:
    """corpus.jsonl 에서 (lang, text) 를 순서대로 읽는다."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                yield d.get("lang", ""), d["text"]
