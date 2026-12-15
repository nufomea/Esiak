"""인터넷(HuggingFace Hub) 텍스트 소스: 한/영 혼합 스트리밍.

기본 소스
* 영어:   HuggingFaceFW/fineweb-edu  (config: sample-10BT)
* 한국어: HuggingFaceFW/fineweb-2    (config: kor_Hang)
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator


@dataclass
class TextSource:
    name: str              # HF dataset 경로
    config: str | None     # HF dataset config 이름
    weight: float          # 혼합 비율 (정규화됨)
    split: str = "train"
    text_field: str = "text"


def make_sources(en_ratio: float = 0.5) -> list[TextSource]:
    return [
        TextSource("HuggingFaceFW/fineweb-edu", "sample-10BT", weight=en_ratio),
        TextSource("HuggingFaceFW/fineweb-2", "kor_Hang", weight=1.0 - en_ratio),
    ]


DEFAULT_SOURCES = make_sources(0.5)


def _stream(src: TextSource, seed: int, skip: int = 0) -> Iterator[str]:
    from datasets import load_dataset

    ds = load_dataset(src.name, src.config, split=src.split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=10_000)
    if skip:
        ds = ds.skip(skip)
    for ex in ds:
        text = ex.get(src.text_field)
        if text:
            yield text


def mixed_text_stream(
    sources: list[TextSource], seed: int = 0, max_docs: int | None = None, skip_per_source: int = 0
) -> Iterator[str]:
    """가중치 비율에 따라 여러 소스에서 문서를 섞어 내보낸다. 한 소스가 끝나면 나머지로 계속한다."""
    rng = random.Random(seed)
    iters = [_stream(s, seed, skip_per_source) for s in sources]
    weights = [s.weight for s in sources]
    n = 0
    while iters and (max_docs is None or n < max_docs):
        i = rng.choices(range(len(iters)), weights=weights)[0]
        try:
            yield next(iters[i])
            n += 1
        except StopIteration:
            del iters[i], weights[i]
