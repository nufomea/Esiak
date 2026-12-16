"""토큰 샤드(uint16 .bin) 로더. 연속된 토큰 스트림에서 무작위 길이 seq_len 윈도를 뽑는다."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import torch

TOKEN_DTYPE = np.uint16  # vocab 32k < 65536


def write_shard(path: str, tokens: np.ndarray) -> None:
    tokens.astype(TOKEN_DTYPE).tofile(path)


def write_meta(data_dir: str, meta: dict) -> None:
    with open(os.path.join(data_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


class TokenShardDataset:
    """`{data_dir}/{split}_*.bin` 샤드를 memmap 으로 열어 (x, y) 배치를 샘플링한다."""

    def __init__(self, data_dir: str, split: str, seq_len: int, seed: int = 0):
        paths = sorted(glob.glob(os.path.join(data_dir, f"{split}_*.bin")))
        if not paths:
            raise FileNotFoundError(f"{data_dir} 에 {split}_*.bin 샤드가 없습니다. scripts/prepare_data.py 를 먼저 실행하세요.")
        shards = [(p, np.memmap(p, dtype=TOKEN_DTYPE, mode="r")) for p in paths]
        shards = [(p, s) for p, s in shards if len(s) > seq_len + 1]
        self.paths = [p for p, _ in shards]
        self.shards = [s for _, s in shards]
        if not self.shards:
            raise ValueError(f"seq_len={seq_len} 보다 긴 샤드가 없습니다.")
        self.seq_len = seq_len
        sizes = np.array([len(s) - seq_len - 1 for s in self.shards], dtype=np.float64)
        self.probs = sizes / sizes.sum()
        self.rng = np.random.default_rng(seed)
        self.num_tokens = int(sum(len(s) for s in self.shards))

    def get_batch(self, batch_size: int, device: torch.device | str = "cpu"):
        shard_ids = self.rng.choice(len(self.shards), size=batch_size, p=self.probs)
        rows = []
        for sid in shard_ids:
            shard = self.shards[sid]
            start = int(self.rng.integers(0, len(shard) - self.seq_len - 1))
            rows.append(np.asarray(shard[start:start + self.seq_len + 1], dtype=np.int64))
        buf = torch.from_numpy(np.stack(rows))
        x, y = buf[:, :-1], buf[:, 1:]
        if str(device).startswith("cuda"):
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y


def _doc_starts(shard: np.ndarray, bos_id: int, cache_path: str) -> np.ndarray:
    """샤드 안의 <bos> 위치(문서 시작) 목록.  큰 샤드는 블록 단위로 찾고 .npy 로 캐시한다."""
    if os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(cache_path[:-len(".docs.npy")]):
        return np.load(cache_path)
    block = 50_000_000
    parts = [np.flatnonzero(shard[i:i + block] == bos_id) + i for i in range(0, len(shard), block)]
    starts = np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, np.int64)
    try:
        np.save(cache_path, starts)
    except OSError:
        pass
    return starts


class MemoryTaskDataset(TokenShardDataset):
    """기억 과제 배치를 만든다.

    샘플 하나 = (기록 청크 n_write 개, 목표 입력 x, 목표 정답 y)
    * 무작위 위치가 속한 문서를 고르고, 문서 앞부분에서 청크 k 개(문맥)를 기억에 쓴다.
      k = min(n_write - min_distractor, (문서 길이 - min_target_len) // chunk_len).
    * 나머지 n_write - k 개 청크는 다른 위치의 방해 문서로 채우고, 문맥 청크 순서는 유지한 채 무작위로 끼워 넣는다.
    * 목표 구간은 문서의 k*chunk_len 지점부터 seq_len 토큰.  정답(목표 구간)은 기억에 쓰지 않으며,
      읽기 단계의 어텐션은 목표 구간만 본다 → 앞 내용은 기억에서만 꺼낼 수 있다.
    * 문서가 짧아 k=0 이면 일반 언어모델 구간 + 방해 청크만 쓴다.
    """

    def __init__(self, data_dir: str, split: str, seq_len: int, chunk_len: int, n_write: int,
                 min_distractor: int, min_target_len: int, bos_id: int = 2, seed: int = 0):
        super().__init__(data_dir, split, max(seq_len, chunk_len), seed=seed)
        assert 0 <= min_distractor <= n_write
        self.target_len, self.chunk_len, self.n_write = seq_len, chunk_len, n_write
        self.min_distractor, self.min_target_len = min_distractor, min_target_len
        self.doc_starts = [_doc_starts(s, bos_id, p + ".docs.npy") for s, p in zip(self.shards, self.paths)]

    def _random_window(self, length: int) -> tuple[int, int]:
        sid = int(self.rng.choice(len(self.shards), p=self.probs))
        start = int(self.rng.integers(0, len(self.shards[sid]) - length))
        return sid, start

    def _sample(self):
        T, C, N = self.target_len, self.chunk_len, self.n_write
        sid, pos = self._random_window(T + 1)
        shard, starts = self.shards[sid], self.doc_starts[sid]
        j = int(np.searchsorted(starts, pos, side="right")) - 1
        doc_start = int(starts[j]) if j >= 0 else 0
        doc_end = int(starts[j + 1]) if j + 1 < len(starts) else len(shard)
        k = max(0, min(N - self.min_distractor, (doc_end - doc_start - self.min_target_len) // C))
        tgt_start = doc_start + k * C
        if k == 0 or tgt_start + T + 1 > len(shard):
            k, tgt_start = 0, pos
        context = [shard[doc_start + i * C: doc_start + (i + 1) * C] for i in range(k)]
        distract, tries = [], 0
        while len(distract) < N - k:
            dsid, dpos = self._random_window(C)
            tries += 1
            if tries < 50 and dsid == sid and doc_start - C < dpos < max(doc_end, tgt_start + T):
                continue  # 같은 문서/목표 구간과 겹치는 방해 청크는 다시 뽑는다
            distract.append(self.shards[dsid][dpos:dpos + C])
        d_slots = set(self.rng.choice(N, size=N - k, replace=False).tolist()) if N - k > 0 else set()
        ci, di, chunks = iter(context), iter(distract), []
        for slot in range(N):
            chunks.append(next(di) if slot in d_slots else next(ci))
        target = np.asarray(shard[tgt_start:tgt_start + T + 1], dtype=np.int64)
        write = np.stack([np.asarray(c, dtype=np.int64) for c in chunks]) if N else np.zeros((0, C), np.int64)
        return write, target, k

    def get_memory_batch(self, batch_size: int, device: torch.device | str = "cpu"):
        """반환: write (B, n_write, chunk_len), x (B, T), y (B, T), n_context (B,)"""
        samples = [self._sample() for _ in range(batch_size)]
        write = torch.from_numpy(np.stack([s[0] for s in samples]))
        target = torch.from_numpy(np.stack([s[1] for s in samples]))
        n_ctx = torch.tensor([s[2] for s in samples])
        x, y = target[:, :-1], target[:, 1:]
        to = (lambda t: t.pin_memory().to(device, non_blocking=True)) if str(device).startswith("cuda") \
            else (lambda t: t.to(device))
        return to(write), to(x), to(y), n_ctx
