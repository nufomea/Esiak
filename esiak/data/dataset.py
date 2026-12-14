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
        self.shards = [np.memmap(p, dtype=TOKEN_DTYPE, mode="r") for p in paths]
        self.shards = [s for s in self.shards if len(s) > seq_len + 1]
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
