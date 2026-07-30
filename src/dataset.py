import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

IGNORE_U16 = 0xFFFF
IGNORE_U8 = 0xFF
IGNORE_INDEX = -100


class TagDataset(Dataset):
    def __init__(self, processed_dir, split):
        d = Path(processed_dir)
        self.meta = json.loads((d / f"{split}.meta.json").read_text())
        self.ids = np.memmap(d / f"{split}.input_ids.bin", dtype=np.uint16, mode="r")
        self.tags = np.memmap(d / f"{split}.tags.bin", dtype=np.uint16, mode="r")
        self.detect = np.memmap(d / f"{split}.detect.bin", dtype=np.uint8, mode="r")
        self.offsets = np.fromfile(d / f"{split}.offsets.bin", dtype=np.uint64)

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return {
            "input_ids": np.asarray(self.ids[a:b], dtype=np.int64),
            "tags": np.asarray(self.tags[a:b], dtype=np.int64),
            "detect": np.asarray(self.detect[a:b], dtype=np.int64),
        }


def collate(batch, pad_id=0):
    length = max(len(x["input_ids"]) for x in batch)
    n = len(batch)
    input_ids = np.full((n, length), pad_id, dtype=np.int64)
    attention = np.zeros((n, length), dtype=np.int64)
    tags = np.full((n, length), IGNORE_INDEX, dtype=np.int64)
    detect = np.full((n, length), IGNORE_INDEX, dtype=np.int64)

    for i, item in enumerate(batch):
        m = len(item["input_ids"])
        input_ids[i, :m] = item["input_ids"]
        attention[i, :m] = 1
        t = item["tags"]
        d = item["detect"]
        tags[i, :m] = np.where(t == IGNORE_U16, IGNORE_INDEX, t)
        detect[i, :m] = np.where(d == IGNORE_U8, IGNORE_INDEX, d)

    return {
        "input_ids": torch.from_numpy(input_ids),
        "attention_mask": torch.from_numpy(attention),
        "tags": torch.from_numpy(tags),
        "detect": torch.from_numpy(detect),
    }


class LengthBucketSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, batch_size, shuffle=True, pool_factor=64, seed=0):
        self.lengths = np.diff(dataset.offsets).astype(np.int64)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.pool = batch_size * pool_factor
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.lengths)
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(n) if self.shuffle else np.arange(n)
        batches = []
        for start in range(0, n, self.pool):
            chunk = order[start:start + self.pool]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            for j in range(0, len(chunk), self.batch_size):
                batches.append(chunk[j:j + self.batch_size].tolist())
        if self.shuffle:
            rng.shuffle(batches)
        return iter(batches)
