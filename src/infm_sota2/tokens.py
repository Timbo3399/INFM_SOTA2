"""Parquet einmal tokenisieren und gemischte Fenster ohne Kopie des Korpus lesen."""

import argparse
import glob
import mmap
import os
import warnings
from array import array
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import tiktoken
import torch
from torch import Tensor

EOT = 50256


def tokenize_parquet(source: Path, target: Path) -> int:
    import pyarrow.parquet as pq

    encoder = tiktoken.get_encoding("gpt2")
    tmp = target.with_name(target.name + ".tmp")
    count = 0
    with tmp.open("wb") as file:
        for batch in pq.ParquetFile(source).iter_batches(
            batch_size=256, columns=["text"], use_threads=False
        ):
            texts = [s for s in batch.column(0).to_pylist() if s is not None]
            buf = array("H")
            for ids in encoder.encode_ordinary_batch(texts, num_threads=1):
                buf.extend(ids)
                buf.append(EOT)
            buf.tofile(file)
            count += len(buf)
    os.replace(tmp, target)
    return count


def _prepare(source: Path, target: Path) -> None:
    if target.exists():
        print(f"{target.name} schon vorhanden", flush=True)
        return
    count = tokenize_parquet(source, target)
    print(f"{target.name} geschrieben, {count} Tokens", flush=True)


def prepare_tokens(train: list[Path], val: Path, out: Path, workers: int) -> None:
    if any(p.resolve() == val.resolve() for p in train):
        raise ValueError("val file also present in training data")
    targets = [out / (p.stem + ".bin") for p in train] + [out / "val.bin"]
    if len(set(targets)) != len(targets):
        raise ValueError("duplicate output name or reserved val.bin")
    out.mkdir(parents=True, exist_ok=True)
    sources = [*train, val]
    if workers == 1:
        for src, target in zip(sources, targets, strict=True):
            _prepare(src, target)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_prepare, sources, targets))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, nargs="+")
    parser.add_argument("--val", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args(argv)
    files: list[Path] = []
    for pattern in args.train:
        matches = sorted(map(Path, glob.glob(pattern)))
        if not matches:
            parser.error(f"No files match {pattern}")
        files.extend(matches)
    workers = args.workers
    if workers is None:
        affinity = getattr(os, "sched_getaffinity", None)
        workers = len(affinity(0)) if affinity else min(os.cpu_count() or 1, 61)
    if workers < 1:
        parser.error("--workers must be positive")
    prepare_tokens(files, args.val, args.out, workers)


class TokenWindows:
    def __init__(self, files: list[Path], seq_len: int):
        self.seq_len = seq_len
        self.ends: list[int] = []
        self.buffers: list[Tensor] = []
        for path in files:
            size = path.stat().st_size
            if size % 2:
                raise ValueError(f"Incomplete uint16 in {path}")
            if size // 2 <= seq_len:
                continue
            with path.open("rb") as file:
                buf = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="The given buffer is not writable"
                )
                data = torch.frombuffer(buf, dtype=torch.uint16)
            self.buffers.append(data)
            self.ends.append(len(self) + (data.numel() - 1) // seq_len)

    def __len__(self) -> int:
        return self.ends[-1] if self.ends else 0

    def batch(self, indices: Tensor) -> tuple[Tensor, Tensor]:
        rows = []
        for index in indices.tolist():
            i = bisect_right(self.ends, index)
            start = (index - (self.ends[i - 1] if i else 0)) * self.seq_len
            rows.append(self.buffers[i][start : start + self.seq_len + 1])
        batch = torch.stack(rows).long()
        return batch[:, :-1], batch[:, 1:]


def window_order(n: int, seed: int) -> Tensor:
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed))


def local_indices(
    order: Tensor, seen: int, batch_size: int, rank: int, world_size: int
) -> Tensor:
    local = batch_size // world_size
    start = seen + rank * local
    return order[start : start + local]
