"""Buchtext bereinigen, in Training, Validierung und Test teilen und Loader bauen."""

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Literal

import tiktoken
import torch
from torch.utils.data import DataLoader, DistributedSampler

from infm_sota2.data.cleaning import CleaningStats, clean_book_text, split_text
from infm_sota2.data.dataset import BPEDataset

Split = Literal["train", "val", "test"]


def _read_corpus(path: Path) -> str:
    if path.suffix.lower() != ".parquet":
        return path.read_text(encoding="utf-8")

    shards = [path] if path.is_file() else sorted(path.parent.glob(path.name))
    shards = [shard for shard in shards if shard.is_file()]
    if not shards:
        raise FileNotFoundError(f"No Parquet files match {path}")

    try:
        import pyarrow.parquet as parquet
    except ModuleNotFoundError as error:
        if error.name != "pyarrow":
            raise
        raise RuntimeError(
            "Parquet input requires PyArrow in the training environment"
        ) from error

    with StringIO() as text:
        for shard in shards:
            with parquet.ParquetFile(shard) as source:
                if "text" not in source.schema_arrow.names:
                    raise ValueError(f"{shard} has no 'text' column")
                row = 0
                for batch in source.iter_batches(columns=["text"]):
                    for value in batch.column(0).to_pylist():
                        row += 1
                        if not isinstance(value, str):
                            raise ValueError(f"{shard}: expected text at row {row}")
                        text.write(value.rstrip("\n") + "\n")
        return text.getvalue().replace("\r\n", "\n").replace("\r", "\n")


@dataclass(frozen=True)
class TextSplits:
    train: str
    val: str
    test: str
    stats: CleaningStats
    raw_chars: int
    cleaned_chars: int
    max_chars: dict[str, int] | None
    seq_len: int
    datasets: dict[Split, BPEDataset]

    @classmethod
    def from_book(
        cls,
        data_dir: Path,
        file: str,
        start_line: str | None,
        end_line: str | None,
        book_title: str | None,
        train_ratio: float,
        val_ratio: float,
        max_chars: dict[str, int] | None,
        seq_len: int,
    ) -> "TextSplits":
        """Read UTF-8 text or Parquet text shards and split at paragraph boundaries."""
        raw_text = _read_corpus(data_dir / file)
        text, stats = clean_book_text(
            raw_text, start_line=start_line, end_line=end_line, book_title=book_title
        )
        train, val, test = split_text(text, train_ratio, val_ratio)
        if max_chars is not None:
            train = train[: max_chars["train"]]
            val = val[: max_chars["val"]]
            test = test[: max_chars["test"]]
        datasets: dict[Split, BPEDataset] = {
            "train": BPEDataset(train, seq_len=seq_len, stride=seq_len),
            "val": BPEDataset(val, seq_len=seq_len, stride=seq_len),
            "test": BPEDataset(test, seq_len=seq_len, stride=seq_len),
        }
        return cls(
            train=train,
            val=val,
            test=test,
            stats=stats,
            raw_chars=len(raw_text),
            cleaned_chars=len(text),
            max_chars=max_chars,
            seq_len=seq_len,
            datasets=datasets,
        )

    @property
    def tokenizer(self) -> tiktoken.Encoding:
        return self.datasets["train"].tokenizer

    def train_loader(self, batch_size: int, seed: int) -> DataLoader:
        """Gemischt mit festem Seed, jeder Lauf sieht dieselbe Reihenfolge."""
        return DataLoader(
            self.datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(seed),
        )

    def distributed_train_loader(
        self, batch_size: int, seed: int, rank: int, world_size: int
    ) -> DataLoader:
        """Train-Loader für Rang ``rank`` von ``world_size``, ``batch_size`` Fenster
        pro Prozess. Braucht keine Prozessgruppe.

        Der Sampler mischt alle Fenster mit ``seed + epoch`` und gibt Rang r die
        Fenster r, r + p, r + 2p usw. Bei gleicher Gesamt-Batchgröße B enthält
        Schritt k deshalb bei jeder Zahl p der Prozesse die Fenster k·B bis
        (k+1)·B − 1 der gemischten Reihenfolge. Vor jeder Epoche muss
        ``sampler.set_epoch(epoch)`` laufen, sonst bleibt die Reihenfolge gleich.
        """
        sampler = DistributedSampler(
            self.datasets["train"],
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            drop_last=True,
        )
        return DataLoader(
            self.datasets["train"],
            batch_size=batch_size,
            sampler=sampler,
            drop_last=True,
        )

    def loader(self, split: Literal["val", "test"], batch_size: int) -> DataLoader:
        return DataLoader(self.datasets[split], batch_size=batch_size)

    def summary(self) -> str:
        """Was die Bereinigung geändert hat."""
        stats = self.stats
        lines = [
            f"Zeichen roh: {self.raw_chars:,}, bereinigt: {self.cleaned_chars:,}",
            f"Zeilen im Erzählteil:          {stats.narrative_lines:,}",
            f"Kopfzeilen entfernt:           {stats.headers_removed:,}",
            f"Seitenwechsel zusammengefügt:  {stats.page_breaks_joined:,}",
            f"Seitenwechsel als Absatz:      {stats.page_breaks_paragraph:,}",
            f"Silbentrennungen aufgelöst:    {stats.hyphens_joined:,}",
            f"Bindestriche behalten:         {stats.hyphens_kept:,}",
            f"Absätze:                       {stats.paragraphs:,}",
            "",
            "Entfernte Kopfzeilen nach Titel:",
        ]
        by_count = sorted(stats.header_titles.items(), key=lambda item: -item[1])
        lines += [f"  {count:4d}  {title}" for title, count in by_count]
        return "\n".join(lines)

    def split_summary(self, batch_size: int) -> str:
        """Tokens und Fenster pro Teil, dazu die Schritte pro Epoche."""
        lines = []
        if self.max_chars is not None:
            lines.append(f"SMOKE_TEST: Texte gekürzt auf {self.max_chars}")
        for split, dataset in self.datasets.items():
            lines.append(
                f"{split:5s}: {len(dataset.tokens):>9,} Tokens, "
                f"{len(dataset):>6,} Fenster à {self.seq_len}"
            )
        lines.append(
            f"Schritte pro Epoche: {len(self.train_loader(batch_size, seed=0))}"
        )
        return "\n".join(lines)
