"""Gemeinsame Test-Bausteine: ein winziges GPTModel, das auf der CPU schnell ist,
das selbst geschriebene Mini-Buch aus dem Paket und eine lokale Umgebung."""

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from infm_sota2.data import MINI_BOOK, write_mini_book
from infm_sota2.env import Environment
from infm_sota2.model import GPTModel

__all__ = [
    "MINI_BOOK",
    "TINY_CONFIG",
    "fake_datasets",
    "installed",
    "local_env",
    "pattern_loader",
    "tiny_model",
    "write_mini_book",
]

TINY_CONFIG = {
    "vocab_size": 20,
    "context_length": 8,
    "emb_dim": 16,
    "n_heads": 2,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


def tiny_model(seed: int, **overrides: int | float | bool) -> GPTModel:
    torch.manual_seed(seed)
    return GPTModel({**TINY_CONFIG, **overrides})


def pattern_loader(n_windows: int, batch_size: int) -> DataLoader:
    """Fenster aus der Folge 0, 1, ..., 9, 0, 1, ...: das nächste Token ist immer +1."""
    seq_len = TINY_CONFIG["context_length"]
    tokens = torch.arange(n_windows * seq_len + 1) % 10
    inputs = tokens[:-1].view(n_windows, seq_len)
    targets = tokens[1:].view(n_windows, seq_len)
    return DataLoader(TensorDataset(inputs, targets), batch_size=batch_size)


def local_env(base_dir: Path) -> Environment:
    """Auf der CPU, ohne W&B, alle Ordner unter ``base_dir``."""
    return Environment(
        base_dir=base_dir,
        device=torch.device("cpu"),
        wandb_mode="disabled",
        data_dir=base_dir / "data",
        rank=0,
        world_size=1,
    )


class FakeDataset:
    """Das Nötigste von ``datasets.Dataset``: Spalten, Länge und blockweises Lesen."""

    def __init__(self, columns: dict[str, list[Any]]) -> None:
        self.columns = columns
        self.column_names = list(columns)

    def __len__(self) -> int:
        return len(next(iter(self.columns.values())))

    def __getitem__(self, column: str) -> list[Any]:
        return self.columns[column]

    def iter(self, batch_size: int) -> Iterator[dict[str, list[Any]]]:
        for start in range(0, len(self), batch_size):
            yield {
                name: values[start : start + batch_size]
                for name, values in self.columns.items()
            }


class FakeDatasetsModule(ModuleType):
    """Ersatz für das Paket ``datasets``: ``load_dataset`` liefert je Split die
    Zeilen aus ``splits`` in der Spalte ``column`` und merkt sich seine Argumente
    in ``calls``. Einen unbekannten Split meldet es wie ``datasets`` mit
    ``ValueError``; ``"train[:10]"`` zählt als ``"train"``."""

    def __init__(self, splits: dict[str, list[Any]], column: str) -> None:
        super().__init__("datasets")
        self.splits = splits
        self.column = column
        self.calls: list[tuple[str, str | None, str]] = []

    def load_dataset(self, path: str, name: str | None, split: str) -> FakeDataset:
        self.calls.append((path, name, split))
        base = split.split("[")[0]
        if base not in self.splits:
            raise ValueError(f'Unknown split "{base}"')
        return FakeDataset({self.column: self.splits[base]})


def fake_datasets(
    train: list[Any], column: str = "text", test: list[Any] | None = None
) -> FakeDatasetsModule:
    splits = {"train": train} if test is None else {"train": train, "test": test}
    return FakeDatasetsModule(splits, column)


@contextmanager
def installed(module: ModuleType | None) -> Iterator[None]:
    """Setzt nur ``sys.modules["datasets"]`` und stellt danach den alten Stand her.

    Anders als ``mock.patch.dict(sys.modules)`` bleiben Module, die torch während
    eines Laufs nachlädt, erhalten; ein zweiter Import würde torch abbrechen.
    ``None`` steht für ein fehlendes Paket.
    """
    missing = object()
    previous = sys.modules.get("datasets", missing)
    sys.modules["datasets"] = module  # type: ignore[assignment]
    try:
        yield
    finally:
        if previous is missing:
            del sys.modules["datasets"]
        else:
            sys.modules["datasets"] = previous  # type: ignore[assignment]
