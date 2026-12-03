"""Instruction-Tuning mit SmolTalk: Nachrichten lesen, Prompt maskieren und
dynamisch padden.

Die Daten liegen als Parquet von HuggingFaceTB/smoltalk vor, mit einer Spalte
``messages`` aus ``{role, content}``. Für den Smoke-Lauf schreibt
``write_mini_smoltalk`` dieselbe Struktur als JSONL. Statt lokaler Dateien geht
auch ein Datensatz direkt vom Hugging Face Hub (``InstructSplits.from_huggingface``).
Alle Wege teilen sich Formatierung, Maske und Collate; nur der Leser
unterscheidet sich.
"""

import importlib
import json
import os
import random
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from infm_sota2.data import datasets_module

Split = Literal["train", "val", "test"]
IGNORE_INDEX = -100
MINI_SMOLTALK = {"file": "mini-smoltalk.jsonl"}
# Höchstens so viele verschiedene Batchlängen. Jede Länge kompiliert torch.compile
# einmal statisch; 8 ist das Default-Limit, danach liefe das Modell ohne compile.
PAD_LENGTHS = 8
# Worker-Prozesse für den Train-Loader: Das Padding in collate_instruct läuft in
# Python und soll die GPU nicht warten lassen.
LOADER_WORKERS = 2
# Für die Kopierprüfung im Report reichen einige Beispiele; sonst würde die
# Suche im gesamten Trainingsmix bei SmolTalk sehr langsam.
_REFERENCE_CONVERSATIONS = 200


@dataclass(frozen=True)
class Message:
    role: str
    content: str


Conversation = list[Message]


@dataclass(frozen=True)
class EncodedExample:
    input_ids: tuple[int, ...]
    # True an einer Stelle heißt: Dieses Token ist ein Trainingsziel.
    train_mask: tuple[bool, ...]


def check_source(path: Path) -> tuple[int, int]:
    """Prüft Pfad, Shards und PyArrow, bevor ein Job die GPUs belegt.

    Gibt die Zahl der Trainings- und Testdateien zurück. Parquet-Dateien laden
    das Modul nur, wenn es sie wirklich gibt; JSONL braucht kein PyArrow.
    """
    train_files, test_files = _split_files(path)
    files = [*train_files, *test_files]
    if any(file.suffix.lower() == ".parquet" for file in files):
        _parquet_module()
    return len(train_files), len(test_files)


def format_conversation(
    messages: Conversation, tokenizer: tiktoken.Encoding
) -> tuple[list[int], list[bool]]:
    """Baut Token und Maske: nur Antworten und ihre EOS-Tokens werden trainiert."""
    input_ids: list[int] = []
    train_mask: list[bool] = []

    def append(text: str, train: bool) -> None:
        # Auch Text, der wie ein GPT-2-Sondertoken aussieht, bleibt normaler Text.
        ids = tokenizer.encode(text, disallowed_special=())
        input_ids.extend(ids)
        train_mask.extend([train] * len(ids))

    for message in messages:
        append(f"### {message.role.capitalize()}:\n", False)
        append(message.content, message.role == "assistant")
        if message.role == "assistant":
            input_ids.append(tokenizer.eot_token)
            train_mask.append(True)
        append("\n\n", False)
    return input_ids, train_mask


def pad_lengths(seq_len: int) -> tuple[int, ...]:
    """Erlaubte Batchlängen: ``PAD_LENGTHS`` gleich große Stufen bis ``seq_len``."""
    step = -(-seq_len // PAD_LENGTHS)  # aufgerundet
    return tuple(sorted({min(i * step, seq_len) for i in range(1, PAD_LENGTHS + 1)}))


def collate_instruct(
    batch: list[EncodedExample],
    pad_token_id: int,
    ignore_index: int = IGNORE_INDEX,
    lengths: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad auf die längste Sequenz im Batch und maskiere Prompt und Padding.

    Mit ``lengths`` geht es auf die nächste erlaubte Länge darüber. So gibt es nur
    wenige Formen, und ``torch.compile`` muss nicht bei jeder Länge neu ran.
    """
    longest = max(len(item.input_ids) for item in batch)
    if lengths is not None:
        longest = next(length for length in lengths if length >= longest)
    batch_max_length = longest + 1
    inputs_lst: list[torch.Tensor] = []
    targets_lst: list[torch.Tensor] = []
    for item in batch:
        padded = [*item.input_ids, pad_token_id]
        padded += [pad_token_id] * (batch_max_length - len(padded))
        inputs = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)

        # Ziel i sagt Token i+1 voraus. Das letzte Ziel ist der Pad-Sentinel.
        target_mask = [False] * (batch_max_length - 1)
        target_mask[: len(item.input_ids)] = [*item.train_mask[1:], False]
        targets[~torch.tensor(target_mask, dtype=torch.bool)] = ignore_index
        inputs_lst.append(inputs)
        targets_lst.append(targets)
    return torch.stack(inputs_lst), torch.stack(targets_lst)


class InstructDataset(Dataset):
    """Tokenisierte Gespräche; Beispiele ohne trainierbares Ziel fallen weg."""

    def __init__(
        self,
        conversations: list[Conversation],
        tokenizer: tiktoken.Encoding,
        seq_len: int,
    ) -> None:
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.examples: list[EncodedExample] = []
        for conversation in conversations:
            input_ids, train_mask = format_conversation(conversation, tokenizer)
            input_ids = input_ids[:seq_len]
            train_mask = train_mask[:seq_len]
            # Das erste Token kann nie Ziel sein, deshalb mask[1:].
            if not any(train_mask[1:]):
                continue
            self.examples.append(EncodedExample(tuple(input_ids), tuple(train_mask)))
        if not self.examples:
            raise ValueError(
                "No conversation has a trainable assistant token within seq_len"
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> EncodedExample:
        return self.examples[index]


@dataclass(frozen=True)
class InstructSplits:
    train: str
    val: str
    test: str
    datasets: dict[Split, InstructDataset]
    tokenizer: tiktoken.Encoding

    @classmethod
    def from_path(
        cls,
        path: Path,
        *,
        train_ratio: float,
        val_ratio: float,
        seq_len: int,
        seed: int,
        max_examples: int | None = None,
    ) -> "InstructSplits":
        """Liest eine Datei oder einen Ordner mit ``train-*``/``test-*``-Shards.

        Gibt es Test-Shards, bleiben sie der Testteil; der Rest wird in Training
        und Validierung geteilt. Ohne Test-Shards entstehen alle drei Teile aus
        den gelesenen Beispielen.
        """
        train_files, test_files = _split_files(path)
        train_pool = _read_files(train_files, max_examples)
        test = _read_files(test_files, max_examples) if test_files else None
        return cls.from_conversations(
            train_pool, test, train_ratio, val_ratio, seq_len, seed
        )

    @classmethod
    def from_huggingface(
        cls,
        path: str,
        name: str | None,
        split: str,
        column: str,
        *,
        train_ratio: float,
        val_ratio: float,
        seq_len: int,
        seed: int,
        max_examples: int | None = None,
    ) -> "InstructSplits":
        """Gespräche direkt vom Hugging Face Hub, etwa ``HuggingFaceTB/smoltalk``
        mit ``name="all"`` und ``column="messages"``.

        ``datasets.load_dataset`` lädt ``split`` oder nimmt ihn aus dem Cache. Hat
        der Datensatz einen Split ``test``, bleibt er der Testteil, wie die
        ``test-*``-Shards bei ``from_path``. ``max_examples`` gilt je Split.
        """
        module = datasets_module()
        source = module.load_dataset(path, name, split=split)
        train_pool = _hub_conversations(source, column, max_examples, path)
        try:
            test_source = module.load_dataset(path, name, split="test")
        except ValueError:  # datasets meldet einen fehlenden Split so
            test = None
        else:
            test = _hub_conversations(test_source, column, max_examples, path)
        return cls.from_conversations(
            train_pool, test, train_ratio, val_ratio, seq_len, seed
        )

    @classmethod
    def from_conversations(
        cls,
        train_pool: list[Conversation],
        test: list[Conversation] | None,
        train_ratio: float,
        val_ratio: float,
        seq_len: int,
        seed: int,
    ) -> "InstructSplits":
        """Teilt ``train_pool`` in Training und Validierung, ohne ``test`` auch
        den Testteil davon ab, und tokenisiert alle drei Teile."""
        if test is None:
            train, val, test = _split_three(train_pool, train_ratio, val_ratio, seed)
        else:
            train, val = _split_train_val(train_pool, train_ratio, val_ratio, seed)

        tokenizer = tiktoken.get_encoding("gpt2")
        datasets: dict[Split, InstructDataset] = {
            "train": InstructDataset(train, tokenizer, seq_len),
            "val": InstructDataset(val, tokenizer, seq_len),
            "test": InstructDataset(test, tokenizer, seq_len),
        }
        return cls(
            train=_reference_text(train),
            val=_reference_text(val),
            test=_reference_text(test),
            datasets=datasets,
            tokenizer=tokenizer,
        )

    def collate(self) -> partial[tuple[torch.Tensor, torch.Tensor]]:
        """``collate_instruct`` mit EOS als Padding und festen Längenstufen."""
        seq_len = self.datasets["train"].seq_len
        return partial(
            collate_instruct,
            pad_token_id=self.tokenizer.eot_token,
            lengths=pad_lengths(seq_len),
        )

    def train_loader(
        self, batch_size: int, seed: int, rank: int, world_size: int
    ) -> DataLoader:
        """Train-Loader für Rang ``rank`` von ``world_size``, wie bei TextSplits,
        mit ``LOADER_WORKERS`` Worker-Prozessen."""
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
            collate_fn=self.collate(),
            num_workers=LOADER_WORKERS,
            persistent_workers=True,
            pin_memory=torch.cuda.is_available(),
        )

    def loader(self, split: Literal["val", "test"], batch_size: int) -> DataLoader:
        return DataLoader(
            self.datasets[split],
            batch_size=batch_size,
            collate_fn=self.collate(),
        )


def write_mini_smoltalk(directory: Path) -> str:
    """Schreibt ein kleines JSONL im SmolTalk-Schema für den Smoke-Lauf."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MINI_SMOLTALK["file"]
    # Unter torchrun schreiben mehrere Ränge dieselbe Datei; replace ist atomar.
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file:
            for number in range(30):
                record = {
                    "messages": [
                        {"role": "user", "content": f"Hi {number}"},
                        {"role": "assistant", "content": f"Hello {number}!"},
                    ],
                    "source": "mini",
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path.name


def _split_files(path: Path) -> tuple[list[Path], list[Path]]:
    """Findet Trainings- und Testdateien; ein einzelner Pfad ist nur Training."""
    if path.is_file():
        return [path], []
    if not path.is_dir():
        raise FileNotFoundError(f"{path} is not a file or directory")

    train_files = _matching_files(path, "train")
    test_files = _matching_files(path, "test")
    if train_files:
        return train_files, test_files
    if test_files:
        raise FileNotFoundError(f"No train-* files in {path}")
    all_files = sorted([*path.glob("*.parquet"), *path.glob("*.jsonl")])
    if not all_files:
        raise FileNotFoundError(f"No .parquet or .jsonl files in {path}")
    return all_files, []


def _matching_files(directory: Path, prefix: str) -> list[Path]:
    return sorted(
        [
            *directory.glob(f"{prefix}-*.parquet"),
            *directory.glob(f"{prefix}-*.jsonl"),
        ]
    )


def _read_files(files: list[Path], max_examples: int | None) -> list[Conversation]:
    conversations: list[Conversation] = []
    for path in files:
        remaining = None if max_examples is None else max_examples - len(conversations)
        if remaining is not None and remaining <= 0:
            break
        conversations.extend(_read_file(path, remaining))
    if not conversations:
        raise ValueError("No conversations with an assistant message found")
    return conversations


def _read_file(path: Path, max_examples: int | None) -> list[Conversation]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return _read_jsonl(path, max_examples)
    if suffix == ".parquet":
        return _read_parquet(path, max_examples)
    raise ValueError(f"{path}: expected .jsonl or .parquet, got {suffix!r}")


def _read_jsonl(path: Path, max_examples: int | None) -> list[Conversation]:
    conversations: list[Conversation] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            conversation = _conversation_from_record(record, f"{path}:{line_number}")
            if conversation is not None:
                conversations.append(conversation)
            if max_examples is not None and len(conversations) >= max_examples:
                break
    return conversations


def _parquet_module() -> ModuleType:
    try:
        # Lazy über importlib, damit pyarrow keine feste Abhängigkeit wird.
        return importlib.import_module("pyarrow.parquet")
    except ModuleNotFoundError as error:
        if not (error.name or "").startswith("pyarrow"):
            raise
        raise RuntimeError(
            "Parquet input requires PyArrow. On the cluster run "
            "`uv pip install --python .venv/bin/python pyarrow` on the login "
            "node, or locally `uv run --with pyarrow ...`."
        ) from error


def _read_parquet(path: Path, max_examples: int | None) -> list[Conversation]:
    parquet = _parquet_module()

    conversations: list[Conversation] = []
    with parquet.ParquetFile(path) as source:
        if "messages" not in source.schema_arrow.names:
            raise ValueError(f"{path} has no 'messages' column")
        row = 0
        for batch in source.iter_batches(columns=["messages"]):
            for value in batch.column(0).to_pylist():
                row += 1
                conversation = _conversation_from_messages(value, f"{path}:{row}")
                if conversation is not None:
                    conversations.append(conversation)
                if max_examples is not None and len(conversations) >= max_examples:
                    return conversations
    return conversations


def _hub_conversations(
    dataset: Any, column: str, max_examples: int | None, where: str
) -> list[Conversation]:
    """Gespräche aus der Spalte ``column`` eines ``datasets.Dataset``.

    Liest blockweise und hört bei ``max_examples`` auf, damit nicht die ganze
    Spalte als Python-Objekte im Speicher landet.
    """
    if column not in dataset.column_names:
        raise ValueError(
            f"{where} has no column {column!r}, "
            f"columns: {', '.join(dataset.column_names)}"
        )
    conversations: list[Conversation] = []
    row = 0
    for batch in dataset.iter(batch_size=1000):
        for value in batch[column]:
            row += 1
            conversation = _conversation_from_messages(value, f"{where}:{row}")
            if conversation is not None:
                conversations.append(conversation)
            if max_examples is not None and len(conversations) >= max_examples:
                return conversations
    return conversations


def _conversation_from_record(record: object, where: str) -> Conversation | None:
    if not isinstance(record, dict) or "messages" not in record:
        raise ValueError(f"{where}: expected an object with 'messages'")
    return _conversation_from_messages(record["messages"], where)


def _conversation_from_messages(value: object, where: str) -> Conversation | None:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where}: 'messages' must be a non-empty list")
    messages: Conversation = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError(f"{where}: every message must be an object")
        role = item.get("role")
        content = item.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError(f"{where}: message needs string role and content")
        messages.append(Message(role.lower(), content))
    if not any(m.role == "assistant" and m.content.strip() for m in messages):
        return None
    return messages


def _split_three(
    conversations: list[Conversation], train_ratio: float, val_ratio: float, seed: int
) -> tuple[list[Conversation], list[Conversation], list[Conversation]]:
    if train_ratio <= 0 or val_ratio <= 0:
        raise ValueError("train_ratio and val_ratio must be positive")
    if train_ratio + val_ratio >= 1:
        raise ValueError(
            f"train_ratio + val_ratio = {train_ratio + val_ratio} leaves no test part"
        )
    shuffled = list(conversations)
    random.Random(seed).shuffle(shuffled)
    first = int(len(shuffled) * train_ratio)
    second = int(len(shuffled) * (train_ratio + val_ratio))
    if not 0 < first < second < len(shuffled):
        raise ValueError("Too few conversations to split into three non-empty parts")
    return shuffled[:first], shuffled[first:second], shuffled[second:]


def _split_train_val(
    conversations: list[Conversation], train_ratio: float, val_ratio: float, seed: int
) -> tuple[list[Conversation], list[Conversation]]:
    if train_ratio <= 0 or val_ratio <= 0:
        raise ValueError("train_ratio and val_ratio must be positive")
    val_fraction = val_ratio / (train_ratio + val_ratio)
    shuffled = list(conversations)
    random.Random(seed).shuffle(shuffled)
    val_count = int(len(shuffled) * val_fraction)
    if not 0 < val_count < len(shuffled):
        raise ValueError("Too few conversations to split into train and val")
    return shuffled[val_count:], shuffled[:val_count]


def _reference_text(conversations: list[Conversation]) -> str:
    texts = [
        "\n\n".join(
            f"### {message.role.capitalize()}:\n{message.content}"
            for message in conversation
        )
        for conversation in conversations[:_REFERENCE_CONVERSATIONS]
    ]
    return "\n\n".join(texts)
