import importlib
import importlib.util
import json
import tempfile
from pathlib import Path
from types import ModuleType
from unittest import TestCase, skipUnless

import tiktoken
import torch

from infm_sota2.instruct import (
    IGNORE_INDEX,
    LOADER_WORKERS,
    EncodedExample,
    InstructDataset,
    InstructSplits,
    Message,
    check_source,
    collate_instruct,
    format_conversation,
    pad_lengths,
    write_mini_smoltalk,
)
from tests import helpers

TOKENIZER = tiktoken.get_encoding("gpt2")


def record(user: str, assistant: str) -> dict[str, object]:
    return {
        "messages": [
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "source": "test",
    }


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
        encoding="utf-8",
    )


def find_subsequence(sequence: list[int], part: list[int]) -> int:
    for start in range(len(sequence) - len(part) + 1):
        if sequence[start : start + len(part)] == part:
            return start
    raise AssertionError(f"{part} not found in {sequence}")


class CheckSourceTest(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_counts_train_and_test_shards(self):
        write_jsonl(self.base / "train-00000-of-00001.jsonl", [record("Hi", "Hello!")])
        write_jsonl(self.base / "test-00000-of-00001.jsonl", [record("Bye", "Bye!")])

        counts = check_source(self.base)

        self.assertEqual(counts, (1, 1))

    def test_missing_path_names_the_path(self):
        missing = self.base / "fehlt"

        with self.assertRaisesRegex(FileNotFoundError, "fehlt"):
            check_source(missing)


@skipUnless(importlib.util.find_spec("pyarrow"), "pyarrow ist nicht installiert")
class ParquetTest(TestCase):
    def test_reads_messages_column(self):
        pa = importlib.import_module("pyarrow")
        parquet = importlib.import_module("pyarrow.parquet")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train-00000-of-00001.parquet"
            table = pa.table(
                {
                    "messages": [
                        [
                            {"role": "user", "content": f"Hi {number}"},
                            {"role": "assistant", "content": f"Hello {number}!"},
                        ]
                        for number in range(10)
                    ],
                    "source": ["test"] * 10,
                }
            )
            parquet.write_table(table, path)

            data = InstructSplits.from_path(
                path, train_ratio=0.8, val_ratio=0.1, seq_len=32, seed=7
            )

        self.assertEqual(
            sum(len(dataset) for dataset in data.datasets.values()),
            10,
        )
        self.assertTrue(all(dataset.examples for dataset in data.datasets.values()))


class FormatConversationTest(TestCase):
    def test_only_assistant_content_and_eos_are_trained(self):
        messages = [
            Message("system", "Be brief."),
            Message("user", "Say hello."),
            Message("assistant", "Hello there!"),
            Message("user", "Again."),
            Message("assistant", "Hello again!"),
        ]

        input_ids, train_mask = format_conversation(messages, TOKENIZER)

        self.assertEqual(len(input_ids), len(train_mask))
        for content in ("Hello there!", "Hello again!"):
            start = find_subsequence(input_ids, TOKENIZER.encode(content))
            end = start + len(TOKENIZER.encode(content))
            self.assertTrue(all(train_mask[start:end]))
            self.assertTrue(train_mask[end])  # EOS nach der Antwort
        for marker in ("### System:\n", "### User:\n", "### Assistant:\n"):
            start = find_subsequence(input_ids, TOKENIZER.encode(marker))
            end = start + len(TOKENIZER.encode(marker))
            self.assertFalse(any(train_mask[start:end]))

    def test_prompt_tokens_before_first_answer_are_masked(self):
        messages = [Message("user", "Question"), Message("assistant", "Answer")]

        input_ids, train_mask = format_conversation(messages, TOKENIZER)
        answer_start = find_subsequence(input_ids, TOKENIZER.encode("Answer"))

        self.assertFalse(any(train_mask[:answer_start]))

    def test_special_token_text_is_treated_as_normal_text(self):
        messages = [
            Message("user", "What is <|endoftext|>?"),
            Message("assistant", "A marker."),
        ]

        input_ids, train_mask = format_conversation(messages, TOKENIZER)

        self.assertEqual(len(input_ids), len(train_mask))
        self.assertTrue(any(train_mask))


class CollateTest(TestCase):
    def test_dynamic_padding_shifts_targets_and_masks_them(self):
        batch = [
            EncodedExample((1, 2, 3, 4), (False, True, True, True)),
            EncodedExample((5, 6), (False, True)),
        ]

        inputs, targets = collate_instruct(batch, pad_token_id=0)

        self.assertEqual(inputs.tolist(), [[1, 2, 3, 4], [5, 6, 0, 0]])
        self.assertEqual(
            targets.tolist(),
            [
                [2, 3, 4, IGNORE_INDEX],
                [6, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
            ],
        )

    def test_pads_up_to_next_allowed_length(self):
        batch = [EncodedExample((1, 2, 3), (False, True, True))]

        inputs, targets = collate_instruct(batch, pad_token_id=0, lengths=(2, 5, 8))

        self.assertEqual(inputs.tolist(), [[1, 2, 3, 0, 0]])
        self.assertEqual(targets.tolist(), [[2, 3] + [IGNORE_INDEX] * 3])


class PadLengthsTest(TestCase):
    def test_eight_equal_steps_up_to_seq_len(self):
        self.assertEqual(pad_lengths(256), (32, 64, 96, 128, 160, 192, 224, 256))

    def test_last_step_is_seq_len(self):
        lengths = pad_lengths(100)

        self.assertEqual(len(lengths), 8)
        self.assertEqual(lengths[-1], 100)

    def test_short_seq_len_has_fewer_steps(self):
        self.assertEqual(pad_lengths(3), (1, 2, 3))


class InstructDatasetTest(TestCase):
    def test_truncates_to_seq_len(self):
        dataset = InstructDataset(
            [[Message("user", "Hi"), Message("assistant", "Hello!")]],
            TOKENIZER,
            seq_len=12,
        )

        self.assertLessEqual(len(dataset[0].input_ids), 12)
        self.assertEqual(len(dataset[0].input_ids), len(dataset[0].train_mask))

    def test_drops_conversation_without_answer_within_seq_len(self):
        conversation = [
            Message("user", "A very long question that needs many tokens"),
            Message("assistant", "Answer"),
        ]

        with self.assertRaisesRegex(ValueError, "trainable assistant"):
            InstructDataset([conversation], TOKENIZER, seq_len=1)


class InstructSplitsTest(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.mini = self.base / write_mini_smoltalk(self.base)

    def tearDown(self):
        self.tmp.cleanup()

    def test_mini_split_sizes_and_determinism(self):
        first = InstructSplits.from_path(
            self.mini, train_ratio=0.8, val_ratio=0.1, seq_len=32, seed=7
        )
        second = InstructSplits.from_path(
            self.mini, train_ratio=0.8, val_ratio=0.1, seq_len=32, seed=7
        )

        self.assertEqual(
            [len(first.datasets[split]) for split in ("train", "val", "test")],
            [24, 3, 3],
        )
        for split in ("train", "val", "test"):
            self.assertEqual(
                first.datasets[split].examples, second.datasets[split].examples
            )

    def test_limit_applies_before_split(self):
        data = InstructSplits.from_path(
            self.mini,
            train_ratio=0.8,
            val_ratio=0.1,
            seq_len=32,
            seed=7,
            max_examples=10,
        )

        self.assertEqual(
            [len(data.datasets[split]) for split in ("train", "val", "test")],
            [8, 1, 1],
        )

    def test_official_test_shards_stay_test(self):
        train = self.base / "train-00000-of-00001.jsonl"
        test = self.base / "test-00000-of-00001.jsonl"
        write_jsonl(train, [record(f"Train {i}", f"Answer {i}") for i in range(20)])
        write_jsonl(test, [record(f"Test {i}", f"Answer {i}") for i in range(5)])

        data = InstructSplits.from_path(
            self.base, train_ratio=0.8, val_ratio=0.1, seq_len=32, seed=7
        )

        self.assertEqual(
            [len(data.datasets[split]) for split in ("train", "val", "test")],
            [18, 2, 5],
        )

    def test_train_loader_uses_instruct_collate(self):
        data = InstructSplits.from_path(
            self.mini, train_ratio=0.8, val_ratio=0.1, seq_len=32, seed=7
        )

        inputs, targets = next(iter(data.train_loader(4, 7, 0, 1)))

        self.assertEqual(inputs.shape, targets.shape)
        self.assertEqual(inputs.dtype, torch.long)
        self.assertTrue((targets == IGNORE_INDEX).any())
        self.assertIn(inputs.shape[1], pad_lengths(32))

    def test_train_loader_uses_workers(self):
        data = InstructSplits.from_path(
            self.mini, train_ratio=0.8, val_ratio=0.1, seq_len=32, seed=7
        )

        loader = data.train_loader(4, 7, 0, 1)

        self.assertEqual(loader.num_workers, LOADER_WORKERS)


def messages(i: int) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": f"Question {i}?"},
        {"role": "assistant", "content": f"Answer {i}."},
    ]


class InstructHubTest(TestCase):
    def load(self, module: ModuleType, **overrides: object) -> InstructSplits:
        args: dict[str, object] = {
            "train_ratio": 0.8,
            "val_ratio": 0.1,
            "seq_len": 32,
            "seed": 7,
        }
        with helpers.installed(module):
            return InstructSplits.from_huggingface(
                "user/chat",
                "all",
                "train",
                "messages",
                **{**args, **overrides},  # type: ignore[arg-type]
            )

    def test_without_test_split_all_parts_come_from_train(self):
        module = helpers.fake_datasets([messages(i) for i in range(20)], "messages")

        data = self.load(module)

        self.assertEqual(
            [len(data.datasets[split]) for split in ("train", "val", "test")],
            [16, 2, 2],
        )
        self.assertEqual(
            module.calls,
            [("user/chat", "all", "train"), ("user/chat", "all", "test")],
        )

    def test_test_split_stays_test(self):
        module = helpers.fake_datasets(
            [messages(i) for i in range(20)],
            "messages",
            test=[messages(100 + i) for i in range(5)],
        )

        data = self.load(module)

        self.assertEqual(
            [len(data.datasets[split]) for split in ("train", "val", "test")],
            [18, 2, 5],
        )

    def test_limit_applies_to_each_split(self):
        module = helpers.fake_datasets(
            [messages(i) for i in range(2500)],
            "messages",
            test=[messages(i) for i in range(50)],
        )

        data = self.load(module, max_examples=10)

        self.assertEqual(
            [len(data.datasets[split]) for split in ("train", "val", "test")],
            [9, 1, 10],
        )

    def test_rows_without_answer_are_skipped(self):
        rows = [messages(i) for i in range(20)]
        rows.append([{"role": "user", "content": "No answer"}])

        data = self.load(helpers.fake_datasets(rows, "messages"))

        self.assertEqual(sum(len(data.datasets[s]) for s in data.datasets), 20)

    def test_missing_column_names_the_columns(self):
        module = helpers.fake_datasets([messages(0)], "conversation")

        with self.assertRaisesRegex(ValueError, "'messages'.*conversation"):
            self.load(module)
