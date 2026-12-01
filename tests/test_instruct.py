import importlib
import importlib.util
import io
import json
import math
import tempfile
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest import TestCase, skipUnless

import tiktoken
import torch

from infm_sota2.config import load_config
from infm_sota2.instruct import (
    IGNORE_INDEX,
    MINI_SMOLTALK,
    EncodedExample,
    InstructDataset,
    InstructSplits,
    Message,
    check_source,
    collate_instruct,
    format_conversation,
    read_conversations,
    write_mini_smoltalk,
)
from infm_sota2.train import run
from tests.helpers import local_env

ROOT = Path(__file__).resolve().parent.parent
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


class ReadConversationsTest(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_jsonl_and_skips_empty_answers(self):
        path = self.base / "data.jsonl"
        write_jsonl(
            path,
            [
                record("Hi", "Hello!"),
                record("No answer", "  "),
                record("Bye", "Goodbye!"),
            ],
        )

        conversations = read_conversations(path)

        self.assertEqual(len(conversations), 2)
        self.assertEqual(conversations[0][0], Message("user", "Hi"))
        self.assertEqual(conversations[1][1], Message("assistant", "Goodbye!"))

    def test_limit_stops_after_enough_examples(self):
        path = self.base / "data.jsonl"
        write_jsonl(path, [record(f"Question {i}", f"Answer {i}") for i in range(5)])

        conversations = read_conversations(path, max_examples=2)

        self.assertEqual(len(conversations), 2)

    def test_malformed_json_names_line(self):
        path = self.base / "data.jsonl"
        write_jsonl(path, [record("Hi", "Hello!")])
        with path.open("a", encoding="utf-8") as file:
            file.write("not json\n")

        with self.assertRaisesRegex(ValueError, "data.jsonl:2"):
            read_conversations(path)

    def test_missing_messages_is_an_error(self):
        path = self.base / "data.jsonl"
        path.write_text('{"instruction": "x"}\n', encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "messages"):
            read_conversations(path)

    def test_folder_reads_train_and_test_shards(self):
        train = self.base / "train-00000-of-00002.jsonl"
        test = self.base / "test-00000-of-00001.jsonl"
        write_jsonl(train, [record("Train", "Yes")])
        write_jsonl(test, [record("Test", "No")])

        conversations = read_conversations(self.base)

        self.assertEqual(
            [conversation[0].content for conversation in conversations],
            ["Train", "Test"],
        )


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
                            {"role": "user", "content": "Hi"},
                            {"role": "assistant", "content": "Hello!"},
                        ]
                    ],
                    "source": ["test"],
                }
            )
            parquet.write_table(table, path)

            conversations = read_conversations(path)

        self.assertEqual(
            conversations, [[Message("user", "Hi"), Message("assistant", "Hello!")]]
        )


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


class InstructRunTest(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.env = local_env(self.base)
        self.env.data_dir.mkdir()
        name = write_mini_smoltalk(self.env.data_dir)
        self.config = load_config(ROOT / "configs" / "smoke-cpu.toml")
        self.config = replace(self.config, data=replace(self.config.data, file=name))
        self.data = InstructSplits.from_path(
            self.env.data_dir / name,
            train_ratio=0.8,
            val_ratio=0.1,
            seq_len=32,
            seed=123,
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_run_accepts_instruct_data_without_book_file(self):
        with redirect_stdout(io.StringIO()):
            record = run(
                self.config,
                self.env,
                "tester",
                None,
                ROOT,
                data=self.data,
            )

        self.assertIsNone(record["error"])
        result = record["result"]
        self.assertIsInstance(result, dict)
        assert isinstance(result, dict)  # für die Typprüfung nach assertIsInstance
        self.assertTrue(math.isfinite(result["best_val_loss"]))
        config = record["config"]
        self.assertIsInstance(config, dict)
        assert isinstance(config, dict)
        data_config = config["data"]
        self.assertIsInstance(data_config, dict)
        assert isinstance(data_config, dict)
        self.assertEqual(data_config["file"], MINI_SMOLTALK["file"])
        self.assertTrue((self.base / "results").is_dir())
