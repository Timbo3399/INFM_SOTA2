import io
import tempfile
from array import array
from contextlib import redirect_stderr
from pathlib import Path
from unittest import TestCase

import tiktoken
import torch

from infm_sota2.tokens import (
    TokenWindows,
    local_indices,
    main,
    prepare_tokens,
    tokenize_parquet,
    window_order,
)


def write_parquet(path, rows):
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"text": rows}), path)


def write_bin(path, items):
    path.write_bytes(array("H", items).tobytes())


class TokensTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name)
        self.out = self.src / "out"
        self.out.mkdir()
        for name in ("a", "v"):
            write_parquet(self.src / f"{name}.parquet", ["abc"])

    def test_roundtrip_with_eot_between_documents(self):
        write_parquet(self.src / "a.parquet", ["Hello world", "Second doc"])
        tokenize_parquet(self.src / "a.parquet", self.out / "a.bin")
        tokens = array("H")
        tokens.frombytes((self.out / "a.bin").read_bytes())
        self.assertEqual(
            tiktoken.get_encoding("gpt2").decode(list(tokens)),
            "Hello world<|endoftext|>Second doc<|endoftext|>",
        )

    def test_empty_and_none_text(self):
        write_parquet(self.src / "a.parquet", ["", None, "x"])
        count = tokenize_parquet(self.src / "a.parquet", self.out / "a.bin")
        self.assertEqual(count, 3)  # EOT, x, EOT

    def test_second_call_skips_finished_files(self):
        prepare_tokens(
            [self.src / "a.parquet"], self.src / "v.parquet", self.out, workers=1
        )
        before = (self.out / "a.bin").stat().st_mtime_ns
        prepare_tokens(
            [self.src / "a.parquet"], self.src / "v.parquet", self.out, workers=1
        )
        self.assertEqual((self.out / "a.bin").stat().st_mtime_ns, before)
        self.assertTrue((self.out / "val.bin").exists())

    def test_leftover_tmp_is_replaced(self):
        (self.out / "a.bin.tmp").write_bytes(b"junk")
        prepare_tokens(
            [self.src / "a.parquet"], self.src / "v.parquet", self.out, workers=1
        )
        self.assertFalse((self.out / "a.bin.tmp").exists())

    def test_val_file_must_not_be_in_train(self):
        with self.assertRaisesRegex(ValueError, "val"):
            prepare_tokens(
                [self.src / "a.parquet"], self.src / "a.parquet", self.out, workers=1
            )

    def test_glob_without_match_fails(self):
        with self.assertRaises(SystemExit):
            main(
                [
                    "--train",
                    str(self.src / "nichts*.parquet"),
                    "--val",
                    str(self.src / "v.parquet"),
                    "--out",
                    str(self.out),
                ]
            )

    def test_train_takes_several_patterns(self):
        # FineWeb-Edu und DCLM liegen in verschiedenen Ordnern
        (self.src / "dclm").mkdir()
        write_parquet(self.src / "dclm" / "b.parquet", ["def"])
        main(
            [
                "--train",
                str(self.src / "a*.parquet"),
                str(self.src / "dclm" / "*.parquet"),
                "--val",
                str(self.src / "v.parquet"),
                "--out",
                str(self.out),
                "--workers",
                "1",
            ]
        )
        self.assertEqual(
            sorted(p.name for p in self.out.iterdir()), ["a.bin", "b.bin", "val.bin"]
        )

    def test_every_pattern_must_match(self):
        # Ein Tippfehler im DCLM-Muster darf nicht still nur FineWeb-Edu tokenisieren
        missing = str(self.src / "dclm" / "*.parquet")
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit):
            main(
                [
                    "--train",
                    str(self.src / "a*.parquet"),
                    missing,
                    "--val",
                    str(self.src / "v.parquet"),
                    "--out",
                    str(self.out),
                ]
            )
        self.assertIn(f"No files match {missing}", stderr.getvalue())
        self.assertEqual(list(self.out.iterdir()), [])

    def test_windows_stay_inside_one_file(self):
        write_bin(self.out / "a.bin", range(0, 11))
        write_bin(self.out / "b.bin", range(100, 107))
        windows = TokenWindows([self.out / "a.bin", self.out / "b.bin"], seq_len=4)
        self.assertEqual(len(windows), 2 + 1)  # (11-1)//4 + (7-1)//4
        x, y = windows.batch(torch.tensor([2]))
        self.assertEqual(x.tolist(), [[100, 101, 102, 103]])
        self.assertEqual(y.tolist(), [[101, 102, 103, 104]])

    def test_two_processes_see_the_same_windows_as_one(self):
        order = window_order(64, seed=7)
        one = local_indices(order, seen=16, batch_size=8, rank=0, world_size=1)
        two = torch.cat([local_indices(order, 16, 8, r, 2) for r in (0, 1)])
        self.assertEqual(one.tolist(), two.tolist())

    def test_order_depends_only_on_seed(self):
        self.assertEqual(window_order(50, 3).tolist(), window_order(50, 3).tolist())
