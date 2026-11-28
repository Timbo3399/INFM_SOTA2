import io
import json
import os
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import TestCase

from infm_sota2.cluster.benchmark import main

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "smoke-cpu.toml"


class BenchmarkMainTest(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_cwd = Path.cwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.old_cwd)
        self.tmp.cleanup()

    def test_benchmark_smoke_writes_json(self):
        with redirect_stdout(io.StringIO()):
            main(
                [
                    "--config",
                    str(CONFIG),
                    "--batch-sizes",
                    "2",
                    "4",
                    "--warmup",
                    "1",
                    "--steps",
                    "1",
                ]
            )

        files = list(Path(self.tmp.name).glob("results/week06/*/benchmark/*.json"))
        self.assertEqual(len(files), 1, files)
        record = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual(len(record["variants"]), 4)
        for row in record["variants"]:
            with self.subTest(variant=row["variant"]):
                self.assertIsNone(row["error"])
        self.assertEqual([row["batch_size"] for row in record["batch_scan"]], [2, 4])
        self.assertIn("config", record)
        self.assertIn("environment", record)
