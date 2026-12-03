"""scripts/train_instruct.py von der Datenquelle bis zur JSON-Datei, auf der CPU.

Das Skript liegt nicht im Paket, deshalb lädt der Test es über seinen Pfad. Der
Hub ist durch ein nachgebautes Paket ``datasets`` ersetzt.
"""

import importlib.util
import io
import json
import os
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest import TestCase, mock

from infm_sota2.env import Environment
from tests.helpers import fake_datasets, installed

ROOT = Path(__file__).resolve().parent.parent
SMOKE_CPU = ROOT / "configs" / "smoke-cpu.toml"


def load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "train_instruct", ROOT / "scripts" / "train_instruct.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def chats(count: int, offset: int = 0) -> list[list[dict[str, str]]]:
    return [
        [
            {"role": "user", "content": f"Say number {offset + i}."},
            {"role": "assistant", "content": f"Number {offset + i}."},
        ]
        for i in range(count)
    ]


class TrainInstructHubTest(TestCase):
    def setUp(self):
        self.script = load_script()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        # Arbeitsordner und Umgebung wie bei einem einzelnen lokalen Lauf
        cwd = os.getcwd()
        os.chdir(self.base)
        self.addCleanup(os.chdir, cwd)
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "SOTA2_DATA_DIR"):
            os.environ.pop(name, None)
        # Wie im Smoke-Test ohne W&B, ohne WANDB_MODE anzufassen
        detect = Environment.detect
        patcher = mock.patch.object(
            Environment, "detect", side_effect=lambda smoke_test: detect(True)
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.hub = fake_datasets(chats(60), "messages", test=chats(8, offset=100))

    def main(self, *args: str) -> str:
        output = io.StringIO()
        with (
            installed(self.hub),
            redirect_stdout(output),
        ):
            self.script.main(["--config", str(SMOKE_CPU), *args])
        return output.getvalue()

    def test_check_loads_the_train_split(self):
        output = self.main("--hub", "user/chat", "--hub-name", "all", "--check")

        self.assertIn("ok: user/chat train (60 rows)", output)
        self.assertEqual(self.hub.calls, [("user/chat", "all", "train")])
        self.assertFalse((self.base / "results").exists())

    def test_hub_run_writes_result_with_hub_settings(self):
        self.main("--hub", "user/chat", "--seq-len", "32", "--name", "hub-run")

        files = list((self.base / "results").rglob("hub-run-gpus1*.json"))
        self.assertEqual(len(files), 1)
        record = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertIsNone(record["error"])
        self.assertEqual(
            record["config"]["data"]["huggingface"],
            {
                "path": "user/chat",
                "name": None,
                "split": "train",
                "text_column": "messages",
            },
        )
        self.assertEqual(record["config"]["data"]["file"], "")

    def test_hub_name_needs_hub(self):
        with (
            redirect_stdout(io.StringIO()),
            mock.patch("sys.stderr", io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            self.main("--hub-name", "all", "--check")
