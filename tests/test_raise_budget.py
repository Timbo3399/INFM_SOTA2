"""Tests für scripts/raise_budget.py: Budget in last.pt anheben, zweiter Durchgang.

Wie in test_pretrain.py ist ein Schritt 64 Tokens, und train.bin hat 128 Fenster
mit 8 Tokens, also 1024 Tokens.
"""

import io
import os
import shutil
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import torch

from infm_sota2.pretrain import RunState, load_pretrain_config
from infm_sota2.pretrain import main as pretrain
from infm_sota2.tokens import TokenWindows
from scripts.raise_budget import main as raise_budget
from scripts.raise_budget import running_jobs
from tests.helpers import local_env
from tests.test_pretrain import fixture


class RaiseBudgetTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.use(Path(tmp.name))

    def use(self, base: Path) -> None:
        self.tmp = base
        self.config = fixture(base)
        self.data = base / "data"
        self.folder = base / "checkpoints" / "smoke-pretrain"
        self.path = self.folder / "last.pt"

    def pretrain(self, *args, stop=None):
        """Ein Lauf wie in test_pretrain.py, mit STOP nach ``stop`` Schritten."""
        original = torch.optim.AdamW.step
        calls = 0

        def step(opt, *a, **kw):
            nonlocal calls
            result = original(opt, *a, **kw)
            calls += 1
            if calls == stop:
                (self.folder / "STOP").touch()
            return result

        out = io.StringIO()
        with (
            patch(
                "infm_sota2.pretrain.Environment.detect",
                return_value=local_env(self.tmp),
            ),
            patch.object(torch.optim.AdamW, "step", step),
            redirect_stdout(out),
        ):
            pretrain(["--config", str(self.config), *args])
        (self.folder / "STOP").unlink(missing_ok=True)
        return out.getvalue()

    def pause(self, stop=3):
        """Budget 384, also 6 Schritte mit dem Abfall ab Schritt 5."""
        self.assertIn("Angehalten (STOP)", self.pretrain("--tokens", "384", stop=stop))
        self.assertEqual(self.meta()["step"], stop)

    def raise_budget(self, *args, running=()):
        out = io.StringIO()
        with (
            patch(
                "scripts.raise_budget.Environment.detect",
                return_value=local_env(self.tmp),
            ),
            patch("scripts.raise_budget.running_jobs", return_value=list(running)),
            redirect_stdout(out),
        ):
            raise_budget(["--config", str(self.config), *args])
        return out.getvalue()

    def meta(self):
        return torch.load(self.path, weights_only=True)["metadata"]

    def test_raised_budget_matches_a_run_with_it_from_the_start(self):
        self.pause()
        out = self.raise_budget("--tokens", "640")
        self.assertIn("Neu: Budget 640, Abfall ab Schritt 8", out)
        self.assertEqual(self.meta()["tokens"], 640)
        log = self.pretrain("--resume", "auto")
        self.assertIn("Fortgesetzt bei Schritt 3", log)
        self.assertIn("Budget 640 Tokens", log)
        self.assertIn("Fertig (Budget erreicht)", log)
        resumed = torch.load(self.path, weights_only=True)
        self.assertEqual(resumed["metadata"]["step"], 10)
        self.assertEqual(resumed["metadata"]["decay_start"], 8)
        self.use(self.tmp / "straight")
        self.assertIn("Fertig (Budget erreicht)", self.pretrain("--tokens", "640"))
        straight = torch.load(self.path, weights_only=True)
        torch.testing.assert_close(
            resumed["model_state_dict"], straight["model_state_dict"], rtol=0, atol=0
        )

    def test_second_pass_covers_a_budget_beyond_the_data(self):
        self.pause()
        with self.assertRaisesRegex(SystemExit, "reichen für 1024 Tokens"):
            self.raise_budget("--tokens", "1536")
        self.assertEqual(self.meta()["tokens"], 384)
        out = self.raise_budget("--tokens", "1536", "--second-pass")
        self.assertIn("1 Dateien, ab Schritt 16", out)
        self.assertEqual(os.readlink(self.data / "pass2-train.bin"), "train.bin")
        self.assertIn("Fertig (Budget erreicht)", self.pretrain("--resume", "auto"))
        meta = self.meta()
        self.assertEqual(meta["step"], 24)
        groups = meta["file_groups"]
        self.assertEqual(
            [list(g) for g in groups], [["train.bin"], ["pass2-train.bin"]]
        )
        seed = load_pretrain_config(self.config).seed
        order = RunState(0, 0, 0, 0, "x", groups).order(256, 8, seed)
        first = RunState(0, 0, 0, 0, "x", groups[:1]).order(128, 8, seed)
        torch.testing.assert_close(order[:128], first)
        # Der zweite Durchgang: dieselben Fenster, in neuer Reihenfolge
        self.assertEqual(sorted(order[128:].tolist()), list(range(128, 256)))
        self.assertFalse(torch.equal(order[128:] - 128, first))
        files = [self.data / name for group in groups for name in group]
        windows = TokenWindows(files, 8)
        idx = torch.arange(128)
        for a, b in zip(windows.batch(idx), windows.batch(idx + 128), strict=True):
            torch.testing.assert_close(a, b)

    def test_dry_run_changes_nothing(self):
        self.pause()
        before = self.path.stat().st_mtime_ns
        out = self.raise_budget("--tokens", "1536", "--second-pass", "--dry-run")
        self.assertIn("Neu: Budget 1536", out)
        self.assertIn("nichts geändert", out)
        self.assertFalse((self.data / "pass2-train.bin").is_symlink())
        self.assertEqual(before, self.path.stat().st_mtime_ns)

    def test_refused_once_the_decay_has_begun(self):
        self.pause(stop=5)
        before = self.path.stat().st_mtime_ns
        with self.assertRaisesRegex(SystemExit, "bei Schritt 5 begonnen"):
            self.raise_budget("--tokens", "640")
        self.assertEqual(before, self.path.stat().st_mtime_ns)

    def test_refusals_leave_last_pt_alone(self):
        self.pause()
        before = self.path.stat().st_mtime_ns
        (self.data / "pass2-train.bin").symlink_to("val.bin")
        for args, running, message in [
            (["--tokens", "384"], (), "über 384"),
            (["--tokens", "640"], ("77",), "Job 77 rechnet"),
            (["--tokens", "640", "--second-pass"], (), "nicht als Link auf train.bin"),
        ]:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(SystemExit, message),
            ):
                self.raise_budget(*args, running=running)
        (self.folder / "DONE").touch()
        with self.assertRaisesRegex(SystemExit, "fertig"):
            self.raise_budget("--tokens", "640")
        self.assertEqual(before, self.path.stat().st_mtime_ns)

    def test_running_jobs_asks_squeue_for_own_running_pretraining(self):
        fake = self.tmp / "bin"
        fake.mkdir()
        log = self.tmp / "squeue.txt"
        (fake / "squeue").write_text(
            f'#!/bin/bash\necho "$*" > {log}\necho 77\n', encoding="utf-8"
        )
        (fake / "squeue").chmod(0o755)
        path = f"{fake}{os.pathsep}{os.environ['PATH']}"
        if shutil.which("bash") is None:
            self.skipTest("braucht bash")
        with patch.dict(os.environ, {"PATH": path}):
            self.assertEqual(running_jobs(), ["77"])
        args = log.read_text(encoding="utf-8")
        self.assertIn("--name=sota2-pretrain -t RUNNING", args)
        with patch.dict(os.environ, {"PATH": str(self.tmp / "leer")}):
            self.assertEqual(running_jobs(), [])
