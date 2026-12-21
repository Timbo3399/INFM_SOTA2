import io
import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from infm_sota2.loop import load_checkpoint
from infm_sota2.model import GPTModelV3
from infm_sota2.pretrain import (
    RunState,
    decay_start,
    learning_rate,
    load_pretrain_config,
    main,
    make_optimizer,
    save_state,
    shared_training_files,
    total_steps,
    train_steps,
)
from infm_sota2.tokens import TokenWindows
from tests.helpers import local_env, slow
from tests.test_model import TINY_V3
from tests.test_tokens import write_bin

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"

# Ein Rang wie auf dem Cluster, dort fehlt NumPy. Argumente: Rang, Ordner
RANK_WITHOUT_NUMPY = """
import json, sys
sys.modules["numpy"] = None
from dataclasses import replace
from pathlib import Path
import torch.distributed as dist
from infm_sota2.pretrain import RunState, shared_training_files
from tests.helpers import local_env

rank, tmp = int(sys.argv[1]), Path(sys.argv[2])
dist.init_process_group(
    "gloo", init_method=(tmp / "store").as_uri(), rank=rank, world_size=2
)
env = replace(local_env(tmp), rank=rank, world_size=2)
files = shared_training_files(RunState(0, 0, 0, 0, "x"), tmp / f"rank{rank}", env)
print(json.dumps([f.name for f in files]))
dist.destroy_process_group()
"""


def fixture(base):
    folder = base / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val"):
        write_bin(folder / f"{name}.bin", [i % 20 for i in range(1025)])
    text = (CONFIGS / "smoke-pretrain.toml").read_text(encoding="utf-8")
    top, train = text.split("[train]")
    path = base / "test.toml"
    import re

    settings = {
        "batch_size": 8,
        "micro_batch_size": 2,
        "tokens": 640,
        "warmup_steps": 2,
        "eval_tokens": 64,
        "precision": '"fp32"',
        "compile_backend": '"none"',
        "fused_adamw": "false",
    }
    for key, value in settings.items():
        train = re.sub(f"(?m)^{key} = .*", f"{key} = {value}", train)
    path.write_text(
        top.split("[data]")[0]
        + '[data]\ntokens="."\nseq_len=8\n[model]\n'
        + "".join(f"{k}={v}\n" for k, v in TINY_V3.items())
        + "[train]"
        + train,
        encoding="utf-8",
    )
    return path


def run_steps(
    base,
    steps,
    micro_batch_size=2,
    budget_steps=10,
    poison_weights=False,
    return_reason=False,
    return_log=False,
    return_both=False,
    rank=0,
    world_size=1,
    **kwargs,
) -> Any:
    config = load_pretrain_config(base / "test.toml")
    config = replace(
        config, train=replace(config.train, micro_batch_size=micro_batch_size, **kwargs)
    )
    env = replace(local_env(base), rank=rank, world_size=world_size)
    torch.manual_seed(7)
    model = GPTModelV3(config.model)
    if poison_weights:
        with torch.no_grad():
            model.tok_emb.weight.fill_(float("nan"))
    train_model = DDP(model) if world_size > 1 else model
    windows = TokenWindows([env.data_dir / "train.bin"], 8)
    metrics = {}
    state = RunState(0, 0, budget_steps * 64, 8, "test")
    reason = train_steps(
        train_model,
        model,
        make_optimizer(model, config.train),
        windows,
        windows,
        config,
        state,
        env,
        lambda data, i: metrics.update({i: data}),
        lambda i: (False, i == steps, "stop"),
    )
    if return_both:
        return model.state_dict(), metrics
    if return_log:
        return metrics
    if return_reason:
        return reason
    return model.state_dict()


class PretrainTest(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.config = fixture(self.tmp)
        self.folder = self.tmp / "checkpoints" / "smoke-pretrain"
        self.path = self.folder / "last.pt"

    def launch(self, *args, stop=None, deadline=False, crash=False):
        out = self.out = io.StringIO()
        original = torch.optim.AdamW.step
        calls = 0

        def step(opt, *a, **kw):
            nonlocal calls
            if crash:
                raise RuntimeError("Absturz")
            result = original(opt, *a, **kw)
            calls += 1
            if calls == stop and not deadline:
                (self.folder / "STOP").touch()
            return result

        with (
            patch(
                "infm_sota2.pretrain.Environment.detect",
                return_value=local_env(self.tmp),
            ),
            patch.object(torch.optim.AdamW, "step", step),
            redirect_stdout(out),
            patch("infm_sota2.pretrain.time.time", side_effect=lambda: float(calls))
            if deadline
            else nullcontext(),
        ):
            main(["--config", str(self.config), *args])
        return out.getvalue()

    def pause(self, tokens="384"):
        """Ein Schritt sind 64 Tokens, 384 also 6 Schritte. Pause bei Schritt 3."""
        self.assertIn("Angehalten (STOP)", self.launch("--tokens", tokens, stop=3))
        self.assertFalse((self.folder / "DONE").exists())
        (self.folder / "STOP").unlink()
        self.assertEqual(self.read()["metadata"]["step"], 3)

    def read(self):
        return torch.load(self.path, weights_only=True)

    def set_decay_fraction(self, value):
        self.config.write_text(
            self.config.read_text(encoding="utf-8").replace(
                "decay_fraction = 0.2", f"decay_fraction = {value}"
            ),
            encoding="utf-8",
        )

    def test_resume_is_exact(self):
        self.pause()
        saved = self.read()["metadata"]
        self.path.with_suffix(".pt.tmp").write_bytes(b"junk")
        self.assertIn("Fortgesetzt bei Schritt 3", self.launch("--resume", "auto"))
        resumed = self.read()
        self.assertEqual(resumed["metadata"]["tokens"], 384)
        self.assertEqual(resumed["metadata"]["wandb_run_id"], saved["wandb_run_id"])
        self.assertEqual(load_checkpoint(self.path, GPTModelV3(TINY_V3))["step"], 6)
        self.assertTrue((self.folder / "DONE").exists())
        before = self.path.stat().st_mtime_ns
        self.launch()
        self.assertEqual(before, self.path.stat().st_mtime_ns)
        self.tmp = self.tmp / "straight"
        self.config = fixture(self.tmp)
        self.path = self.tmp / "checkpoints" / "smoke-pretrain" / "last.pt"
        self.assertIn("Fertig (Budget erreicht)", self.launch("--tokens", "384"))
        torch.testing.assert_close(
            resumed["model_state_dict"], self.read()["model_state_dict"], rtol=0, atol=0
        )

    def test_resume_guards(self):
        self.pause()
        before = self.path.stat().st_mtime_ns
        with self.assertRaisesRegex(ValueError, "--resume auto"):
            self.launch()
        with self.assertRaisesRegex(ValueError, "already seen"):
            self.launch("--resume", "auto", "--tokens", "128")
        self.config.write_text(
            self.config.read_text(encoding="utf-8").replace("3e-4", "2e-3"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "train.learning_rate"):
            self.launch("--resume", "auto")
        self.assertEqual(before, self.path.stat().st_mtime_ns)

    def test_added_files_preserve_existing_order(self):
        self.pause()
        old = RunState(0, 0, 0, 0, "old")
        old.training_files(self.tmp / "data")
        expected = old.order(128, 8, 7)
        write_bin(self.tmp / "data" / "a.bin", range(16))
        old.training_files(self.tmp / "data")
        torch.testing.assert_close(old.order(129, 8, 7)[:128], expected)
        self.launch("--resume", "auto")
        groups = self.read()["metadata"]["file_groups"]
        self.assertEqual([list(group) for group in groups], [["train.bin"], ["a.bin"]])

    def test_changed_training_file_is_refused(self):
        self.pause()
        write_bin(self.tmp / "data" / "train.bin", range(16))
        with self.assertRaisesRegex(ValueError, "train.bin"):
            self.launch("--resume", "auto")

    def test_shorter_budget_starts_decay_now(self):
        # Budget 10 Schritte, Abfall ab Schritt 5, Pause bei Schritt 3. Mit einem
        # Budget von 4 Schritten begänne der Abfall regulär bei 2, erwartet ist 3.
        self.set_decay_fraction("0.5")
        self.pause(tokens="640")
        self.launch("--resume", "auto", "--tokens", "256")
        self.assertEqual(self.read()["metadata"]["decay_start"], 3)

    def test_raising_budget_after_decay_start_is_refused(self):
        self.set_decay_fraction("0.5")
        self.pause()  # 6 Schritte, Abfall ab Schritt 3, also schon begonnen
        before = self.path.stat().st_mtime_ns
        with self.assertRaisesRegex(ValueError, "raised before the decay starts"):
            self.launch("--resume", "auto", "--tokens", "512")
        self.assertEqual(before, self.path.stat().st_mtime_ns)

    def test_raising_budget_before_decay_start_is_allowed(self):
        self.pause()  # Abfall ab Schritt 5
        self.launch("--resume", "auto", "--tokens", "512")
        meta = self.read()["metadata"]
        self.assertEqual(
            (meta["tokens"], meta["step"], meta["decay_start"]), (512, 8, 6)
        )

    def test_new_budget_is_saved_at_start(self):
        # Absturz vor der ersten regulären Sicherung: last.pt hat das neue Budget
        self.pause()
        with (
            self.assertRaisesRegex(RuntimeError, "Absturz"),
            redirect_stderr(io.StringIO()),
        ):
            self.launch("--resume", "auto", "--tokens", "320", crash=True)
        meta = self.read()["metadata"]
        self.assertEqual((meta["tokens"], meta["step"]), (320, 3))

    def test_resume_with_smaller_micro_batch(self):
        # Der Weg der Anleitung nach OutOfMemoryError
        self.pause()
        out = self.launch("--resume", "auto", "--micro-batch-size", "4")
        self.assertIn("Accumulation 2", out)
        self.assertIn("Fertig (Budget erreicht)", out)
        self.assertEqual(self.read()["metadata"]["step"], 6)

    def test_deadline(self):
        self.assertIn("Pausiert (Frist)", self.launch("--stop-at", "2", deadline=True))
        self.assertEqual(self.read()["metadata"]["step"], 2)

    def test_deadline_before_first_step_exits_one(self):
        with self.assertRaises(SystemExit) as err:
            self.launch("--stop-at", "0")
        self.assertEqual(err.exception.code, 1)
        self.assertIn("Frist vor dem ersten Schritt", self.out.getvalue())
        self.assertFalse(self.path.exists())

    def test_stop_before_first_step_exits_zero(self):
        self.pause()
        before = self.path.stat().st_mtime_ns
        (self.folder / "STOP").touch()
        self.assertIn("Angehalten (STOP)", self.launch("--resume", "auto"))
        self.assertFalse((self.folder / "DONE").exists())
        self.assertEqual(before, self.path.stat().st_mtime_ns)

    def test_budget_reached_at_start_writes_done(self):
        self.pause()
        self.assertIn(
            "Fertig (Budget erreicht)",
            self.launch("--resume", "auto", "--tokens", "192"),
        )
        self.assertTrue((self.folder / "DONE").exists())
        self.assertEqual(self.read()["metadata"]["tokens"], 192)

    def test_wandb_marks_crash_as_failed(self):
        err = io.StringIO()
        finished = []

        class FakeRun:
            def log(self, *args, **kwargs):
                pass

            def finish(self, exit_code=None):
                finished.append((exit_code, err.getvalue()))

        def nan_loss(*args):
            return torch.tensor(float("nan"), requires_grad=True)

        with (
            patch("infm_sota2.pretrain.wandb.init", return_value=FakeRun()),
            redirect_stderr(err),
        ):
            self.pause()
            with (
                patch("infm_sota2.pretrain.batch_loss", side_effect=nan_loss),
                self.assertRaisesRegex(FloatingPointError, "Loss is nan"),
            ):
                self.launch("--resume", "auto")
        self.assertEqual(len(finished), 2)
        self.assertIsNone(finished[0][0])
        exit_code, printed = finished[1]
        self.assertEqual(exit_code, 1)
        self.assertIn("Loss is nan", printed)

    def test_checkpoint_is_synced_before_rename(self):
        config = load_pretrain_config(self.config)
        model = GPTModelV3(config.model)
        calls = []
        real_fsync, real_replace = os.fsync, os.replace

        def fsync(fd):
            calls.append("fsync")
            real_fsync(fd)

        def replace_file(src, dst):
            calls.append("replace")
            real_replace(src, dst)

        with (
            patch("infm_sota2.pretrain.os.fsync", side_effect=fsync),
            patch("infm_sota2.pretrain.os.replace", side_effect=replace_file),
        ):
            save_state(
                self.path,
                model,
                make_optimizer(model, config.train),
                RunState(0, 0, 64, 1, "x"),
                config,
            )
        self.assertEqual(calls, ["fsync", "replace"])
        self.assertEqual(self.read()["metadata"]["wandb_run_id"], "x")

    def test_ranks_take_file_list_from_rank_zero(self):
        # Rang 1 sieht schon eine neue Datei, nimmt aber die Liste von Rang 0
        data = self.tmp / "data"
        write_bin(data / "a.bin", range(16))
        env = replace(local_env(self.tmp), rank=1, world_size=2)
        state = RunState(0, 0, 0, 0, "x")

        with patch(
            "infm_sota2.pretrain._broadcast_json", return_value=[{"train.bin": 2050}]
        ) as broadcast:
            files = shared_training_files(state, data, env)
        broadcast.assert_called_once_with(None, env)
        self.assertEqual(files, [data / "train.bin"])
        self.assertEqual(state.file_groups, [{"train.bin": 2050}])

    def test_rank_zero_error_reaches_all_ranks(self):
        env = replace(local_env(self.tmp), rank=1, world_size=2)

        with (
            patch(
                "infm_sota2.pretrain._broadcast_json",
                return_value="Missing or resized training file: train.bin",
            ),
            self.assertRaisesRegex(ValueError, "train.bin"),
        ):
            shared_training_files(RunState(0, 0, 0, 0, "x"), self.tmp / "data", env)

    @slow
    def test_ranks_share_file_list_without_numpy(self):
        # Am 20.12.2026 brach der Hauptlauf auf DACHS auf Rang 1 bis 7 mit
        # "Numpy is not available" ab. Hier sieht Rang 1 andere Dateien als
        # Rang 0 und muss trotzdem dessen Liste bekommen.
        for rank, name in ((0, "train.bin"), (1, "a.bin")):
            (self.tmp / f"rank{rank}").mkdir()
            write_bin(self.tmp / f"rank{rank}" / name, range(16))
        procs = [
            subprocess.Popen(
                [sys.executable, "-c", RANK_WITHOUT_NUMPY, str(rank), str(self.tmp)],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for rank in (0, 1)
        ]
        for proc in procs:
            out, err = proc.communicate(timeout=120)
            self.assertEqual(proc.returncode, 0, err)
            self.assertEqual(out.strip().splitlines()[-1], '["train.bin"]')

    def test_smoke_run_has_own_wandb_group(self):
        smoke = load_pretrain_config(CONFIGS / "smoke-pretrain.toml")
        main_run = load_pretrain_config(CONFIGS / "hauptlauf.toml")
        self.assertNotEqual(smoke.group, main_run.group)

    def test_budget_and_path(self):
        self.assertEqual(self.launch("--print-run-dir").strip(), str(self.folder))
        with self.assertRaisesRegex(ValueError, "available data"):
            self.launch("--tokens", "10_000")

    def test_main_run_config_loads(self):
        config = load_pretrain_config(CONFIGS / "hauptlauf.toml")
        self.assertEqual(
            total_steps(config.train.tokens, config.train.batch_size, config.seq_len),
            38_146,
        )

    def test_rejects_other_model_class(self):
        self.config.write_text(
            self.config.read_text(encoding="utf-8").replace("GPTModelV3", "GPTModelV2"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "model_class"):
            load_pretrain_config(self.config)

    def test_lr_corner_points(self):
        lr = partial(
            learning_rate, peak=3e-4, min_ratio=0.1, warmup=100, start=800, total=1000
        )
        self.assertAlmostEqual(lr(0), 3e-6)
        self.assertAlmostEqual(lr(99), 3e-4)
        self.assertAlmostEqual(lr(800), 3e-4)
        self.assertAlmostEqual(lr(900), 3e-4 * 0.55)
        self.assertAlmostEqual(lr(1000), 3e-5)

    def test_lr_takes_the_lower_of_warmup_and_decay(self):
        # Budget kleiner als der Warmup: Warmup-Faktor 0,56, Abfall-Faktor 0,325
        self.assertAlmostEqual(
            learning_rate(55, 3e-4, 0.1, 100, start=40, total=60), 3e-4 * 0.325
        )

    def test_decay_start_regular(self):
        self.assertEqual(decay_start(1000, 0.2, step=10, saved=None), 800)

    def test_smaller_budget_starts_decay_now(self):
        self.assertEqual(
            decay_start(1000, 0.2, step=900, saved=800 + 500), 900
        )  # gespeicherter Beginn lag noch vor uns

    def test_started_decay_stays_fixed(self):
        # kleineres Budget nach Beginn des Abfalls
        self.assertEqual(decay_start(950, 0.2, step=900, saved=800), 800)

    def test_accumulation_matches_one_big_micro_batch(self):
        # micro_batch_size 2 und 8 bei batch_size 8: gleicher Loss und gleiche
        # Gradientennorm vor dem Clipping. Gleiche Gewichte reichen nicht: AdamW
        # gleicht einen konstanten Faktor aus, ein fehlendes / accum fiele nicht auf.
        a = run_steps(
            self.tmp, micro_batch_size=2, steps=3, log_every=1, return_log=True
        )
        b = run_steps(
            self.tmp, micro_batch_size=8, steps=3, log_every=1, return_log=True
        )
        for step in (1, 2, 3):
            for key in ("train/loss", "train/grad_norm"):
                self.assertAlmostEqual(
                    a[step][key], b[step][key], places=5, msg=f"{key}, Schritt {step}"
                )

    def test_batch_size_must_split_evenly(self):
        with self.assertRaisesRegex(
            ValueError, r"batch_size 8 .* micro_batch_size 3 .* 1 GPU"
        ):
            run_steps(self.tmp, micro_batch_size=3, steps=1)

    def test_nan_loss_raises(self):
        with self.assertRaisesRegex(FloatingPointError, "Loss is nan"):
            run_steps(self.tmp, steps=2, poison_weights=True)

    def test_logs_lr_grad_norm_and_val(self):
        metrics = run_steps(
            self.tmp, steps=4, log_every=2, eval_every=4, return_log=True
        )
        self.assertEqual(
            sorted(metrics[2]),
            [
                "throughput/tokens_per_second",
                "tokens_seen",
                "train/grad_norm",
                "train/loss",
                "train/lr",
            ],
        )
        self.assertIn("val/loss", metrics[4])

    def test_returns_done_at_budget(self):
        self.assertEqual(
            run_steps(self.tmp, steps=None, budget_steps=3, return_reason=True), "done"
        )
