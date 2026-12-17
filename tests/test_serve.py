"""Test, dass ``serve`` aus TOML und Checkpoint eine API-Engine baut."""

import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import TestCase

from infm_sota2.config import load_config
from infm_sota2.loop import save_checkpoint
from infm_sota2.model import MODEL_CLASSES
from infm_sota2.serve import load_engine

ROOT = Path(__file__).resolve().parents[1]


class LoadEngineTest(TestCase):
    def test_reads_checkpoint_and_generation_defaults(self):
        config_path = ROOT / "configs" / "smoke-cpu.toml"
        config = load_config(config_path)
        model = MODEL_CLASSES[config.model_class](config.model)

        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "smoke.pth"
            save_checkpoint(checkpoint, model, {"step": 3, "val_loss": 1.25})
            with redirect_stdout(io.StringIO()):
                engine = load_engine(config_path, checkpoint, device_name="cpu")

        self.assertEqual(engine.model_name, config.name)
        self.assertEqual(engine.context_length, config.model["context_length"])
        self.assertEqual(engine.defaults.temperature, config.generation.temperature)
        self.assertEqual(engine.defaults.top_k, config.generation.top_k)
        self.assertEqual(
            engine.defaults.max_new_tokens, config.generation.max_new_tokens
        )
        self.assertFalse(engine.model.training)
