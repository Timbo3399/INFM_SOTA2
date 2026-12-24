"""Test, dass ``serve`` aus TOML und Checkpoint eine API-Engine baut."""

import io
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import TestCase

import torch

from infm_sota2.api import ChatMessage, Finished, SamplingSettings
from infm_sota2.config import load_config
from infm_sota2.loop import save_checkpoint
from infm_sota2.model import MODEL_CLASSES, GPTModelV3
from infm_sota2.serve import load_engine

ROOT = Path(__file__).resolve().parents[1]
SMOKE_CPU = (ROOT / "configs" / "smoke-cpu.toml").read_text(encoding="utf-8")
# Wie in test_config: smoke-cpu.toml als kleines GPTModelV3
SMOKE_V3 = (
    SMOKE_CPU.replace("GPTModelV2", "GPTModelV3")
    .replace("drop_rate = 0.1", "head_dim = 16\nffn_dim = 64\nrope_theta = 10000.0")
    .replace("qkv_bias = true", "n_kv_heads = 1")
)


class LoadEngineTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def load(self, config_path: Path, **kwargs):
        config = load_config(config_path)
        model = MODEL_CLASSES[config.model_class](config.model)
        checkpoint = self.tmp / "model.pth"
        save_checkpoint(checkpoint, model, {"step": 3, "val_loss": 1.25})
        with redirect_stdout(io.StringIO()):
            return config, load_engine(
                config_path, checkpoint, device_name="cpu", **kwargs
            )

    def test_reads_checkpoint_and_generation_defaults(self):
        config, engine = self.load(ROOT / "configs" / "smoke-cpu.toml")

        self.assertEqual(engine.model_name, config.name)
        self.assertEqual(engine.context_length, config.model["context_length"])
        self.assertEqual(engine.defaults.temperature, config.generation.temperature)
        self.assertEqual(engine.defaults.top_k, config.generation.top_k)
        # max_new_tokens in [generation] gilt nur für den Report
        self.assertIsNone(engine.defaults.max_new_tokens)
        self.assertFalse(engine.model.training)
        self.assertEqual(next(engine.model.parameters()).dtype, torch.float32)

    def test_max_tokens_sets_the_default(self):
        _, engine = self.load(ROOT / "configs" / "smoke-cpu.toml", max_tokens=7)

        self.assertEqual(engine.defaults.max_new_tokens, 7)

    def test_bfloat16_keeps_rope_tables_in_float32(self):
        path = self.tmp / "smoke-v3.toml"
        path.write_text(SMOKE_V3, encoding="utf-8")
        _, engine = self.load(path, dtype_name="bfloat16")
        model = engine.model
        assert isinstance(model, GPTModelV3)

        self.assertTrue(all(p.dtype == torch.bfloat16 for p in model.parameters()))
        self.assertEqual(model.cos.dtype, torch.float32)
        self.assertIs(model.out_head.weight, model.tok_emb.weight)
        settings = SamplingSettings(
            max_new_tokens=4, temperature=0.0, top_p=1.0, top_k=None, stop=(), seed=None
        )
        prompt = engine.encode_messages([ChatMessage(role="user", content="Hi")])
        finished = list(engine.complete(prompt, settings))[-1]
        assert isinstance(finished, Finished)
        self.assertGreater(finished.completion_tokens, 0)
