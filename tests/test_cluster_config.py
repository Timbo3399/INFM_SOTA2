import json
import tempfile
from pathlib import Path
from unittest import TestCase

from infm_sota2.cluster.config import (
    config_dict,
    load_config,
    run_label,
)

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
SMOKE_CPU = (CONFIGS / "smoke-cpu.toml").read_text(encoding="utf-8")


class ConfigTestCase(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def load(self, text: str):
        path = Path(self.tmp.name) / "config.toml"
        path.write_text(text, encoding="utf-8")
        return load_config(path)

    def changed(self, old: str, new: str) -> str:
        """smoke-cpu.toml mit genau einer Änderung."""
        self.assertEqual(SMOKE_CPU.count(old), 1, old)
        return SMOKE_CPU.replace(old, new)


class LoadConfigTest(ConfigTestCase):
    def test_loads_smoke_cpu_config(self):
        config = load_config(CONFIGS / "smoke-cpu.toml")

        self.assertEqual(config.name, "smoke-cpu")
        self.assertEqual(config.train.compile_backend, "eager")
        self.assertIs(config.train.fused_adamw, False)
        self.assertEqual(config.model["n_layers"], 2)
        self.assertIsNone(config.data.max_chars)

    def test_supported_config_files_load(self):
        legacy = {"lotr-small-search.toml", "lotr-small-week4.toml"}
        paths = sorted(
            path for path in CONFIGS.glob("*.toml") if path.name not in legacy
        )
        self.assertGreaterEqual(len(paths), 3)
        for path in paths:
            with self.subTest(config=path.name):
                load_config(path)

    def test_missing_key_is_named(self):
        with self.assertRaisesRegex(ValueError, "epochs"):
            self.load(self.changed("epochs = 2\n", ""))

    def test_unknown_key_is_named(self):
        text = self.changed("[train]\n", "[train]\nepoch = 2\n")

        with self.assertRaisesRegex(ValueError, r"unknown.*\bepoch\b"):
            self.load(text)

    def test_wrong_type_is_an_error(self):
        cases = {
            "batch_size": ("batch_size = 4", "batch_size = true"),
            "learning_rate": ("learning_rate = 1e-2\n", 'learning_rate = "4e-4"\n'),
        }
        for key, (old, new) in cases.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.load(self.changed(old, new))

    def test_integer_is_accepted_as_float(self):
        config = self.load(self.changed("grad_clip = 1.0\n", "grad_clip = 1\n"))

        self.assertEqual(config.train.grad_clip, 1.0)
        self.assertIsInstance(config.train.grad_clip, float)

    def test_unknown_precision_is_named(self):
        text = self.changed('precision = "bf16-mixed"', 'precision = "bf16"')
        with self.assertRaisesRegex(ValueError, "precision"):
            self.load(text)

    def test_unsupported_model_class_is_rejected(self):
        text = self.changed('model_class = "GPTModelV2"', 'model_class = "GPT"')
        with self.assertRaisesRegex(ValueError, "Only GPTModelV2 is supported"):
            self.load(text)

    def test_model_needs_every_key_of_gpt2_config(self):
        with self.assertRaisesRegex(ValueError, "qkv_bias"):
            self.load(self.changed("qkv_bias = true\n", ""))

    def test_seq_len_longer_than_context_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "seq_len"):
            self.load(self.changed("seq_len = 32\n", "seq_len = 64\n"))

    def test_compile_backend_none_means_no_compile(self):
        text = self.changed('compile_backend = "eager"', 'compile_backend = "none"')

        self.assertIsNone(self.load(text).train.compile_backend)

    def test_max_chars_table_is_optional(self):
        table = "\n[data.max_chars]\ntrain = 300\nval = 60\ntest = 60\n"
        text = self.changed("seq_len = 32\n", "seq_len = 32\n" + table)

        config = self.load(text)

        self.assertEqual(config.data.max_chars, {"train": 300, "val": 60, "test": 60})


class LabelTest(ConfigTestCase):
    def test_run_label_names_gpus(self):
        self.assertEqual(run_label(self.load(SMOKE_CPU), 2), "smoke-cpu-gpus2")

    def test_config_dict_is_ready_for_json(self):
        record = json.loads(json.dumps(config_dict(self.load(SMOKE_CPU))))

        self.assertEqual(record["train"]["learning_rate"], 1e-2)
