import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from unittest import TestCase

from infm_sota2.config import load_config, with_grid
from infm_sota2.model import GPT2_LARGE_CONFIG, GPT2_MEDIUM_CONFIG

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
SMOKE_CPU = (CONFIGS / "smoke-cpu.toml").read_text(encoding="utf-8")
SEARCH = """
[search]
learning_rates = [1e-4, 3e-4, 1e-3, 3e-3]
batch_sizes = [8, 32, 128]
epochs = 1
"""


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
        self.assertIsNone(config.search)
        self.assertIsNone(config.data.max_chars)

    def test_every_config_file_loads(self):
        paths = sorted(CONFIGS.glob("*.toml"))
        self.assertGreaterEqual(len(paths), 3)
        for path in paths:
            with self.subTest(config=path.name):
                load_config(path)

    def test_smoltalk_config_points_to_parquet_folder(self):
        config = load_config(CONFIGS / "smoltalk-small.toml")

        self.assertEqual(config.data.file, "smoltalk/data/all")
        self.assertEqual(config.group, "week6-instruct")
        self.assertEqual(config.data.seq_len, 256)

    # Der Warmstart-Schlüssel ist optional, bestehende Läufe bleiben beim Zufallsstart.
    def test_start_from_pretrained_defaults_to_false(self):
        self.assertFalse(load_config(CONFIGS / "smoke-cpu.toml").start_from_pretrained)

    def test_smoltalk_pretrained_config_starts_from_gpt2(self):
        config = load_config(CONFIGS / "smoltalk-small-pretrained.toml")

        self.assertTrue(config.start_from_pretrained)
        self.assertEqual(config.model["context_length"], 1024)
        self.assertEqual(config.data.seq_len, 512)

    def test_model_configs_match_constants(self):
        for file, expected in {
            "lotr-medium.toml": GPT2_MEDIUM_CONFIG,
            "lotr-large.toml": GPT2_LARGE_CONFIG,
        }.items():
            with self.subTest(config=file):
                model = load_config(CONFIGS / file).model
                self.assertEqual(model, {**expected, "context_length": 256})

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

    def test_unknown_values_are_named(self):
        cases = {
            "precision": ('precision = "bf16-mixed"', 'precision = "bf16"'),
            "model_class": ('model_class = "GPTModelV2"', 'model_class = "GPT"'),
        }
        for key, (old, new) in cases.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.load(self.changed(old, new))

    def test_model_needs_every_key_of_gpt2_config(self):
        with self.assertRaisesRegex(ValueError, "qkv_bias"):
            self.load(self.changed("qkv_bias = true\n", ""))

    def test_seq_len_longer_than_context_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "seq_len"):
            self.load(self.changed("seq_len = 32\n", "seq_len = 64\n"))

    def test_compile_backend_none_means_no_compile(self):
        text = self.changed('compile_backend = "eager"', 'compile_backend = "none"')

        self.assertIsNone(self.load(text).train.compile_backend)

    # Der Log-Schlüssel ist optional, ohne ihn loggt ein Lauf nur bei der Prüfung.
    def test_log_every_defaults_to_zero(self):
        self.assertEqual(self.load(SMOKE_CPU).train.log_every, 0)

    def test_log_every_can_be_set(self):
        text = self.changed("eval_every = 5\n", "eval_every = 5\nlog_every = 250\n")

        self.assertEqual(self.load(text).train.log_every, 250)

    def test_negative_log_every_is_an_error(self):
        text = self.changed("eval_every = 5\n", "eval_every = 5\nlog_every = -1\n")

        with self.assertRaisesRegex(ValueError, "log_every"):
            self.load(text)

    # Ohne den Schlüssel bleibt es bei einem Mikro-Batch pro Schritt.
    def test_grad_accum_steps_defaults_to_one(self):
        self.assertEqual(self.load(SMOKE_CPU).train.grad_accum_steps, 1)

    def test_grad_accum_steps_can_be_set(self):
        text = self.changed(
            "eval_every = 5\n", "eval_every = 5\ngrad_accum_steps = 4\n"
        )

        self.assertEqual(self.load(text).train.grad_accum_steps, 4)

    def test_grad_accum_steps_below_one_is_an_error(self):
        text = self.changed(
            "eval_every = 5\n", "eval_every = 5\ngrad_accum_steps = 0\n"
        )

        with self.assertRaisesRegex(ValueError, "grad_accum_steps"):
            self.load(text)

    def test_max_chars_table_is_optional(self):
        table = "\n[data.max_chars]\ntrain = 300\nval = 60\ntest = 60\n"
        text = self.changed("seq_len = 32\n", "seq_len = 32\n" + table)

        config = self.load(text)

        self.assertEqual(config.data.max_chars, {"train": 300, "val": 60, "test": 60})


class GridTest(ConfigTestCase):
    def test_grid_is_row_major(self):
        config = self.load(SMOKE_CPU + SEARCH)
        expected = {0: (1e-4, 8), 1: (1e-4, 32), 3: (3e-4, 8), 11: (3e-3, 128)}

        for index, (learning_rate, batch_size) in expected.items():
            with self.subTest(index=index):
                combination = with_grid(config, index)
                self.assertEqual(combination.train.learning_rate, learning_rate)
                self.assertEqual(combination.train.batch_size, batch_size)
                self.assertEqual(combination.train.epochs, 1)
        self.assertTrue(with_grid(config, 3).name.endswith("-lr0.0003-bs8"))

    def test_grid_index_out_of_range(self):
        with self.assertRaisesRegex(ValueError, "12"):
            with_grid(self.load(SMOKE_CPU + SEARCH), 12)
        with self.assertRaisesRegex(ValueError, "search"):
            with_grid(self.load(SMOKE_CPU), 0)


class JsonTest(ConfigTestCase):
    def test_settings_are_ready_for_json(self):
        # So landen alle Einstellungen in W&B und in der Ergebnisdatei
        record = json.loads(json.dumps(asdict(self.load(SMOKE_CPU + SEARCH))))

        self.assertEqual(record["train"]["learning_rate"], 1e-2)
        self.assertEqual(record["search"]["batch_sizes"], [8, 32, 128])


HUB = """
[data.huggingface]
path = "roneneldan/TinyStories"
split = "train[:100]"
text_column = "text"
"""
BOOK_KEYS = (
    'file = "mini-book.txt"  # schreibt bash slurm/setup.sh\n'
    'start_line = "PROLOGUE"\n'
    'end_line = "APPENDIX A"\n'
    'book_title = "THE BOOK OF TESTS"\n'
)


class HuggingFaceConfigTest(ConfigTestCase):
    def hub_config(self, table: str = HUB) -> str:
        """smoke-cpu.toml mit [data.huggingface] statt der Buchschlüssel."""
        text = self.changed(BOOK_KEYS, "")
        return text.replace("seq_len = 32\n", "seq_len = 32\n" + table, 1)

    def test_book_is_the_default(self):
        self.assertIsNone(self.load(SMOKE_CPU).data.huggingface)

    def test_hub_table_replaces_book_keys(self):
        config = self.load(self.hub_config())

        assert config.data.huggingface is not None
        self.assertEqual(config.data.huggingface.path, "roneneldan/TinyStories")
        self.assertEqual(config.data.huggingface.split, "train[:100]")
        self.assertIsNone(config.data.huggingface.name)
        self.assertEqual(config.data.file, "")

    def test_hub_name_can_be_set(self):
        config = self.load(self.hub_config(HUB + 'name = "default"\n'))

        assert config.data.huggingface is not None
        self.assertEqual(config.data.huggingface.name, "default")

    def test_hub_table_needs_its_keys(self):
        table = HUB.replace('text_column = "text"\n', "")

        with self.assertRaisesRegex(ValueError, "data.huggingface.text_column"):
            self.load(self.hub_config(table))

    def test_book_keys_stay_required_without_hub(self):
        with self.assertRaisesRegex(ValueError, "data.book_title"):
            self.load(self.changed('book_title = "THE BOOK OF TESTS"\n', ""))

    def test_tinystories_config_reads_from_hub(self):
        config = load_config(CONFIGS / "tinystories-small.toml")

        assert config.data.huggingface is not None
        self.assertEqual(config.data.huggingface.text_column, "text")
