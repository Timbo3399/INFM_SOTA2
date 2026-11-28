import json
import tempfile
from pathlib import Path
from unittest import TestCase

from infm_sota2.cluster.results import (
    git_commit,
    result_path,
    write_result,
)

ROOT = Path(__file__).resolve().parent.parent


class ResultFileTest(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_result_path_layout(self):
        week = self.base / "results" / "week06" / "tester" / "week6-smoke"

        self.assertEqual(
            result_path(self.base, "tester", "week6-smoke", "smoke-gpus1", "42"),
            week / "smoke-gpus1-job42.json",
        )
        self.assertEqual(
            result_path(self.base, "tester", "week6-smoke", "smoke-gpus1", None),
            week / "smoke-gpus1-local.json",
        )

    def test_write_refuses_to_overwrite(self):
        path = self.base / "a" / "b.json"
        write_result(path, {"x": 1})

        with self.assertRaises(FileExistsError):
            write_result(path, {"x": 2})
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"x": 1})

    def test_unserializable_record_leaves_no_file(self):
        path = self.base / "kaputt.json"

        with self.assertRaises(TypeError):
            write_result(path, {"x": object()})
        self.assertFalse(path.exists())

    def test_git_commit_is_hex(self):
        commit = git_commit(ROOT)
        assert commit is not None
        self.assertRegex(commit, r"^[0-9a-f]{40}$")
