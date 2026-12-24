"""Tests für die Shell-Skripte in slurm/ und die Konfigurationen in configs/.

Die Jobs laufen erst auf dem Cluster. Hier wird geprüft, was ohne Slurm geht: die
Syntax, dass kein Name und kein Pfad einer Person darin steht, und das Verhalten
von common.sh und setup.sh mit nachgebauten Befehlen (scontrol, uv, curl).
Unter Windows fehlt bash, dort werden diese Tests übersprungen.
"""

import contextlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tomllib
import unittest
from pathlib import Path

from tests.helpers import slow

ROOT = Path(__file__).resolve().parent.parent
SLURM = ROOT / "slurm"
CONFIGS = ROOT / "configs"

needs_bash = unittest.skipIf(
    os.name == "nt" or shutil.which("bash") is None, "braucht bash"
)

# Ein Pfad unter /home, ein @ außer in den Bash-Formen $@ und [@],
# oder ein Benutzername wie auf DACHS (of_ und das HSO-Kürzel)
PERSONAL = re.compile(r"/home/|(?<![$\[])@|\bof_[a-z]")

# Nachgebautes uv: protokolliert jeden Aufruf und schreibt beim Aufruf des
# Mini-Buchs mit dem echten Paket das Mini-Buch. Sonst lädt und installiert es
# nichts.
FAKE_UV = """#!/bin/bash
echo "UV_NO_DEV=${UV_NO_DEV:-} $*" >> "$CALL_LOG"
case "$1" in
  --version) echo "uv ${FAKE_UV_VERSION:-0.13.9} (fake)" ;;
  run)
    if [[ "$*" == "run python -m infm_sota2 mini-parquet "* ]]; then
      exec "$TEST_PYTHON" -m infm_sota2 mini-parquet "${@:6}"
    fi ;;
esac
"""

# Nachgebautes curl: protokolliert und scheitert, als gäbe es kein Netz
FAKE_CURL = """#!/bin/bash
echo "curl $*" >> "$CALL_LOG"
exit 1
"""


def write_executable(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)


def run_bash(
    args: list[str], env: dict[str, str], cwd: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", *args],
        env=env,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


class ScriptFilesTest(unittest.TestCase):
    @needs_bash
    def test_shell_scripts_have_valid_syntax(self):
        scripts = sorted([*SLURM.glob("*.sh"), *SLURM.glob("*.sbatch")])
        self.assertTrue(scripts, f"no shell scripts in {SLURM}")
        for script in scripts:
            with self.subTest(script=script.name):
                result = run_bash(["-n", str(script)], dict(os.environ), ROOT)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_scripts_name_nobody(self):
        files = sorted(SLURM.iterdir())
        if CONFIGS.is_dir():
            files += sorted(CONFIGS.iterdir())
        for path in files:
            with self.subTest(file=str(path.relative_to(ROOT))):
                match = PERSONAL.search(path.read_text(encoding="utf-8"))
                self.assertIsNone(match, match and match.group())

    def test_search_array_matches_grid(self):
        job = (SLURM / "search.sbatch").read_text(encoding="utf-8")
        with (CONFIGS / "search.toml").open("rb") as file:
            search = tomllib.load(file)["search"]

        match = re.search(r"^#SBATCH --array=0-(\d+)%\d+$", job, re.MULTILINE)

        assert match is not None, "keine Zeile #SBATCH --array=0-N%M"
        size = len(search["learning_rates"]) * len(search["batch_sizes"])
        self.assertEqual(int(match.group(1)), size - 1)

    def test_jobs_stop_all_tasks_when_one_fails(self):
        # Sonst warten die anderen Knoten im all_reduce bis zum NCCL-Timeout
        for job in sorted(SLURM.glob("*.sbatch")):
            for line in job.read_text(encoding="utf-8").splitlines():
                if line.lstrip().startswith("srun "):
                    with self.subTest(job=job.name, line=line):
                        self.assertIn("--kill-on-bad-exit=1", line)

    def test_setup_download_command_imports(self):
        # Den Befehl für die GPT-2-Gewichte kopiert man aus der Ausgabe von
        # setup.sh und führt ihn auf dem Login-Knoten aus
        setup = (SLURM / "setup.sh").read_text(encoding="utf-8")
        line = next(line for line in setup.splitlines() if "download_weights(" in line)
        start = line.index("from infm_sota2")
        statement = line[start : line.index(";", start)]

        exec(statement, {})

    def test_setup_creates_logs_folder(self):
        setup = (SLURM / "setup.sh").read_text(encoding="utf-8")
        self.assertIn("mkdir -p logs", setup)


@needs_bash
class CommonTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clone = Path(self.tmp.name)
        fake_bin = self.clone / "fake-bin"
        fake_bin.mkdir()
        # scontrol gibt die Knoten des Jobs aus, einen pro Zeile
        write_executable(
            fake_bin / "scontrol", "#!/bin/bash\nprintf 'node07\\nnode08\\n'\n"
        )
        self.env = {
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.clone / "home"),
            "SLURM_JOB_ID": "123456",
            "SLURM_JOB_NODELIST": "node[07-08]",
            "SLURM_NNODES": "2",
            "SLURM_CPUS_PER_TASK": "16",
        }
        self.env.pop("NCCL_DEBUG", None)

    def tearDown(self):
        self.tmp.cleanup()

    def make_venv(self) -> None:
        venv = self.clone / ".venv" / "bin"
        venv.mkdir(parents=True)
        (venv / "activate").write_text("VENV_TEST=aktiv\n", encoding="utf-8")

    def source_common(self) -> subprocess.CompletedProcess[str]:
        script = (
            f'set -euo pipefail; source "{SLURM / "common.sh"}"; '
            'echo "$UV_NO_DEV|$TIKTOKEN_CACHE_DIR|${VENV_TEST:-}'
            '|$MASTER_ADDR|$MASTER_PORT|$SRUN_CPUS_PER_TASK|${NCCL_DEBUG:-}"'
        )
        return run_bash(["-c", script], self.env, self.clone)

    def test_common_sets_job_environment(self):
        self.make_venv()

        result = self.source_common()

        self.assertEqual(result.returncode, 0, result.stderr)
        cache = f"{self.env['HOME']}/.cache/tiktoken"
        # Port 20000 + 123456 % 20000. srun übernimmt --cpus-per-task seit
        # Slurm 22.05 nicht mehr vom Job, NCCL meldet ab zwei Knoten das Netz.
        self.assertEqual(result.stdout.strip(), f"1|{cache}|aktiv|node07|23456|16|INFO")

    def test_common_on_one_node_leaves_nccl_quiet(self):
        self.make_venv()
        self.env["SLURM_NNODES"] = "1"

        result = self.source_common()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(result.stdout.strip().endswith("|16|"), result.stdout)

    def test_common_without_venv_points_to_setup(self):
        result = self.source_common()

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("slurm/setup.sh", result.stderr)


@needs_bash
class SetupTest(unittest.TestCase):
    """setup.sh in einem nachgebauten Klon, aufgerufen von außerhalb des Klons."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.clone = self.base / "clone"
        (self.clone / "slurm").mkdir(parents=True)
        shutil.copy(SLURM / "setup.sh", self.clone / "slurm" / "setup.sh")
        fake_bin = self.base / "fake-bin"
        fake_bin.mkdir()
        write_executable(fake_bin / "uv", FAKE_UV)
        write_executable(fake_bin / "curl", FAKE_CURL)
        self.home = self.base / "home"
        self.home.mkdir()
        self.calls = self.base / "calls.txt"
        # Eigene Umgebung statt os.environ: W&B- und Datenvariablen der Person,
        # die die Tests ausführt, dürfen das Ergebnis nicht ändern
        self.env = {
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(self.home),
            "CALL_LOG": str(self.calls),
            "TEST_PYTHON": sys.executable,
        }

    def tearDown(self):
        self.tmp.cleanup()

    def run_setup(self, **extra: str) -> subprocess.CompletedProcess[str]:
        script = str(self.clone / "slurm" / "setup.sh")
        return run_bash([script], {**self.env, **extra}, self.base)

    @slow
    def test_setup_without_weights_is_ready_for_smoke_run(self):
        result = self.run_setup()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.clone / "data" / "smoke-train.parquet").is_file())
        self.assertTrue((self.clone / "logs").is_dir())
        calls = self.calls.read_text("utf-8")
        self.assertIn("UV_NO_DEV=1 sync --no-dev --locked", calls)
        self.assertIn("run python -m infm_sota2 mini-parquet data\n", calls)
        self.assertIn("Parquet-Dateien", result.stdout)
        self.assertIn("download_weights", result.stdout)
        self.assertIn("export WANDB_MODE=disabled", result.stdout)
        self.assertIn("bereit für den Smoke-Lauf", result.stdout)

    @slow
    def test_setup_with_weights_and_wandb_is_ready_for_smoke_run(self):
        data = self.clone / "data"
        data.mkdir()
        (data / "gpt2-small-124M.pth").write_bytes(b"")
        netrc = "machine api.wandb.ai\n  login user\n  password key\n"
        (self.home / ".netrc").write_text(netrc, encoding="utf-8")

        result = self.run_setup()

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("fehlt", result.stdout)
        self.assertIn("ok     GPT-2-Gewichte", result.stdout)
        self.assertIn("ok     W&B angemeldet", result.stdout)
        self.assertIn("bereit für den Smoke-Lauf", result.stdout)

    @slow
    def test_setup_uses_sota2_data_dir(self):
        shared = self.base / "shared-data"

        result = self.run_setup(SOTA2_DATA_DIR=str(shared), WANDB_MODE="disabled")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((shared / "smoke-train.parquet").is_file())
        self.assertFalse((self.clone / "data").exists())
        self.assertNotIn("W&B-Login", result.stdout)

    def test_setup_installs_uv_when_too_old(self):
        result = self.run_setup(FAKE_UV_VERSION="0.12.3")

        # Das nachgebaute curl scheitert, setup.sh bricht vor uv sync ab
        self.assertNotEqual(result.returncode, 0)
        calls = self.calls.read_text("utf-8")
        self.assertIn("curl -LsSf https://astral.sh/uv/install.sh", calls)
        self.assertNotIn("sync", calls)


@needs_bash
class JobScriptTest(unittest.TestCase):
    """Ein Jobskript, das außerhalb des Klons abgeschickt wurde, startet nichts."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.foreign = base / "kein-klon"
        self.foreign.mkdir()
        fake_bin = base / "fake-bin"
        fake_bin.mkdir()
        self.calls = base / "calls.txt"
        for command in ("srun", "nvidia-smi", "scontrol"):
            write_executable(
                fake_bin / command, f'#!/bin/bash\necho "{command} $*" >> "$CALL_LOG"\n'
            )
        self.env = {
            **os.environ,
            "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}",
            "CALL_LOG": str(self.calls),
            "SLURM_SUBMIT_DIR": str(self.foreign),
            "SLURM_JOB_ID": "1",
            "SLURM_JOB_NODELIST": "node01",
            "SLURM_NNODES": "1",
            "SLURM_CPUS_PER_TASK": "16",
            "SLURM_GPUS_ON_NODE": "1",
        }

    def tearDown(self):
        self.tmp.cleanup()

    def test_pretrain_refuses_foreign_directory(self):
        result = run_bash([str(SLURM / "pretrain.sbatch")], self.env, self.foreign)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("kein Klon", result.stderr)

    def test_preparation_refuses_foreign_directory(self):
        result = run_bash(
            [str(SLURM / "prepare-tokens.sbatch")], self.env, self.foreign
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("kein Klon", result.stderr)

    def test_check_job_refuses_foreign_directory(self):
        result = run_bash([str(SLURM / "check.sbatch")], self.env, self.foreign)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Klon", result.stderr)
        self.assertFalse(self.calls.exists(), "srun oder nvidia-smi wurde aufgerufen")

    def test_train_job_refuses_foreign_directory(self):
        job = [str(SLURM / "train.sbatch"), "--config", "configs/smoke.toml"]

        result = run_bash(job, self.env, self.foreign)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Klon", result.stderr)
        self.assertFalse(self.calls.exists(), "srun wurde aufgerufen")

    def test_search_job_refuses_foreign_directory(self):
        result = run_bash([str(SLURM / "search.sbatch")], self.env, self.foreign)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Klon", result.stderr)
        self.assertFalse(self.calls.exists(), "srun wurde aufgerufen")

    def test_train_instruct_job_refuses_foreign_directory(self):
        result = run_bash(
            [str(SLURM / "train_instruct.sbatch")], self.env, self.foreign
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Klon", result.stderr)
        self.assertFalse(self.calls.exists(), "srun wurde aufgerufen")


@needs_bash
class PretrainChainTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        (self.base / "pyproject.toml").touch()
        (self.base / "slurm").mkdir()
        for name in ("common.sh", "pretrain.sbatch"):
            shutil.copy(SLURM / name, self.base / "slurm")
        activate = self.base / ".venv/bin/activate"
        activate.parent.mkdir(parents=True)
        activate.touch()
        self.log = self.base / "calls"
        self.log.touch()
        for name, cmd in {
            "python": 'echo "$RUN_DIR"',
            "scontrol": "echo node01",
            "squeue": "if [[ $* == *%e ]]; then echo 2026-12-20T12:00:00; "
            "else echo 3-00:00:00; fi",
            "srun": 'echo "srun $*" >> calls; '
            "[[ $FAKE_SRUN == done ]] && touch DONE; "
            '[[ $FAKE_SRUN == stop ]] && touch STOP; exit "$FAKE_RC"',
            "sbatch": 'echo "SOTA2_CHAIN_JOB=$SOTA2_CHAIN_JOB sbatch $*" >> calls',
        }.items():
            write_executable(self.base / name, "#!/bin/bash\n" + cmd + "\n")

    def job(self, rc=0, **extra):
        env = dict(
            os.environ,
            PATH=str(self.base) + ":" + os.environ["PATH"],
            TZ="UTC",
            SLURM_SUBMIT_DIR=str(self.base),
            RUN_DIR=str(self.base),
            SLURM_JOB_ID="42",
            SLURM_NNODES="2",
            SLURM_JOB_NODELIST="node01",
            SLURM_GPUS_ON_NODE="4",
            SLURM_JOB_PARTITION="gpu_h100",
            SLURM_CPUS_PER_TASK="96",
            SOTA2_MAIL="",
            FAKE_RC=str(rc),
            FAKE_SRUN="",
            SOTA2_STOP_MINUTES="",
            SOTA2_CHAIN_JOB="1",
        )
        result = run_bash(
            ["slurm/pretrain.sbatch", "--config", "configs/hauptlauf.toml"],
            env | extra,
            self.base,
        )
        self.assertEqual(result.returncode, rc, result.stderr)
        self.stdout = result.stdout
        return self.log.read_text()

    def test_successor(self):
        calls = self.job()
        self.assertEqual(calls.count(" sbatch --"), 1)
        for part in [
            "--dependency=afterany:42",
            "--partition=gpu_h100",
            "--nodes=2",
            "--gres=gpu:4",
            "--cpus-per-task=96",
            "--time=3-00:00:00",
            "--config configs/hauptlauf.toml",
            "SOTA2_CHAIN_JOB=2",
            "--resume auto",
            "--stop-at 1797766800",
        ]:
            self.assertIn(part, calls)
        self.assertNotIn("--mail-user", calls)

    def test_overrides(self):
        calls = self.job(
            SOTA2_MAIL="team", SLURM_MEM_PER_NODE="512", SOTA2_STOP_MINUTES="5"
        )
        for part in ("--mail-user=team", "--mem=512M", "--stop-at 1797767700"):
            self.assertIn(part, calls)

    def test_stop(self):
        (self.base / "STOP").touch()
        self.assertEqual(self.job(), "")
        self.assertIn("Angehalten (STOP)", self.stdout)

    def test_done_at_start(self):
        (self.base / "DONE").touch()
        self.assertEqual(self.job(), "")
        self.assertIn("Fertig (Budget erreicht)", self.stdout)

    def test_stop_during_run(self):
        calls = self.job(FAKE_SRUN="stop")
        self.assertIn("srun", calls)
        self.assertNotIn("sbatch", calls)

    def test_done(self):
        self.assertNotIn("sbatch", self.job(FAKE_SRUN="done"))

    def test_error(self):
        self.assertNotIn("sbatch", self.job(rc=1))

    def test_limit(self):
        self.assertNotIn("sbatch", self.job(SOTA2_CHAIN_JOB="5"))
        self.assertIn("Nach fünf Jobs", self.stdout)


@needs_bash
class InstructJobTest(unittest.TestCase):
    """Fehlt die Datei für --init, nennt der Job sie statt PyArrow und SmolTalk."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        (self.base / "pyproject.toml").touch()
        (self.base / "slurm").mkdir()
        for name in ("common.sh", "train_instruct.sbatch"):
            shutil.copy(SLURM / name, self.base / "slurm")
        activate = self.base / ".venv/bin/activate"
        activate.parent.mkdir(parents=True)
        activate.touch()
        for name, cmd in {
            # Die echte Prüfung scheitert an der fehlenden Datei
            "python": "exit 1",
            "scontrol": "echo node01",
            "srun": "exit 0",
        }.items():
            write_executable(self.base / name, "#!/bin/bash\n" + cmd + "\n")
        self.env = dict(
            os.environ,
            PATH=str(self.base) + ":" + os.environ["PATH"],
            SLURM_SUBMIT_DIR=str(self.base),
            SLURM_JOB_ID="42",
            SLURM_NNODES="1",
            SLURM_JOB_NODELIST="node01",
            SLURM_GPUS_ON_NODE="4",
            SLURM_CPUS_PER_TASK="16",
        )

    def check(self, *args):
        result = run_bash(
            ["slurm/train_instruct.sbatch", "--config", "configs/x.toml", *args],
            self.env,
            self.base,
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("fehlt.pt", result.stderr)
        self.assertNotIn("pyarrow", result.stderr)

    def test_missing_init_file_is_named(self):
        self.check("--init", "fehlt.pt")

    def test_missing_init_file_with_equals_sign(self):
        self.check("--init=fehlt.pt")


@needs_bash
class InstructWaitTest(unittest.TestCase):
    """Mit SOTA2_WAIT_FOR_DONE=1 rechnet das Instruct-Tuning erst nach DONE."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        (self.base / "pyproject.toml").touch()
        (self.base / "slurm").mkdir()
        for name in ("common.sh", "train_instruct.sbatch"):
            shutil.copy(SLURM / name, self.base / "slurm")
        activate = self.base / ".venv/bin/activate"
        activate.parent.mkdir(parents=True)
        activate.touch()
        self.run_dir = self.base / "hauptlauf"
        self.run_dir.mkdir()
        (self.run_dir / "last.pt").touch()
        self.log = self.base / "calls"
        self.log.touch()
        for name, cmd in {
            "python": 'echo "python $*" >> calls',
            "scontrol": 'if [[ $1 == show && $2 == job ]]; then echo "   '
            'MailUser=$FAKE_MAIL_USER MailType=$FAKE_MAIL_TYPE"; else echo node01; fi',
            "squeue": "if [[ $* == *%l* ]]; then echo 1-00:00:00; "
            'else printf "$FAKE_QUEUE"; fi',
            "srun": 'echo "srun $*" >> calls',
            "sbatch": 'echo "SOTA2_WAIT_FOR_DONE=$SOTA2_WAIT_FOR_DONE '
            'sbatch $*" >> calls',
        }.items():
            write_executable(self.base / name, "#!/bin/bash\n" + cmd + "\n")

    def job(self, rc=0, init=True, **extra):
        env = dict(
            os.environ,
            PATH=str(self.base) + ":" + os.environ["PATH"],
            SLURM_SUBMIT_DIR=str(self.base),
            SLURM_JOB_ID="42",
            SLURM_NNODES="8",
            SLURM_JOB_NODELIST="node01",
            SLURM_GPUS_ON_NODE="1",
            SLURM_JOB_PARTITION="gpu1",
            SLURM_CPUS_PER_TASK="16",
            SLURM_MEM_PER_NODE="65536",
            USER="tester",
            SOTA2_WAIT_FOR_DONE="1",
            FAKE_QUEUE="",
            FAKE_MAIL_USER="team",
            FAKE_MAIL_TYPE="END,FAIL",
        )
        args = ["slurm/train_instruct.sbatch", "--config", "configs/x.toml"]
        if init:
            args += ["--init", str(self.run_dir / "last.pt")]
        result = run_bash(args, env | extra, self.base)
        self.assertEqual(result.returncode, rc, result.stderr)
        self.stdout, self.stderr = result.stdout, result.stderr
        return self.log.read_text()

    def test_without_done_queues_behind_pretraining(self):
        calls = self.job(FAKE_QUEUE="77\\n78\\n")
        self.assertEqual(len(calls.splitlines()), 1, calls)
        for part in [
            "SOTA2_WAIT_FOR_DONE=1 sbatch",
            "--dependency=afterok:77:78",
            "--kill-on-invalid-dep=yes",
            "--partition=gpu1",
            "--nodes=8",
            "--gres=gpu:1",
            "--cpus-per-task=16",
            "--time=1-00:00:00",
            "--mem=65536M",
            "--mail-type=END,FAIL",
            "--mail-user=team",
            f"{self.base}/slurm/train_instruct.sbatch --config configs/x.toml",
            f"--init {self.run_dir}/last.pt",
        ]:
            self.assertIn(part, calls)
        self.assertNotIn("srun", calls)
        self.assertNotIn("python", calls)
        self.assertIn("wartet jetzt auf Job 77:78", self.stdout)

    def test_without_mail_passes_none_on(self):
        calls = self.job(FAKE_QUEUE="77\\n", FAKE_MAIL_TYPE="NONE")
        self.assertIn("--dependency=afterok:77 ", calls)
        self.assertNotIn("--mail", calls)

    def test_with_done_trains(self):
        (self.run_dir / "DONE").touch()
        calls = self.job(FAKE_QUEUE="77\\n")
        self.assertIn("python scripts/train_instruct.py --check", calls)
        self.assertIn("srun", calls)
        self.assertNotIn("sbatch", calls)

    def test_broken_chain_fails(self):
        calls = self.job(rc=1)
        self.assertIn("abgerissen", self.stderr)
        self.assertEqual(calls, "")

    def test_without_wait_trains_as_before(self):
        calls = self.job(FAKE_QUEUE="77\\n", SOTA2_WAIT_FOR_DONE="")
        self.assertIn("srun", calls)
        self.assertNotIn("sbatch", calls)

    def test_wait_needs_init(self):
        self.job(rc=1, init=False)
        self.assertIn("braucht --init", self.stderr)


@needs_bash
class WandbLiveTest(unittest.TestCase):
    """Pro neuem Ordner in wandb/ genau ein Live-Sync, alte bleiben unberührt."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        (self.base / "slurm").mkdir()
        shutil.copy(SLURM / "wandb-live.sh", self.base / "slurm")
        (self.base / ".venv/bin").mkdir(parents=True)
        self.calls = self.base / "calls"
        # Ein Live-Sync läuft lange, so wie der echte während eines Jobs
        write_executable(
            self.base / ".venv/bin/wandb",
            '#!/bin/bash\necho "$WANDB_MODE $*" >> "$CALL_LOG"\nsleep 30\n',
        )
        (self.base / "wandb/offline-run-alt").mkdir(parents=True)
        self.env = dict(os.environ, SOTA2_WANDB_POLL="0.1", CALL_LOG=str(self.calls))

    def start(self) -> subprocess.Popen[bytes]:
        process = subprocess.Popen(
            ["bash", "slurm/wandb-live.sh"],
            cwd=self.base,
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.addCleanup(self.kill_group, process)
        return process

    @staticmethod
    def kill_group(process: subprocess.Popen[bytes]) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()

    def lines(self, count: int) -> list[str]:
        """Wartet, bis ``count`` Aufrufe protokolliert sind, höchstens 10 Sekunden."""
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if self.calls.exists():
                lines = self.calls.read_text(encoding="utf-8").splitlines()
                if len(lines) >= count:
                    return lines
            time.sleep(0.05)
        self.fail(f"nach 10 Sekunden keine {count} Aufrufe")

    def test_one_live_sync_per_new_folder(self):
        watcher = self.start()
        time.sleep(0.5)
        (self.base / "wandb/offline-run-neu").mkdir()
        self.assertEqual(
            self.lines(1), ["online beta sync --live --yes wandb/offline-run-neu"]
        )
        second = run_bash(["slurm/wandb-live.sh"], self.env, self.base)
        self.assertEqual(second.returncode, 1)
        self.assertIn("läuft schon", second.stderr)
        # Der Sync läuft weiter, hält aber die Sperre nicht
        watcher.terminate()
        watcher.wait()
        (self.base / "wandb/offline-run-spaeter").mkdir()
        self.start()
        lines = self.lines(2)
        time.sleep(0.5)
        self.assertEqual(self.calls.read_text(encoding="utf-8").splitlines(), lines)
        self.assertEqual(
            lines[1], "online beta sync --live --yes wandb/offline-run-spaeter"
        )
