"""Persist training results as JSON."""

import json
import subprocess
from pathlib import Path


def result_path(
    base_dir: Path, user: str, group: str, label: str, job_id: str | None
) -> Path:
    """Ohne Job-ID, also außerhalb von Slurm, endet der Name auf ``-local.json``."""
    name = f"{label}-job{job_id}.json" if job_id is not None else f"{label}-local.json"
    return base_dir / "results" / "week06" / user / group / name


def write_result(path: Path, record: dict[str, object]) -> None:
    """Schreibt ``record`` als JSON und überschreibt nie eine vorhandene Datei."""
    text = json.dumps(record, indent=2, ensure_ascii=False)  # vor dem Öffnen
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(text + "\n")


def git_commit(repo_dir: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None
