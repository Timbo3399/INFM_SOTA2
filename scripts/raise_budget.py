"""Hebt das Budget eines pausierten Vortrainings an, ohne den Job neu abzuschicken.

``--tokens`` beim Abschicken (docs/hauptlauf.md, 2.7) kostet den Platz in der
Warteschlange. Dieses Skript ändert stattdessen das Budget in ``last.pt``, solange
kein Job rechnet und der Abfall der Lernrate noch nicht begonnen hat. Der nächste
Job liest es beim Start und legt den Abfall auf 80 % des neuen Budgets.

Reichen die Daten nicht, legt ``--second-pass`` vorher für jede Trainingsdatei
einen Link ``pass2-<Name>`` daneben. Der nächste Job hängt ihre Fenster an wie
neue Dateien, separat gemischt. Nach dem ersten Durchgang sieht das Training so
jedes Fenster ein zweites Mal, in neuer Reihenfolge. Die Validierung bleibt
``val.bin``, die nie im Training vorkommt.

Auf dem Login-Knoten im eigenen Klon, erst mit ``--dry-run``::

    .venv/bin/python scripts/raise_budget.py --config configs/hauptlauf.toml \
        --tokens 80_000_000_000 --second-pass --dry-run
"""

import argparse
import copy
import getpass
import os
import shutil
import subprocess
from pathlib import Path

import torch

from infm_sota2.env import Environment
from infm_sota2.pretrain import (
    RunState,
    config_differences,
    decay_start,
    load_pretrain_config,
    run_dir,
    total_steps,
)

PREFIX = "pass2-"


def running_jobs() -> list[str]:
    """IDs der eigenen laufenden Jobs ``sota2-pretrain``. Ohne Slurm keine."""
    if shutil.which("squeue") is None:
        return []
    command = ["squeue", "-u", getpass.getuser(), "-h", "--name=sota2-pretrain"]
    result = subprocess.run(
        [*command, "-t", "RUNNING", "-o", "%i"], capture_output=True, text=True
    )
    if result.returncode:
        raise SystemExit(f"squeue ging nicht: {result.stderr.strip()}")
    return result.stdout.split()


def windows(groups: list[dict[str, int]], seq_len: int) -> int:
    """Fenster wie in ``RunState.order`` und ``TokenWindows``."""
    return sum(
        max(0, (size // 2 - 1) // seq_len)
        for group in groups
        for size in group.values()
    )


def billions(tokens: int) -> str:
    return f"{tokens / 1e9:.1f}".replace(".", ",") + " Mrd."


def missing_links(state: RunState, data: Path) -> dict[str, str]:
    """Links für den zweiten Durchgang, die es noch nicht gibt: Link zu Datei."""
    links = {}
    for group in state.file_groups:
        for name in group:
            if name.startswith(PREFIX):
                continue
            link = data / (PREFIX + name)
            if link.is_symlink() and os.readlink(link) == name:
                continue
            if link.is_symlink() or link.exists():
                raise SystemExit(
                    f"{link} gibt es schon, aber nicht als Link auf {name}"
                )
            links[link.name] = name
    return links


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python scripts/raise_budget.py",
        description="Budget in last.pt anheben, solange die Kette pausiert",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--tokens", type=int, required=True, help="neues Budget")
    parser.add_argument(
        "--second-pass",
        action="store_true",
        help="vorher Links pass2-* für einen zweiten Durchgang anlegen",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="nur prüfen und anzeigen"
    )
    args = parser.parse_args(argv)
    config = load_pretrain_config(args.config)
    env = Environment.detect(smoke_test=True)
    folder = run_dir(env, config)
    path = folder / "last.pt"
    data = env.data_dir / config.tokens_dir
    s = config.train
    per_step = s.batch_size * config.seq_len

    if jobs := running_jobs():
        raise SystemExit(
            f"Job {', '.join(jobs)} rechnet gerade. Erst anhalten (docs/hauptlauf.md, "
            "2.6), sonst überschreibt er last.pt mit dem alten Budget."
        )
    if (folder / "DONE").exists():
        raise SystemExit(f"{folder / 'DONE'} liegt da, der Lauf ist fertig.")
    if not path.exists():
        raise SystemExit(f"{path} fehlt.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = checkpoint["metadata"]
    diff = config_differences(meta["config"], config.raw)
    if diff:
        raise SystemExit("Config passt nicht zu last.pt: " + ", ".join(diff))
    state = RunState(
        **{key: meta[key] for key in RunState.__annotations__ if key in meta}
    )
    seen = state.windows_seen * config.seq_len
    print(
        f"Stand: Schritt {state.step}, {billions(seen)} Tokens gesehen, "
        f"Budget {state.tokens}, Abfall ab Schritt {state.decay_start}"
    )
    if args.tokens <= state.tokens:
        raise SystemExit(f"Das neue Budget muss über {state.tokens} liegen.")
    # Wie in pretrain._restore: Danach rückte das Ende nach hinten und die
    # Lernrate spränge nach oben
    if state.decay_start <= state.step:
        raise SystemExit(
            f"Der Abfall hat bei Schritt {state.decay_start} begonnen. Das Budget "
            "lässt sich nur noch senken."
        )

    links = missing_links(state, data) if args.second_pass else {}
    probe = copy.deepcopy(state)
    try:
        probe.training_files(data)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    known = windows(state.file_groups, config.seq_len)
    planned = probe.file_groups[len(state.file_groups) :]
    if links:
        sizes = {link: (data / name).stat().st_size for link, name in links.items()}
        planned.append(sizes)
    available = (known + windows(planned, config.seq_len)) * config.seq_len
    if args.tokens > available:
        raise SystemExit(
            f"Die Daten reichen für {available} Tokens, nicht für {args.tokens}. "
            "Mit --second-pass kommt jede Trainingsdatei ein zweites Mal dazu."
        )
    total = total_steps(args.tokens, s.batch_size, config.seq_len)
    start = decay_start(total, s.decay_fraction, state.step, state.decay_start)
    print(
        f"Neu: Budget {args.tokens}, Abfall ab Schritt {start} "
        f"({billions(start * per_step)} Tokens), Ende bei Schritt {total}"
    )
    print(f"Daten: {billions(available)} Tokens")
    if planned:
        names = sum(len(group) for group in planned)
        print(
            f"Neu angehängt beim nächsten Start: {names} Dateien, "
            f"ab Schritt {known // s.batch_size} ({billions(known * config.seq_len)})"
        )
    if (folder / "STOP").exists():
        print(f"Hinweis: {folder / 'STOP'} liegt da, der nächste Job hält sofort an.")
    if args.dry_run:
        print("Nur geprüft (--dry-run), nichts geändert.")
        return

    for link, name in links.items():
        (data / link).symlink_to(name)
    if links:
        print(f"{len(links)} Links {PREFIX}* angelegt in {data}")
        # So, wie der nächste Job den Ordner liest
        check = copy.deepcopy(state)
        check.training_files(data)
        if windows(check.file_groups, config.seq_len) * config.seq_len != available:
            raise SystemExit("Die Links ergeben andere Daten als geplant.")
    meta["tokens"] = args.tokens
    tmp = path.with_name(path.name + ".budget.tmp")
    with tmp.open("wb") as file:
        torch.save(checkpoint, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if saved["metadata"]["tokens"] != args.tokens:
        raise SystemExit(f"{path} zeigt nach dem Schreiben nicht das neue Budget.")
    print(f"Gespeichert in {path}")
    if jobs := running_jobs():
        raise SystemExit(
            f"Achtung: Job {', '.join(jobs)} ist inzwischen gestartet. Steht in "
            f"seinem Log nicht „Budget {args.tokens} Tokens“, rechnet er mit dem "
            "alten Budget."
        )
    print(
        f"Der nächste Job beginnt mit „Fortgesetzt bei Schritt {state.step}, …, "
        f"Budget {args.tokens} Tokens“."
    )


if __name__ == "__main__":
    main()
