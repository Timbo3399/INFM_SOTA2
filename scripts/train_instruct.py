"""Instruction-Tuning mit SmolTalk über den bestehenden Trainingslauf.

Das Skript liest eine normale TOML-Datei für Modell, Training und Report, baut
statt der Trainingsdaten einen ``InstructSplits``-Datensatz und ruft ``train.run``
mit ``data=...`` auf. Ohne ``--data`` gilt ``data.instruct_files`` aus der
Konfiguration, mit ``--mini`` entsteht ein kleines JSONL im SmolTalk-Schema.

Beispiele::

    uv run python scripts/train_instruct.py \
        --config configs/smoke-cpu.toml --mini --seq-len 32
    uv run --with pyarrow python scripts/train_instruct.py \
        --config configs/smoltalk-small.toml --data smoltalk/data/all --limit 50000
    uv run --with pyarrow python scripts/train_instruct.py \
        --config configs/smoltalk-small-pretrained.toml --limit 50000
"""

import argparse
import getpass
import os
from dataclasses import replace
from pathlib import Path

from infm_sota2.config import RunConfig, load_config
from infm_sota2.env import Environment, destroy_distributed, init_distributed
from infm_sota2.instruct import (
    MINI_SMOLTALK_RATIOS,
    InstructSplits,
    check_source,
    write_mini_smoltalk,
)
from infm_sota2.train import PRETRAINED_FILE, REPO_DIR, run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python scripts/train_instruct.py",
        description="Instruction-Tuning mit SmolTalk oder einer JSONL im selben Schema",
    )
    parser.add_argument("--config", type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--mini",
        action="store_true",
        help="Mini-SmolTalk schreiben und ohne W&B trainieren",
    )
    source.add_argument(
        "--data",
        type=Path,
        help="JSONL/Parquet-Datei oder Ordner, relativ zu data/ oder absolut",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="nur Datenquelle und PyArrow prüfen, dann beenden",
    )
    parser.add_argument("--seq-len", type=_positive_int)
    parser.add_argument("--train-ratio", type=_positive_float)
    parser.add_argument("--val-ratio", type=_positive_float)
    parser.add_argument(
        "--limit",
        type=_positive_int,
        help="höchstens so viele Beispiele je Trainings- und Testquelle",
    )
    parser.add_argument("--name", help="Name des Laufs statt config.name")
    parser.add_argument(
        "--group", help="W&B-Gruppe und Ergebnisordner statt config.group"
    )
    parser.add_argument(
        "--init", type=Path, help="Gewichte aus einem eigenen Checkpoint"
    )
    args = parser.parse_args(argv)
    if args.init is not None and not args.init.is_file():
        raise FileNotFoundError(args.init)

    config = load_config(args.config)
    env = Environment.detect(smoke_test=args.mini)
    if not args.mini and args.data is None and config.data.instruct_files is None:
        parser.error("--config needs data.instruct_files or pass --data")
    path = _data_path(args, config, env)
    seq_len = config.data.seq_len if args.seq_len is None else args.seq_len
    train_ratio = (
        config.data.train_ratio if args.train_ratio is None else args.train_ratio
    )
    val_ratio = config.data.val_ratio if args.val_ratio is None else args.val_ratio
    if args.mini:
        if train_ratio is None:
            train_ratio = MINI_SMOLTALK_RATIOS[0]
        if val_ratio is None:
            val_ratio = MINI_SMOLTALK_RATIOS[1]
    if train_ratio is None or val_ratio is None:
        parser.error(
            "--config needs data.train_ratio and data.val_ratio or pass "
            "--train-ratio and --val-ratio"
        )
    context_length = config.model["context_length"]
    assert isinstance(context_length, int)  # load_config hat den Typ geprüft
    if seq_len > context_length:
        raise ValueError(
            f"--seq-len {seq_len} is longer than model.context_length {context_length}"
        )
    if args.check:
        train_files, test_files = check_source(path)
        if config.start_from_pretrained:
            # Der Slurm-Job soll fehlende GPT-2-Gewichte vor torchrun melden.
            weights = env.data_dir / PRETRAINED_FILE
            if not weights.is_file():
                raise FileNotFoundError(
                    f"{weights} not found. Download it on the login node with "
                    "`slurm/setup.sh` or see docs/instruct-quickstart.md."
                )
        print(f"ok: {path} ({train_files} train, {test_files} test)")
        return

    data = InstructSplits.from_path(
        path,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seq_len=seq_len,
        seed=config.seed,
        max_examples=args.limit,
    )
    config = replace(
        config,
        name=config.name if args.name is None else args.name,
        group=config.group if args.group is None else args.group,
        data=replace(
            config.data,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            instruct_files=_record_path(path, env),
            seq_len=seq_len,
        ),
    )

    if env.rank == 0:
        sizes = ", ".join(
            f"{split} {len(dataset)}" for split, dataset in data.datasets.items()
        )
        print(f"Daten: {path} ({sizes})")
    init_distributed(env)
    try:
        run(
            config,
            env,
            getpass.getuser(),
            os.environ.get("SLURM_JOB_ID"),
            REPO_DIR,
            data=data,
            init_checkpoint=args.init,
        )
    finally:
        destroy_distributed(env)


def _data_path(args: argparse.Namespace, config: RunConfig, env: Environment) -> Path:
    """Mini-Datei schreiben oder ``--data``/``data.instruct_files`` auflösen."""
    if args.mini:
        return env.data_dir / write_mini_smoltalk(env.data_dir)
    if args.data is not None:
        path = args.data
    else:
        assert config.data.instruct_files is not None
        path = Path(config.data.instruct_files)
    path = path.expanduser()
    return path if path.is_absolute() else env.data_dir / path


def _record_path(path: Path, env: Environment) -> str:
    """Im Ergebnis steht der Pfad relativ zu ``data/``, wenn er dort liegt."""
    try:
        return str(path.resolve().relative_to(env.data_dir.resolve()))
    except ValueError:
        return str(path)


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {number}")
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError(f"must be positive, got {number}")
    return number


if __name__ == "__main__":
    main()
