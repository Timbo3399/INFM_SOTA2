"""Instruction-Tuning mit SmolTalk über den bestehenden Trainingslauf.

Das Skript liest eine normale TOML-Datei für Modell, Training und Report, baut
statt der Buchdaten einen ``InstructSplits``-Datensatz und ruft ``train.run`` mit
``data=...`` auf. Die Daten kommen aus ``--data`` (lokale Dateien), ``--hub``
(direkt vom Hugging Face Hub), ``--mini`` (ein kleines JSONL im SmolTalk-Schema)
oder ohne Option aus der Konfiguration: ``[data.huggingface]``, sonst
``data.file``.

Beispiele::

    uv run python scripts/train_instruct.py \
        --config configs/smoke-cpu.toml --mini --seq-len 32
    uv run --with pyarrow python scripts/train_instruct.py \
        --config configs/smoltalk-small.toml --data smoltalk/data/all --limit 50000
    uv run --with pyarrow python scripts/train_instruct.py \
        --config configs/smoltalk-small-pretrained.toml --limit 50000
    uv run --with datasets python scripts/train_instruct.py \
        --config configs/smoltalk-small.toml --hub HuggingFaceTB/smoltalk \
        --hub-name all --limit 50000
"""

import argparse
import getpass
import os
from dataclasses import replace
from pathlib import Path

from infm_sota2.config import HuggingFaceSettings, RunConfig, load_config
from infm_sota2.data import datasets_module
from infm_sota2.env import Environment, destroy_distributed, init_distributed
from infm_sota2.instruct import InstructSplits, check_source, write_mini_smoltalk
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
    source.add_argument(
        "--hub",
        help="Datensatz auf dem Hugging Face Hub, z. B. HuggingFaceTB/smoltalk",
    )
    parser.add_argument(
        "--hub-name", help="Unterkonfiguration für --hub, bei SmolTalk z. B. all"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="nur Datenquelle und PyArrow bzw. datasets prüfen, dann beenden",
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
    args = parser.parse_args(argv)

    if args.hub_name is not None and args.hub is None:
        parser.error("--hub-name needs --hub")
    config = load_config(args.config)
    env = Environment.detect(smoke_test=args.mini)
    hub = _hub_settings(args, config)
    path = None if hub is not None else _data_path(args, config, env)
    seq_len = config.data.seq_len if args.seq_len is None else args.seq_len
    context_length = config.model["context_length"]
    assert isinstance(context_length, int)  # load_config hat den Typ geprüft
    if seq_len > context_length:
        raise ValueError(
            f"--seq-len {seq_len} is longer than model.context_length {context_length}"
        )
    if args.check:
        if hub is None:
            assert path is not None
            train_files, test_files = check_source(path)
            found = f"{path} ({train_files} train, {test_files} test)"
        else:
            # Aus dem Cache bzw. vom Hub; mit HF_HUB_OFFLINE=1 nur aus dem Cache.
            source = datasets_module().load_dataset(hub.path, hub.name, split=hub.split)
            found = f"{hub.path} {hub.split} ({len(source)} rows)"
        if config.start_from_pretrained:
            # Der Slurm-Job soll fehlende GPT-2-Gewichte vor torchrun melden.
            weights = env.data_dir / PRETRAINED_FILE
            if not weights.is_file():
                raise FileNotFoundError(
                    f"{weights} not found. Download it on the login node with "
                    "`slurm/setup.sh` or see docs/instruct-quickstart.md."
                )
        print(f"ok: {found}")
        return

    split_options = {
        "train_ratio": config.data.train_ratio
        if args.train_ratio is None
        else args.train_ratio,
        "val_ratio": config.data.val_ratio
        if args.val_ratio is None
        else args.val_ratio,
        "seq_len": seq_len,
        "seed": config.seed,
        "max_examples": args.limit,
    }
    if hub is None:
        assert path is not None
        data = InstructSplits.from_path(path, **split_options)
        source_name = str(path)
        data_settings = replace(
            config.data, file=_record_path(path, env), huggingface=None
        )
    else:
        data = InstructSplits.from_huggingface(
            hub.path, hub.name, hub.split, hub.text_column, **split_options
        )
        source_name = hub.path
        data_settings = replace(config.data, file="", huggingface=hub)
    config = replace(
        config,
        name=config.name if args.name is None else args.name,
        group=config.group if args.group is None else args.group,
        data=replace(data_settings, seq_len=seq_len),
    )

    if env.rank == 0:
        sizes = ", ".join(
            f"{split} {len(dataset)}" for split, dataset in data.datasets.items()
        )
        print(f"Daten: {source_name} ({sizes})")
    init_distributed(env)
    try:
        run(
            config,
            env,
            getpass.getuser(),
            os.environ.get("SLURM_JOB_ID"),
            REPO_DIR,
            data=data,
        )
    finally:
        destroy_distributed(env)


def _hub_settings(
    args: argparse.Namespace, config: RunConfig
) -> HuggingFaceSettings | None:
    """``--hub`` oder ``[data.huggingface]`` aus der Konfiguration, sonst ``None``.

    ``--data`` und ``--mini`` gehen vor der Tabelle in der Konfiguration.
    """
    if args.hub is not None:
        return HuggingFaceSettings(args.hub, args.hub_name, "train", "messages")
    if args.data is None and not args.mini:
        return config.data.huggingface
    return None


def _data_path(args: argparse.Namespace, config: RunConfig, env: Environment) -> Path:
    """Mini-Datei schreiben oder ``--data``/``data.file`` unter ``data/`` auflösen."""
    if args.mini:
        return env.data_dir / write_mini_smoltalk(env.data_dir)
    path = Path(config.data.file) if args.data is None else args.data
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
