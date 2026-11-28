"""Read and validate TOML settings for GPT-2 training."""

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, get_args

from infm_sota2.training import TrainPrecision
from infm_sota2.training.trainer import PlateauSettings


@dataclass(frozen=True)
class DataSettings:
    file: str
    train_ratio: float
    val_ratio: float
    seq_len: int
    start_line: str | None = None
    end_line: str | None = None
    book_title: str | None = None
    max_chars: dict[str, int] | None = None  # optionale Tabelle [data.max_chars]


@dataclass(frozen=True)
class TrainSettings:
    batch_size: int  # über alle GPUs zusammen
    learning_rate: float
    epochs: int
    weight_decay: float
    grad_clip: float
    eval_every: int
    precision: TrainPrecision
    compile_backend: str | None  # in TOML "none": nicht kompilieren
    fused_adamw: bool
    lr_plateau: PlateauSettings | None = None


@dataclass(frozen=True)
class RunConfig:
    name: str
    group: str
    seed: int
    save_checkpoint: bool
    report: bool
    data: DataSettings
    model: dict[str, int | float | bool]
    train: TrainSettings


_TOP = {
    "name": str,
    "group": str,
    "seed": int,
    "model_class": str,
    "evaluate_pretrained": bool,
    "save_checkpoint": bool,
    "report": bool,
    "data": dict,
    "model": dict,
    "train": dict,
    "generation": dict,
}
_DATA = {
    "file": str,
    "start_line": str,
    "end_line": str,
    "book_title": str,
    "train_ratio": float,
    "val_ratio": float,
    "seq_len": int,
    "max_chars": dict,
}
_MAX_CHARS = {"train": int, "val": int, "test": int}
_MODEL = {
    "vocab_size": int,
    "context_length": int,
    "emb_dim": int,
    "n_heads": int,
    "n_layers": int,
    "drop_rate": float,
    "qkv_bias": bool,
}
_TRAIN = {
    "batch_size": int,
    "learning_rate": float,
    "epochs": int,
    "weight_decay": float,
    "grad_clip": float,
    "eval_every": int,
    "precision": str,
    "compile_backend": str,
    "fused_adamw": bool,
    "lr_plateau": dict,
}
_LR_PLATEAU = {"factor": float, "patience": int, "min_lr": float}


def load_config(path: Path) -> RunConfig:
    with path.open("rb") as file:
        raw = tomllib.load(file)
    # Accept keys still present in the existing training TOMLs.
    top = _table(
        raw, "", _TOP, optional={"model_class", "evaluate_pretrained", "generation"}
    )
    # TOML has no null: omit optional keys to use their None defaults.
    data = _table(
        top["data"],
        "data.",
        _DATA,
        optional={"start_line", "end_line", "book_title", "max_chars"},
    )
    max_chars = data.pop("max_chars", None)
    if max_chars is not None:
        max_chars = _table(max_chars, "data.max_chars.", _MAX_CHARS)
    model = _table(top["model"], "model.", _MODEL)
    train = _table(top["train"], "train.", _TRAIN, optional={"lr_plateau"})
    if "lr_plateau" in train:
        plateau = _table(
            train["lr_plateau"],
            "train.lr_plateau.",
            _LR_PLATEAU,
            optional=set(_LR_PLATEAU),
        )
        settings = PlateauSettings(**plateau)
        if settings.min_lr > train["learning_rate"]:
            raise ValueError(
                "train.lr_plateau.min_lr must be <= the initial learning rate"
            )
        train["lr_plateau"] = settings
    if top.get("model_class", "GPTModelV2") != "GPTModelV2":
        raise ValueError("Only GPTModelV2 is supported")
    if top.get("evaluate_pretrained", False):
        raise ValueError("Pretrained evaluation is no longer supported")

    _one_of("train.precision", train["precision"], get_args(TrainPrecision))
    if train["compile_backend"] == "none":
        train["compile_backend"] = None
    if data["seq_len"] > model["context_length"]:
        raise ValueError(
            f"data.seq_len {data['seq_len']} is longer than "
            f"model.context_length {model['context_length']}"
        )

    return RunConfig(
        name=top["name"],
        group=top["group"],
        seed=top["seed"],
        save_checkpoint=top["save_checkpoint"],
        report=top["report"],
        data=DataSettings(**data, max_chars=max_chars),
        model=model,
        train=TrainSettings(**train),
    )


def run_label(config: RunConfig, world_size: int) -> str:
    return f"{config.name}-gpus{world_size}"


def config_dict(config: RunConfig) -> dict[str, object]:
    """Alle Einstellungen als verschachteltes dict, für W&B und die JSON-Datei."""
    return asdict(config)


def _table(
    raw: dict[str, Any],
    prefix: str,
    spec: dict[str, type],
    optional: set[str] | None = None,
) -> dict[str, Any]:
    """Prüft Schlüssel und Typen einer Tabelle, ``prefix`` steht vor jedem Namen."""
    missing = sorted(spec.keys() - raw.keys() - (optional or set()))
    if missing:
        names = ", ".join(prefix + key for key in missing)
        raise ValueError(f"missing setting(s): {names}")
    unknown = sorted(raw.keys() - spec.keys())
    if unknown:
        names = ", ".join(prefix + key for key in unknown)
        raise ValueError(f"unknown setting(s): {names}")
    return {key: _typed(prefix + key, raw[key], spec[key]) for key in raw}


def _typed(name: str, value: object, expected: type) -> Any:
    # bool ist in Python ein int, zählt hier aber weder als int noch als float
    if expected is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{name} must be a number, got {value!r}")
        return float(value)
    if expected is int and isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if not isinstance(value, expected):
        raise ValueError(f"{name} must be {expected.__name__}, got {value!r}")
    return value


def _one_of(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} is {value!r}, allowed: {', '.join(allowed)}")
