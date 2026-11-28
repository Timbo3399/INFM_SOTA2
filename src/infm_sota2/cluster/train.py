"""Train GPT-2 on a text or Parquet corpus using a TOML configuration."""

import argparse
import getpass
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from infm_sota2.cluster.config import (
    RunConfig,
    config_dict,
    load_config,
    run_label,
)
from infm_sota2.cluster.distributed import destroy_distributed, init_distributed
from infm_sota2.cluster.results import git_commit, result_path, write_result
from infm_sota2.data import TextSplits
from infm_sota2.env import Environment
from infm_sota2.model import GPTModelV2, build_model
from infm_sota2.training import TrainConfig, Trainer, evaluate, load_checkpoint

REPO_DIR = Path(__file__).resolve().parents[3]


def run(
    config: RunConfig,
    env: Environment,
    user: str,
    job_id: str | None,
    repo_dir: Path,
    *,
    resume: Path | None = None,
) -> dict[str, object]:
    """Ein Lauf von den Daten bis zur JSON-Datei, gibt den Datensatz zurück.

    Auf Rang 0 ist das der geschriebene Datensatz, die anderen Ränge trainieren
    nur mit und geben ``{}`` zurück. Bei ``FloatingPointError`` (Loss NaN) und
    ``torch.OutOfMemoryError`` landet der Lauf mit dem Fehler und ohne Loss in der
    Datei, danach geht der Fehler weiter. So bleibt ein gescheiterter Lauf in der
    Auswertung sichtbar.
    """
    if config.train.precision == "fp16-mixed" and env.device.type != "cuda":
        raise ValueError("fp16-mixed needs CUDA (GradScaler)")
    if resume is not None and not resume.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
    corpus = env.data_dir / config.data.file
    if corpus.suffix.lower() != ".parquet" and not corpus.is_file():
        raise FileNotFoundError(
            f"{corpus} not found. Set SOTA2_DATA_DIR to the corpus directory. "
            "For the smoke run, create the mini book with "
            "`python -m infm_sota2.data.mini_book <directory>`."
        )
    data_fields = asdict(config.data)
    seq_len = data_fields.pop("seq_len")
    data = TextSplits.from_book(env.data_dir, seq_len=seq_len, **data_fields)

    label = run_label(config, env.world_size)
    main_process = env.rank == 0
    record: dict[str, object] = {}
    if main_process:
        record = _empty_record(config, env, user, label, job_id, repo_dir)
        if resume is not None:
            record["resume_checkpoint"] = str(resume)
    path = result_path(env.base_dir, user, config.group, label, job_id)
    try:
        model = build_model(GPTModelV2, config.model, config.seed, env.device)
        if resume is not None:
            load_checkpoint(resume, model)
        trainer = Trainer(
            env, wandb_config=config_dict(config) | {"user": user, "job_id": job_id}
        )
        train_config = TrainConfig(
            weight_decay=config.train.weight_decay,
            batch_size=config.train.batch_size,
            eval_every=config.train.eval_every,
            eval_batches=None,  # ganzer Validierungsteil wie in Woche 4
            grad_clip=config.train.grad_clip,
            precision=config.train.precision,
            compile_backend=config.train.compile_backend,
            fused_adamw=config.train.fused_adamw,
            seed=config.seed,
            lr_plateau=config.train.lr_plateau,
        )
        start = time.perf_counter()
        result = trainer.fit(
            model,
            data,
            train_config,
            learning_rate=config.train.learning_rate,
            epochs=config.train.epochs,
            name=f"{label}-{user}",
            group=config.group,
            checkpoint_name=f"{label}.pth" if config.save_checkpoint else None,
        )
        if not main_process:
            return {}
        record["fit_seconds"] = time.perf_counter() - start
        record["result"] = asdict(result)
        if config.report:
            loss = evaluate(
                model, data.loader("test", config.train.batch_size), env.device, None
            )
            record["test_loss"] = loss
            record["perplexity"] = math.exp(loss)
    except (FloatingPointError, torch.OutOfMemoryError) as error:
        if main_process:
            record |= {
                "error": f"{type(error).__name__}: {error}",
                "result": None,
                "test_loss": None,
                "perplexity": None,
                "fit_seconds": None,
            }
            write_result(path, record)
            print(f"Fehler, Ergebnis mit Fehler: {path}")
        raise
    write_result(path, record)
    print(f"Ergebnis: {path}")
    return record


def _empty_record(
    config: RunConfig,
    env: Environment,
    user: str,
    label: str,
    job_id: str | None,
    repo_dir: Path,
) -> dict[str, object]:
    """Der Datensatz vor dem Training: Einstellungen und Umgebung, noch ohne Loss."""
    return {
        "user": user,
        "label": label,
        "group": config.group,
        "config": config_dict(config),
        "environment": env.describe()
        | {
            "job_id": job_id,
            "nodelist": os.environ.get("SLURM_JOB_NODELIST"),
            "world_size": env.world_size,
            "git_commit": git_commit(repo_dir),
        },
        "result": None,
        "test_loss": None,
        "perplexity": None,
        "fit_seconds": None,
        "error": None,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Ein Trainingslauf nach einer TOML-Datei aus configs/"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--resume",
        type=Path,
        metavar="PATH",
        help="Start from a saved .pth checkpoint with a fresh optimizer",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    env = Environment.detect(smoke_test=False)
    init_distributed(env)
    try:
        run(
            config,
            env,
            getpass.getuser(),
            os.environ.get("SLURM_JOB_ID"),
            REPO_DIR,
            resume=args.resume,
        )
    finally:
        destroy_distributed(env)


if __name__ == "__main__":
    main()
