"""Schrittbasiertes Vortraining über mehrere Jobs mit gemeinsamem Checkpoint."""

import argparse
import json
import math
import os
import time
import tomllib
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, cast, get_type_hints

import torch
import torch.distributed as dist
import wandb
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from wandb.util import generate_id

from infm_sota2.config import _one_of, _table
from infm_sota2.env import (
    WANDB_ENTITY,
    WANDB_PROJECT,
    Environment,
    destroy_distributed,
    init_distributed,
)
from infm_sota2.loop import _AUTOCAST_DTYPE, TrainPrecision, batch_loss
from infm_sota2.model import V3_CONFIG_TYPES, GPTModelV3, build_model
from infm_sota2.results import git_commit
from infm_sota2.tokens import TokenWindows, local_indices, window_order


@dataclass(frozen=True)
class PretrainSettings:
    tokens: int
    batch_size: int
    micro_batch_size: int
    learning_rate: float
    min_lr_ratio: float
    warmup_steps: int
    decay_fraction: float
    weight_decay: float
    beta2: float
    grad_clip: float
    precision: TrainPrecision
    compile_backend: str | None
    fused_adamw: bool
    log_every: int
    eval_every: int
    eval_tokens: int
    checkpoint_minutes: int


@dataclass(frozen=True)
class PretrainConfig:
    name: str
    group: str
    seed: int
    model_class: str
    tokens_dir: str
    seq_len: int
    model: dict[str, int | float]
    train: PretrainSettings
    raw: dict[str, Any]


def load_pretrain_config(path: Path) -> PretrainConfig:
    with path.open("rb") as file:
        raw = tomllib.load(file)
    top = _table(
        raw,
        "",
        dict(
            name=str,
            group=str,
            seed=int,
            model_class=str,
            data=dict,
            train=dict,
            model=dict,
        ),
    )
    _one_of("model_class", top["model_class"], ("GPTModelV3",))
    if top["name"] in ("", ".", "..") or Path(top["name"]).name != top["name"]:
        raise ValueError("name must be a single directory name")
    data = _table(top["data"], "data.", dict(tokens=str, seq_len=int))
    model = _table(top["model"], "model.", V3_CONFIG_TYPES)
    if not 0 < data["seq_len"] <= model["context_length"]:
        raise ValueError("data.seq_len must be positive and <= model.context_length")
    spec = get_type_hints(PretrainSettings) | dict(precision=str, compile_backend=str)
    train = _table(top["train"], "train.", spec)
    _one_of("train.precision", train["precision"], ("fp32", "bf16-mixed"))
    if train["compile_backend"] == "none":
        train["compile_backend"] = None
    for key in (
        "tokens",
        "batch_size",
        "micro_batch_size",
        "learning_rate",
        "grad_clip",
        "log_every",
        "eval_every",
        "eval_tokens",
        "checkpoint_minutes",
    ):
        if train[key] <= 0:
            raise ValueError(f"train.{key} must be positive")
    for key in ("decay_fraction", "min_lr_ratio"):
        if not 0 <= train[key] <= 1:
            raise ValueError(f"train.{key} must be between 0 and 1")
    if train["warmup_steps"] < 0:
        raise ValueError("train.warmup_steps must be nonnegative")
    return PretrainConfig(
        top["name"],
        top["group"],
        top["seed"],
        top["model_class"],
        data["tokens"],
        data["seq_len"],
        model,
        PretrainSettings(**train),
        raw,
    )


def total_steps(tokens: int, batch_size: int, seq_len: int) -> int:
    return tokens // (batch_size * seq_len)


def decay_start(total: int, decay_fraction: float, step: int, saved: int | None) -> int:
    if saved is not None and saved <= step:
        return saved
    return max(round(total * (1 - decay_fraction)), step)


def learning_rate(
    step: int, peak: float, min_ratio: float, warmup: int, start: int, total: int
) -> float:
    warm = min(1, (step + 1) / max(1, warmup))
    decay = min(1, max(0, step - start) / max(1, total - start))
    return peak * min(warm, 1 - (1 - min_ratio) * decay)


@dataclass
class RunState:
    step: int
    windows_seen: int
    tokens: int
    decay_start: int
    wandb_run_id: str
    file_groups: list[dict[str, int]] = field(default_factory=list)

    def training_files(self, data: Path) -> list[Path]:
        """Neue Dateien anhängen, ohne bisherige Fenster zu verschieben."""
        sizes = {
            p.name: p.stat().st_size
            for p in sorted(data.glob("*.bin"))
            if p.name != "val.bin"
        }
        for group in self.file_groups:
            for name, size in group.items():
                if sizes.pop(name, None) != size:
                    raise ValueError(f"Missing or resized training file: {name}")
        if sizes:
            self.file_groups.append(sizes)
        return [data / name for group in self.file_groups for name in group]

    def order(self, n: int, seq_len: int, seed: int) -> torch.Tensor:
        if len(self.file_groups) <= 1:
            return window_order(n, seed)
        parts = []
        offset = 0
        for i, group in enumerate(self.file_groups):
            count = sum(max(0, (size // 2 - 1) // seq_len) for size in group.values())
            parts.append(window_order(count, seed + i) + offset)
            offset += count
        return torch.cat(parts)


def shared_training_files(state: RunState, data: Path, env: Environment) -> list[Path]:
    """Rang 0 liest die Dateiliste, alle anderen Ränge übernehmen sie.

    Schreibt ``prepare-tokens`` gerade noch eine Datei, könnten die Ränge sonst
    verschiedene Listen und damit verschiedene Fenster sehen.
    """
    if env.world_size == 1:
        return state.training_files(data)
    payload: Any = None
    if env.rank == 0:
        try:
            state.training_files(data)
            payload = state.file_groups
        except ValueError as error:
            payload = str(error)
    payload = _broadcast_json(payload, env)
    if isinstance(payload, str):
        raise ValueError(payload)
    state.file_groups = payload
    return [data / name for group in state.file_groups for name in group]


def _broadcast_json(value: Any, env: Environment) -> Any:
    """Gibt einen JSON-Wert von Rang 0 an alle Ränge weiter.

    Nicht mit ``dist.broadcast_object_list``: Das liest auf den anderen Rängen
    mit NumPy, und in der Umgebung auf dem Cluster gibt es kein NumPy.
    """
    raw = json.dumps(value).encode() if env.rank == 0 else b""
    size = torch.tensor(len(raw), device=env.device)
    dist.broadcast(size, src=0)
    if env.rank != 0:
        raw = bytes(int(size.item()))
    data = torch.tensor(list(raw), dtype=torch.uint8, device=env.device)
    dist.broadcast(data, src=0)
    return json.loads(bytes(data.tolist()))


def make_optimizer(model: nn.Module, s: PretrainSettings) -> torch.optim.AdamW:
    groups = [
        {
            "params": [p for p in model.parameters() if (p.ndim >= 2) == decay],
            "weight_decay": s.weight_decay if decay else 0.0,
        }
        for decay in (True, False)
    ]
    return torch.optim.AdamW(
        groups, lr=s.learning_rate, betas=(0.9, s.beta2), fused=s.fused_adamw or None
    )


def _loss(
    model: nn.Module,
    windows: TokenWindows,
    idx: torch.Tensor,
    env: Environment,
    precision: TrainPrecision,
) -> torch.Tensor:
    x, y = windows.batch(idx)
    with torch.autocast(
        env.device.type, dtype=_AUTOCAST_DTYPE[precision], enabled=precision != "fp32"
    ):
        return batch_loss(model, x.to(env.device), y.to(env.device))


@torch.no_grad()
def evaluate_tokens(
    eval_model: nn.Module,
    val: TokenWindows,
    n_windows: int,
    env: Environment,
    precision: TrainPrecision,
    batch_size: int = 1,
) -> float:
    count = min(n_windows, len(val))
    if not count:
        raise ValueError("No validation windows")
    training = eval_model.training
    eval_model.eval()
    total = torch.zeros((), device=env.device, dtype=torch.float64)
    try:
        indices = torch.arange(count)[env.rank :: env.world_size]
        for idx in indices.split(batch_size):
            if len(idx):
                total += _loss(eval_model, val, idx, env, precision) * len(idx)
        if env.world_size > 1:
            dist.all_reduce(total)
        return total.item() / count
    finally:
        eval_model.train(training)


def _accum(s: PretrainSettings, env: Environment) -> int:
    size = s.micro_batch_size * env.world_size
    if size <= 0 or s.batch_size % size:
        raise ValueError(
            f"batch_size {s.batch_size} must be divisible by "
            f"micro_batch_size {s.micro_batch_size} times {env.world_size} GPUs"
        )
    return s.batch_size // size


def train_steps(
    model: nn.Module,
    eval_model: nn.Module,
    optimizer: torch.optim.Optimizer,
    windows: TokenWindows,
    val: TokenWindows,
    config: PretrainConfig,
    state: RunState,
    env: Environment,
    log: Callable[[dict[str, float], int], None],
    should_stop: Callable[[int], tuple[bool, bool, str | None]],
) -> str:
    s = config.train
    accum = _accum(s, env)
    total = total_steps(state.tokens, s.batch_size, config.seq_len)
    order = state.order(len(windows), config.seq_len, config.seed)
    ddp = getattr(model, "_orig_mod", model)
    model.train()
    started = time.perf_counter()
    running = 0.0
    interval = 0
    while state.step < total:
        save, stop, reason = should_stop(state.step)
        if stop:
            assert reason is not None
            return reason
        if save and env.rank == 0:
            save_state(
                run_dir(env, config) / "last.pt", eval_model, optimizer, state, config
            )
        lr = learning_rate(
            state.step,
            s.learning_rate,
            s.min_lr_ratio,
            s.warmup_steps,
            state.decay_start,
            total,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        indices = local_indices(
            order, state.windows_seen, s.batch_size, env.rank, env.world_size
        )
        loss_sum = torch.zeros((), device=env.device)
        for micro, idx in enumerate(indices.split(s.micro_batch_size)):
            if isinstance(ddp, DDP):
                ddp.require_backward_grad_sync = micro == accum - 1
            loss = _loss(model, windows, idx, env, s.precision) / accum
            loss.backward()
            loss_sum += loss.detach()
        if env.world_size > 1:
            dist.all_reduce(loss_sum)
        value = loss_sum.item() / env.world_size
        if not math.isfinite(value):
            raise FloatingPointError(f"Loss is {value} at step {state.step}")
        norm = nn.utils.clip_grad_norm_(
            model.parameters(), s.grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        state.step += 1
        state.windows_seen += s.batch_size
        running += value
        interval += 1
        validate = state.step % s.eval_every == 0 or state.step == total
        if state.step % s.log_every and not validate:
            continue
        seen = state.windows_seen * config.seq_len
        speed = (
            interval * s.batch_size * config.seq_len / (time.perf_counter() - started)
        )
        metrics = {
            "train/loss": running / interval,
            "train/lr": lr,
            "train/grad_norm": norm.item(),
            "tokens_seen": seen,
            "throughput/tokens_per_second": speed,
        }
        if validate:
            score = evaluate_tokens(
                eval_model,
                val,
                max(1, s.eval_tokens // config.seq_len),
                env,
                s.precision,
                s.micro_batch_size,
            )
            if not math.isfinite(score):
                raise FloatingPointError(
                    f"Loss is {score} at validation step {state.step}"
                )
            metrics["val/loss"] = score
            if env.rank == 0:
                hours = (state.tokens - seen) / speed / 3600
                print(
                    f"Schritt {state.step}, {seen} Tokens, "
                    f"Zug-Loss {running / interval:.4f}, "
                    f"Validierungs-Loss {score:.4f}, "
                    f"{speed:.0f} Tokens/s, noch ca. {hours:.1f} h",
                    flush=True,
                )
        if env.rank == 0:
            log(metrics, state.step)
        running = 0.0
        interval = 0
        started = time.perf_counter()
    return "done"


RESUME_ALLOWED = {
    "train." + k
    for k in (
        "micro_batch_size",
        "compile_backend",
        "eval_every",
        "log_every",
        "checkpoint_minutes",
        "tokens",
    )
}


def config_differences(saved: dict, new: dict) -> list[str]:
    def compare(a: dict, b: dict, prefix: str) -> list[str]:
        diff = []
        for key in sorted(a.keys() | b.keys()):
            name = prefix + key
            if name in RESUME_ALLOWED:
                continue
            if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
                diff.extend(compare(a[key], b[key], name + "."))
            elif a.get(key) != b.get(key):
                diff.append(name)
        return diff

    return compare(saved, new, "")


def run_dir(env: Environment, config: PretrainConfig) -> Path:
    return env.checkpoint_dir / config.name


def save_state(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    state: RunState,
    config: PretrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = asdict(state) | {
        "config": config.raw,
        "name": config.name,
        "git_commit": git_commit(Path(__file__).resolve().parents[2]),
    }
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as file:
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "metadata": metadata,
            },
            file,
        )
        # last.pt ist der einzige Stand: erst auf der Platte, dann umbenennen
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp, path)


def _restore(
    path: Path, config: PretrainConfig, args: argparse.Namespace
) -> tuple[RunState, dict, bool]:
    """Zustand laden oder neu anlegen. Der dritte Wert sagt, ob ``--tokens`` das
    Budget geändert hat."""
    s = config.train
    saved = None
    checkpoint = {}
    if path.exists():
        if not args.resume:
            raise ValueError(f"{path} exists, use --resume auto")
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=True, mmap=os.name != "nt"
        )
        meta = checkpoint["metadata"]
        diff = config_differences(meta["config"], config.raw)
        if diff:
            raise ValueError("Incompatible config: " + ", ".join(diff))
        state = RunState(
            **{key: meta[key] for key in RunState.__annotations__ if key in meta}
        )
        saved = state.decay_start
    else:
        state = RunState(0, 0, s.tokens, 0, generate_id())
    tokens: int | None = args.tokens
    changed = False
    if tokens is not None and tokens != state.tokens:
        # Nach Beginn des Abfalls rückte sonst das Ende nach hinten, und die
        # Lernrate spränge nach oben
        if saved is not None and saved <= state.step and tokens > state.tokens:
            raise ValueError("Budget can only be raised before the decay starts")
        state.tokens = tokens
        changed = True
    seen = state.windows_seen * config.seq_len
    if state.tokens < seen:
        raise ValueError(f"Budget {state.tokens} below {seen} tokens already seen")
    total = total_steps(state.tokens, s.batch_size, config.seq_len)
    if not total:
        raise ValueError("Token budget must cover one full batch")
    state.decay_start = decay_start(total, s.decay_fraction, state.step, saved)
    return state, checkpoint, changed


def _stop_check(env: Environment, folder: Path, minutes: int, deadline: float | None):
    last = time.monotonic()

    def check(step: int) -> tuple[bool, bool, str | None]:
        nonlocal last
        code = 0
        if env.rank == 0:
            if (folder / "STOP").exists():
                code = 3
            elif deadline is not None and time.time() >= deadline:
                code = 2
            elif time.monotonic() - last >= minutes * 60:
                last = time.monotonic()
                code = 1
        if env.world_size > 1:
            flag = torch.tensor(code, device=env.device)
            dist.broadcast(flag, src=0)
            code = int(flag.item())
        return code > 0, code >= 2, {2: "deadline", 3: "stop"}.get(code)

    return check


def _run(config: PretrainConfig, env: Environment, args: argparse.Namespace) -> None:
    folder = run_dir(env, config)
    if (folder / "DONE").exists():
        return
    path = folder / "last.pt"
    s = config.train
    accum = _accum(s, env)
    state, checkpoint, budget_changed = _restore(path, config, args)
    start = state.step
    data = env.data_dir / config.tokens_dir
    files = shared_training_files(state, data, env)
    windows = TokenWindows(files, config.seq_len)
    if state.tokens > len(windows) * config.seq_len:
        raise ValueError(f"Budget exceeds available data ({len(windows)} windows)")
    val = TokenWindows([data / "val.bin"], config.seq_len)
    if not len(val):
        raise ValueError("No validation windows")
    folder.mkdir(parents=True, exist_ok=True)
    model = build_model(GPTModelV3, config.model, config.seed, env.device)
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    step_model: nn.Module = model
    if env.world_size > 1:
        step_model = DDP(
            model,
            device_ids=[env.device.index] if env.device.type == "cuda" else None,
            broadcast_buffers=False,
        )
    if s.compile_backend:
        step_model = cast(
            nn.Module, torch.compile(step_model, backend=s.compile_backend)
        )
    optimizer = make_optimizer(model, s)
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    message = f"Fortgesetzt bei Schritt {start}" if checkpoint else "Neuer Lauf"
    del checkpoint
    if budget_changed and env.rank == 0:
        # Das neue Budget gilt auch für die Nachfolger, auch nach einem Absturz
        # vor der ersten regulären Sicherung
        save_state(path, model, optimizer, state, config)
    run = None
    if env.rank == 0:
        run = wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            name=config.name,
            group=config.group,
            config=config.raw | {"budget_tokens": state.tokens},
            mode=env.wandb_mode,
            id=state.wandb_run_id,
            resume="allow",
        )
        print(
            f"{message}, {env.world_size} "
            f"{'GPUs' if env.device.type == 'cuda' else 'CPU-Prozesse'}, "
            f"Accumulation {accum}, "
            f"Budget {state.tokens} Tokens",
            flush=True,
        )

    def log(metrics: dict[str, float], step: int) -> None:
        if run is not None:
            run.log(metrics, step=step)

    try:
        reason = train_steps(
            step_model,
            model,
            optimizer,
            windows,
            val,
            config,
            state,
            env,
            log,
            _stop_check(env, folder, s.checkpoint_minutes, args.stop_at),
        )
        # Ohne Schritt ist nur die Frist ein Fehler. Budget erreicht oder STOP
        # vor dem ersten Schritt enden normal, ohne den Stand neu zu schreiben.
        if state.step == start and reason == "deadline":
            if env.rank == 0:
                print(
                    "Frist vor dem ersten Schritt, kein Schritt gerechnet", flush=True
                )
            raise SystemExit(1)
        if env.rank == 0:
            if state.step > start:
                save_state(path, model, optimizer, state, config)
            if reason == "done":
                (folder / "DONE").touch()
            print(
                {
                    "done": "Fertig (Budget erreicht)",
                    "deadline": "Pausiert (Frist)",
                    "stop": "Angehalten (STOP)",
                }[reason],
                flush=True,
            )
        if env.world_size > 1:
            dist.barrier()
    except BaseException as error:
        # Sonst stünde der Lauf in W&B als erfolgreich da, und der Grund fehlte
        # unter „Logs“
        if run is not None:
            if not isinstance(error, SystemExit):
                traceback.print_exc()
            run.finish(exit_code=1)
        raise
    if run is not None:
        run.finish()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", choices=["auto"])
    parser.add_argument("--micro-batch-size", type=int)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--stop-at", type=float)
    parser.add_argument("--print-run-dir", action="store_true")
    args = parser.parse_args(argv)
    config = load_pretrain_config(args.config)
    env = Environment.detect(smoke_test=False)
    if args.print_run_dir:
        print(run_dir(env, config))
        return
    if args.micro_batch_size is not None:
        config.raw["train"]["micro_batch_size"] = args.micro_batch_size
        config = replace(
            config, train=replace(config.train, micro_batch_size=args.micro_batch_size)
        )
    init_distributed(env)
    try:
        _run(config, env, args)
    finally:
        destroy_distributed(env)
