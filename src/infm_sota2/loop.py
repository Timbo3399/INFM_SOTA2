"""Trainingsschleife, Evaluation und Checkpoints für GPTModel (Raschka, Kapitel 5.2).

Alle Hyperparameter kommen vom Aufrufer, es gibt bewusst keine Default-Werte.
"""

import contextlib
import math
import statistics
import time
from collections.abc import Callable, Sized
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast, get_args

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader, DistributedSampler, Subset

# Ohne Log und Prüfung schaut die Schleife spätestens so oft nach NaN im Loss
NAN_CHECK_EVERY = 50

TrainPrecision = Literal["fp32", "fp16-mixed", "bf16-mixed"]
# fp16 braucht den GradScaler, bf16 hat den Wertebereich von fp32 und kommt ohne aus
_AUTOCAST_DTYPE = {
    "fp32": None,
    "fp16-mixed": torch.float16,
    "bf16-mixed": torch.bfloat16,
}


def batch_loss(model: nn.Module, inputs: Tensor, targets: Tensor) -> Tensor:
    """Mittlere Cross-Entropy über alle Ziele außer ``-100``, in float32."""
    logits = model(inputs)  # (batch, tokens, vocab)
    # -100 markiert Prompt und Padding; Cross-Entropy ignoriert diese Ziele.
    return F.cross_entropy(
        logits.flatten(0, 1).float(), targets.flatten(), ignore_index=-100
    )


def autocast(device: torch.device, precision: TrainPrecision) -> torch.autocast:
    """autocast für ``precision``; bei fp32 ausgeschaltet."""
    dtype = _AUTOCAST_DTYPE[precision]
    return torch.autocast(
        device_type=device.type,
        dtype=torch.float16 if dtype is None else dtype,
        enabled=dtype is not None,
    )


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    precision: TrainPrecision = "fp32",
    all_ranks: bool = False,
) -> float:
    """Mittlerer Loss pro trainiertem Token über alle Batches von ``loader``.

    ``precision`` wie im Training; Test-Loss und Report bleiben bei fp32. Mit
    ``all_ranks`` hat jeder Rang nur einen Teil der Fenster (``shard_loader``),
    und ein ``all_reduce`` fasst die Summen zusammen. Dann muss jeder Rang
    ``evaluate`` aufrufen.
    """
    was_training = model.training
    model.eval()
    # Summen auf der GPU, damit nicht jeder Batch auf die GPU wartet
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    total_tokens = 0
    with torch.no_grad(), autocast(device, precision):
        for inputs, targets in loader:
            # -100 zählt nicht als Token, sonst wäre der Validierungs-Loss zu klein.
            valid = int((targets != -100).sum())  # auf der CPU, kein GPU-Sync
            if valid == 0:
                continue
            loss = batch_loss(model, inputs.to(device), targets.to(device))
            total_loss += loss.double() * valid
            total_tokens += valid
    model.train(was_training)
    totals = torch.stack([total_loss, total_loss.new_tensor(total_tokens)])
    if all_ranks:
        dist.all_reduce(totals)
    loss_sum, tokens = totals.tolist()
    if tokens == 0:
        raise ValueError("Loader yielded no trainable targets")
    return loss_sum / tokens


def shard_loader(loader: DataLoader, rank: int, world_size: int) -> DataLoader:
    """Derselbe Loader, aber nur die Fenster ``rank``, ``rank + world_size``, …

    Für die Validierung über alle Ränge: Jeder Rang rechnet einen Teil, und
    ``evaluate(..., all_ranks=True)`` fasst zusammen.
    """
    if world_size == 1:
        return loader
    size = len(cast(Sized, loader.dataset))
    return DataLoader(
        Subset(loader.dataset, range(rank, size, world_size)),
        batch_size=loader.batch_size,
        collate_fn=loader.collate_fn,
    )


@dataclass(frozen=True)
class TrainResult:
    best_val_loss: float
    best_step: int
    steps: int
    tokens_seen: int
    # Median der Tokens/s dieses Prozesses über die Intervalle zwischen zwei
    # Prüfungen, ohne das erste (dort kompiliert torch.compile). Ohne die Prüfung
    # selbst. None bei weniger als zwei Intervallen.
    tokens_per_second: float | None
    val_losses: tuple[tuple[int, float], ...]  # (Schritt, Validierungs-Loss)


def train(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    grad_accum_steps: int,
    eval_every: int,
    log_every: int,
    grad_clip: float,
    precision: TrainPrecision,
    checkpoint_path: Path | None,
    checkpoint_metadata: dict[str, object],
    log: Callable[[dict[str, float], int], None],
    eval_model: nn.Module,
) -> TrainResult:
    """Trainiert ``epochs`` Epochen und prüft alle ``eval_every`` Schritte sowie am
    Ende jeder Epoche den Validierungs-Loss.

    ``model`` ist das Modell, mit dem trainiert wird, auch mit DDP oder kompiliert.
    ``eval_model`` ist dasselbe Modell ohne diese Hüllen: Darauf laufen Auswertung
    und Checkpoint. So haben Checkpoints die Schlüssel eines normalen Modells, und
    die Auswertung startet kein Kompilieren. Sie rechnet in ``precision``. Mit
    Prozessgruppe summiert sie über alle Ränge; ``val_loader`` darf dann pro Rang
    ein Teil sein (``shard_loader``).

    Bei jedem neuen Bestwert wird nach ``checkpoint_path`` gespeichert (falls nicht
    ``None``). ``log(metrics, step)`` bekommt alle ``log_every`` Schritte
    ``train/loss`` (Mittel seit dem letzten Log), ``epoch``, ``tokens_seen`` und
    ``throughput/tokens_per_second``; bei der Prüfung zusätzlich ``val/loss``.
    ``log_every = 0`` loggt nur bei der Prüfung. NaN oder inf im Loss bricht mit
    ``FloatingPointError`` ab, geprüft beim Loggen, bei der Prüfung und sonst alle
    ``NAN_CHECK_EVERY`` Schritte, damit die GPU nicht in jedem Schritt wartet.

    Ein Schritt summiert die Gradienten aus ``grad_accum_steps`` Mikro-Batches und
    ändert dann einmal die Gewichte. Unter DDP tauscht nur der letzte Mikro-Batch
    die Gradienten aus. Reste einer Epoche, die keinen ganzen Schritt füllen,
    fallen weg. Der Loss eines Schritts ist das Mittel seiner Mikro-Batches.
    """
    if precision not in get_args(TrainPrecision):
        allowed = ", ".join(get_args(TrainPrecision))
        raise ValueError(f"Unknown precision {precision!r}, allowed: {allowed}")
    if precision == "fp16-mixed" and device.type != "cuda":
        raise ValueError(f"fp16-mixed needs CUDA (GradScaler), got device {device}")
    if eval_every < 1:
        raise ValueError(f"eval_every must be >= 1, got {eval_every}")
    if log_every < 0:
        raise ValueError(f"log_every must be >= 0, got {log_every}")
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
    steps_per_epoch = len(train_loader) // grad_accum_steps
    if steps_per_epoch == 0:
        raise ValueError(
            f"Train loader yielded {len(train_loader)} batches, "
            f"fewer than grad_accum_steps {grad_accum_steps}"
        )

    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16-mixed")
    best_val_loss = math.inf
    best_step = -1
    step = 0
    tokens_seen = 0
    # Summe der Schritt-Losses auf der GPU: .item() in jedem Schritt würde die CPU
    # warten lassen, bis die GPU fertig ist, statt die nächsten Schritte anzustoßen.
    running_loss = torch.zeros((), device=device)
    running_steps = 0
    val_losses: list[tuple[int, float]] = []
    interval_rates: list[float] = []
    interval_tokens = 0
    interval_start = time.perf_counter()

    def mean_train_loss() -> float:
        """Mittlerer Zug-Loss seit dem letzten Log, bricht bei NaN oder inf ab."""
        value = running_loss.item() / running_steps
        if not math.isfinite(value):
            first = step - running_steps + 1
            raise FloatingPointError(f"Loss is {value} in steps {first} to {step}")
        return value

    def check_validation(epoch_progress: float) -> None:
        nonlocal best_val_loss, best_step, running_loss, running_steps
        nonlocal interval_tokens, interval_start
        train_loss = mean_train_loss()  # vor dem Checkpoint, der sonst NaN speichert
        if device.type == "cuda":
            torch.cuda.synchronize(device)  # alle Schritte des Intervalls fertig
        rate = interval_tokens / (time.perf_counter() - interval_start)
        interval_rates.append(rate)
        # Unter DDP rechnet jeder Rang seinen Teil von val_loader, siehe fit
        val_loss = evaluate(
            eval_model,
            val_loader,
            device,
            precision=precision,
            all_ranks=dist.is_available() and dist.is_initialized(),
        )
        val_losses.append((step, val_loss))
        log(
            {
                "train/loss": train_loss,
                "val/loss": val_loss,
                "epoch": epoch_progress,
                "tokens_seen": tokens_seen,
                "throughput/tokens_per_second": rate,
            },
            step,
        )
        running_loss = torch.zeros((), device=device)
        running_steps = 0
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_step = step
            if checkpoint_path is not None:
                save_checkpoint(
                    checkpoint_path,
                    eval_model,
                    {**checkpoint_metadata, "step": step, "val_loss": val_loss},
                )
        # Die Prüfung samt Checkpoint zählt nicht zum nächsten Intervall
        interval_tokens = 0
        interval_start = time.perf_counter()

    def log_train(epoch_progress: float) -> None:
        """Loggt den Zug-Loss zwischen zwei Prüfungen, ohne zu validieren."""
        nonlocal running_loss, running_steps, interval_tokens, interval_start
        train_loss = mean_train_loss()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rate = interval_tokens / (time.perf_counter() - interval_start)
        log(
            {
                "train/loss": train_loss,
                "epoch": epoch_progress,
                "tokens_seen": tokens_seen,
                "throughput/tokens_per_second": rate,
            },
            step,
        )
        running_loss = torch.zeros((), device=device)
        running_steps = 0
        interval_tokens = 0
        interval_start = time.perf_counter()

    model.train()
    for epoch in range(epochs):
        if isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)  # sonst jede Epoche gleich
        batches = iter(train_loader)
        for batch_index in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)
            for micro in range(grad_accum_steps):
                inputs, targets = next(batches)
                # Asynchron, wenn der Loader gepinnten Speicher liefert
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                # Nur der letzte Mikro-Batch tauscht unter DDP die Gradienten aus
                with _gradient_sync(model, micro == grad_accum_steps - 1):
                    with autocast(device, precision):  # fp32: aus
                        loss = batch_loss(model, inputs, targets)
                    scaler.scale(loss / grad_accum_steps).backward()
                running_loss += loss.detach() / grad_accum_steps
                tokens_seen += targets.numel()
                interval_tokens += targets.numel()

            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            step += 1
            running_steps += 1
            if step % eval_every == 0:
                check_validation(epoch + (batch_index + 1) / steps_per_epoch)
            elif log_every and step % log_every == 0:
                # Prüfschritte loggen schon, sonst gäbe es den Zug-Loss zweimal.
                log_train(epoch + (batch_index + 1) / steps_per_epoch)
            elif step % NAN_CHECK_EVERY == 0:
                mean_train_loss()  # nur prüfen, nicht loggen
        if running_steps > 0:
            check_validation(epoch + 1.0)

    measured = interval_rates[1:]  # ohne das erste Intervall mit dem Kompilieren
    return TrainResult(
        best_val_loss,
        best_step,
        step,
        tokens_seen,
        statistics.median(measured) if measured else None,
        tuple(val_losses),
    )


def _gradient_sync(
    model: nn.Module, sync: bool
) -> contextlib.AbstractContextManager[object]:
    """Unter DDP ohne Austausch der Gradienten, außer wenn ``sync`` gilt.

    Ein kompiliertes Modell reicht ``no_sync`` an das DDP-Modell darin weiter.
    """
    no_sync = getattr(model, "no_sync", None)
    if sync or no_sync is None:
        return contextlib.nullcontext()
    return no_sync()


def save_checkpoint(path: Path, model: nn.Module, metadata: dict[str, object]) -> None:
    """Speichert nur Gewichte und einfache Metadaten, damit ``weights_only`` reicht."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata}, path)


def load_checkpoint(path: Path, model: nn.Module) -> dict[str, object]:
    """Lädt die Gewichte in ``model`` (strikt) und gibt die Metadaten zurück."""
    device = next(model.parameters()).device
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint["metadata"]
