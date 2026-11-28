"""Measure single-device GPTModelV2 training steps on synthetic tokens."""

import argparse
import gc
import getpass
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from infm_sota2.cluster.config import RunConfig, config_dict, load_config
from infm_sota2.cluster.results import result_path, write_result
from infm_sota2.env import Environment
from infm_sota2.model import GPTModelV2, build_model
from infm_sota2.training import TrainPrecision, batch_loss

# Dense peak TFLOP/s carried over from the original benchmark. Match longer
# names first. For unlisted GPUs, throughput and timing are still available.
_GPU_PEAKS = {
    "L40S": (91.6, 362.05, 362.05),
    "L4": (30.3, 121.0, 121.0),
    "A100": (19.5, 312.0, 312.0),
    "H100 PCIe": (51.0, 756.5, 756.5),
    "H100 NVL": (60.0, 835.5, 835.5),
    "H100": (67.0, 989.5, 989.5),
    "T4": (8.1, 65.0, None),
}
_PRECISIONS = ("fp32", "fp16-mixed", "bf16-mixed")
_AUTOCAST = {"fp32": None, "fp16-mixed": torch.float16, "bf16-mixed": torch.bfloat16}


@dataclass(frozen=True)
class Variant:
    name: str
    precision: TrainPrecision
    compile_backend: str | None = None
    math_only: bool = False


def _measure(
    config: RunConfig,
    env: Environment,
    variant: Variant,
    batch_size: int,
    warmup: int,
    steps: int,
) -> dict[str, object]:
    device = env.device
    cuda = device.type == "cuda"
    model = build_model(GPTModelV2, config.model, config.seed, device)
    step_model = model
    if variant.compile_backend is not None:
        torch.compiler.reset()
        step_model = cast(
            nn.Module, torch.compile(model, backend=variant.compile_backend)
        )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.learning_rate,
        weight_decay=config.train.weight_decay,
        fused=config.train.fused_adamw,
    )
    scaler = torch.amp.GradScaler(
        device.type, enabled=variant.precision == "fp16-mixed"
    )
    seq_len = config.data.seq_len
    tokens = torch.randint(
        int(config.model["vocab_size"]), (batch_size, seq_len + 1), device=device
    )
    inputs = tokens[:, :-1].contiguous()
    targets = tokens[:, 1:].contiguous()
    dtype = _AUTOCAST[variant.precision]

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            loss = batch_loss(step_model, inputs, targets)
        if not math.isfinite(loss.item()):
            raise FloatingPointError("Non-finite benchmark loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
        scaler.step(optimizer)
        scaler.update()

    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    kernel = sdpa_kernel(SDPBackend.MATH) if variant.math_only else nullcontext()
    with kernel:
        for _ in range(warmup):
            step()
        if cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(steps):
            step()
        if cuda:
            torch.cuda.synchronize(device)
    seconds_per_step = (time.perf_counter() - start) / steps
    throughput = batch_size * seq_len / seconds_per_step
    flops = 6 * sum(
        layer.weight.numel()
        for layer in model.modules()
        if isinstance(layer, nn.Linear)
    ) + 12 * int(config.model["n_layers"]) * seq_len * int(config.model["emb_dim"])
    gpu = env.gpu_name or ""
    peak = next(
        (
            peaks[_PRECISIONS.index(variant.precision)]
            for key, peaks in _GPU_PEAKS.items()
            if key in gpu
        ),
        None,
    )
    return {
        "tokens_per_second": throughput,
        "ms_per_step": seconds_per_step * 1000,
        "peak_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30
        if cuda
        else None,
        "mfu": throughput * flops / (peak * 1e12) if peak else None,
        "error": None,
    }


def _run_case(
    config: RunConfig,
    env: Environment,
    variant: Variant,
    batch_size: int,
    warmup: int,
    steps: int,
) -> dict[str, object]:
    try:
        metrics = _measure(config, env, variant, batch_size, warmup, steps)
    except (torch.OutOfMemoryError, FloatingPointError) as error:
        metrics = {
            "tokens_per_second": None,
            "ms_per_step": None,
            "peak_memory_gib": None,
            "mfu": None,
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        gc.collect()
        if env.device.type == "cuda":
            torch.cuda.empty_cache()
    row = {"variant": variant.name, "batch_size": batch_size, **metrics}
    print(row, flush=True)
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256, 512]
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args(argv)
    if min(*args.batch_sizes, args.warmup, args.steps) < 1:
        parser.error("batch sizes, warmup and steps must be positive")

    config = load_config(args.config)
    env = Environment.detect(smoke_test=True)
    if env.world_size != 1:
        parser.error("run the benchmark with one process")
    if env.device.type != "cuda" and (
        config.train.fused_adamw or config.train.precision == "fp16-mixed"
    ):
        parser.error(
            "this configuration needs CUDA; for CPU use configs/smoke-cpu.toml"
        )

    selected = Variant(
        "configured", config.train.precision, config.train.compile_backend
    )
    eager = replace(selected, name="configured-eager", compile_backend=None)
    variants = [
        Variant("fp32-eager", "fp32"),
        replace(eager, name="configured-math", math_only=True),
    ]
    if eager.precision != "fp32":
        variants.append(eager)
    if selected.compile_backend is not None:
        variants.append(selected)
    results = [
        _run_case(
            config, env, variant, config.train.batch_size, args.warmup, args.steps
        )
        for variant in variants
    ]
    scan = []
    for batch_size in sorted(set(args.batch_sizes)):
        result = _run_case(config, env, selected, batch_size, args.warmup, args.steps)
        scan.append(result)
        if result["error"] is not None:
            break

    label = (env.gpu_name or "cpu").replace(" ", "-")
    path = result_path(
        env.base_dir,
        getpass.getuser(),
        "benchmark",
        label,
        os.environ.get("SLURM_JOB_ID"),
    )
    write_result(
        path,
        {
            "environment": env.describe(),
            "config": config_dict(config),
            "warmup_steps": args.warmup,
            "measure_steps": args.steps,
            "variants": results,
            "batch_scan": scan,
        },
    )
    print(f"Benchmark result: {path}")


if __name__ == "__main__":
    main()
