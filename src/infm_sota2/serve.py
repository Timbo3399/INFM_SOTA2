"""Startet die OpenAI-kompatible Chat-API für einen Checkpoint.

Der Checkpoint enthält nur Gewichte und einfache Metadaten. Modellklasse und
Architektur kommen deshalb aus derselben TOML-Datei wie beim Training::

    uv run python -m infm_sota2 serve \\
        --config configs/smoltalk-small-pretrained.toml \\
        --checkpoint checkpoints/smoltalk-small-pretrained-gpus1.pth

Temperatur und Top-k stammen aus der Tabelle ``[generation]``, jede Anfrage
kann sie überschreiben. Ohne ``max_tokens`` in der Anfrage antwortet das Modell
wie bei OpenAI bis zum EOT-Token oder bis der Kontext voll ist, mit
``--max-tokens`` höchstens so viele Tokens. ``max_new_tokens`` in
``[generation]`` gilt nur für die Beispiele im Report.

Ohne ``--device`` läuft die API auf der GPU, falls eine verfügbar ist, sonst auf
der CPU. Auf einer GPU ab Ampere rechnet sie in bfloat16, sonst in float32.
"""

import argparse
from pathlib import Path

import tiktoken
import torch
import uvicorn

from infm_sota2.api import ModelEngine, SamplingDefaults, create_app
from infm_sota2.config import load_config
from infm_sota2.loop import load_checkpoint
from infm_sota2.model import MODEL_CLASSES


def load_engine(
    config_path: Path,
    checkpoint_path: Path,
    model_name: str | None = None,
    device_name: str = "auto",
    dtype_name: str = "auto",
    max_tokens: int | None = None,
) -> ModelEngine:
    """Baut das Modell aus der TOML, lädt den Checkpoint und gibt die Engine zurück."""
    config = load_config(config_path)
    context_length = config.model["context_length"]
    assert isinstance(context_length, int)  # load_config hat den Typ geprüft

    model = MODEL_CLASSES[config.model_class](config.model)
    metadata = load_checkpoint(checkpoint_path, model)
    device = _device(device_name)
    dtype = _dtype(dtype_name, device)
    # Nur die Gewichte, die RoPE-Tabellen bleiben float32 wie im Training. Vor
    # dem Verschieben, damit die GPU nie die float32-Fassung halten muss.
    for param in model.parameters():
        param.data = param.data.to(dtype)
    model.to(device).eval()

    defaults = SamplingDefaults(
        temperature=config.generation.temperature,
        max_new_tokens=max_tokens,
        top_k=config.generation.top_k,
    )
    step = metadata.get("step", "?")
    loss = metadata.get("val_loss")
    loss_text = f"{loss:.3f}" if isinstance(loss, float) else "?"
    dtype_text = str(dtype).removeprefix("torch.")
    print(
        f"{model_name or config.name}: {checkpoint_path} geladen "
        f"(Schritt {step}, Val-Loss {loss_text}, Gerät {device}, {dtype_text})"
    )
    return ModelEngine(
        model,
        tiktoken.get_encoding("gpt2"),
        model_name or config.name,
        context_length,
        defaults=defaults,
    )


def _dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        # bfloat16 rechnen GPUs erst ab Ampere (8.0) selbst, die CPU meist langsam
        ampere = device.type == "cuda" and torch.cuda.get_device_capability(device) >= (
            8,
            0,
        )
        return torch.bfloat16 if ampere else torch.float32
    return {"float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"CUDA ist nicht verfügbar, --device {name} geht nicht")
    return device


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m infm_sota2 serve",
        description="OpenAI-kompatible Chat-API für einen Checkpoint starten",
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-name", help="Modell-ID in der API statt config.name")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda oder cuda:0")
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=("auto", "float32", "bfloat16"),
        help="auto: bfloat16 auf GPUs ab Ampere, sonst float32",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Standard für Anfragen ohne max_tokens, sonst bis der Kontext voll ist",
    )
    args = parser.parse_args(argv)
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens muss mindestens 1 sein")

    engine = load_engine(
        args.config,
        args.checkpoint,
        model_name=args.model_name,
        device_name=args.device,
        dtype_name=args.dtype,
        max_tokens=args.max_tokens,
    )
    app = create_app(engine)
    print(f"API: http://{args.host}:{args.port}/v1  (Dokumentation: /docs)")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
