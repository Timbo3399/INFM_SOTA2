"""Startet die OpenAI-kompatible Chat-API für einen Checkpoint.

Der Checkpoint enthält nur Gewichte und einfache Metadaten. Modellklasse und
Architektur kommen deshalb aus derselben TOML-Datei wie beim Training::

    uv run python -m infm_sota2 serve \\
        --config configs/smoltalk-small-pretrained.toml \\
        --checkpoint checkpoints/smoltalk-small-pretrained-gpus1.pth

Voreinstellungen für Temperatur, Top-k und Tokenzahl stammen aus der Tabelle
``[generation]``; jede Anfrage kann sie überschreiben. Ohne ``--device`` läuft
die API auf der GPU, falls eine verfügbar ist, sonst auf der CPU.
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
) -> ModelEngine:
    """Baut das Modell aus der TOML, lädt den Checkpoint und gibt die Engine zurück."""
    config = load_config(config_path)
    context_length = config.model["context_length"]
    assert isinstance(context_length, int)  # load_config hat den Typ geprüft

    model = MODEL_CLASSES[config.model_class](config.model)
    metadata = load_checkpoint(checkpoint_path, model)
    device = _device(device_name)
    model.to(device).eval()

    defaults = SamplingDefaults(
        temperature=config.generation.temperature,
        max_new_tokens=config.generation.max_new_tokens,
        top_k=config.generation.top_k,
    )
    step = metadata.get("step", "?")
    loss = metadata.get("val_loss")
    loss_text = f"{loss:.3f}" if isinstance(loss, float) else "?"
    print(
        f"{model_name or config.name}: {checkpoint_path} geladen "
        f"(Schritt {step}, Val-Loss {loss_text}, Gerät {device})"
    )
    return ModelEngine(
        model,
        tiktoken.get_encoding("gpt2"),
        model_name or config.name,
        context_length,
        defaults=defaults,
    )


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
    args = parser.parse_args(argv)

    engine = load_engine(
        args.config,
        args.checkpoint,
        model_name=args.model_name,
        device_name=args.device,
    )
    app = create_app(engine)
    print(f"API: http://{args.host}:{args.port}/v1  (Dokumentation: /docs)")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
