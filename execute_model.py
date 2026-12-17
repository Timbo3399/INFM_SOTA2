"""
Load a model via --checkpoint, give it an input text via --input and see what next tokes int genereates
For example "--input I am going to the"
"""

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Text for the model to continue.")
    parser.add_argument("--checkpoint", type=Path, help="Path to the model weights.")
    parser.add_argument("--max-new-tokens", type=int, default=40)
    args = parser.parse_args()
    if not args.input.strip():
        parser.error("--input must contain text")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be at least 1")

    folder = Path(__file__).resolve().parent
    checkpoint = args.checkpoint
    if checkpoint is None:
        repo = folder / "INFM_SOTA2"
        candidates = sorted({
            path.resolve()
            for directory in (Path.cwd(), folder, repo)
            for path in (
                *directory.glob("custom-small-gpus*.pth*"),
                *(directory / "checkpoints").rglob("custom-small-gpus*.pth*"),
            )
            if path.is_file()
        })
        if not candidates:
            parser.error("No custom-small checkpoint found. Pass its path with --checkpoint.")
        if len(candidates) > 1:
            paths = "\n  ".join(str(path) for path in candidates)
            parser.error(f"Choose a checkpoint with --checkpoint:\n  {paths}")
        checkpoint = candidates[0]
    if not checkpoint.is_file():
        parser.error(f"Checkpoint file does not exist: {checkpoint}")

    import tiktoken
    import torch

    from infm_sota2.model import GPT2_SMALL_CONFIG, GPTModelV2
    from infm_sota2.report import complete

    cache = folder / "tiktoken-cache"
    if cache.is_dir():
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(cache))

    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = weights["model_state_dict"]
    context_length = state["pos_emb.weight"].shape[0]
    model = GPTModelV2({**GPT2_SMALL_CONFIG, "context_length": context_length})
    model.load_state_dict(state)
    del state, weights
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    continuation = complete(
        model,
        tiktoken.get_encoding("gpt2"),
        args.input,
        max_new_tokens=args.max_new_tokens,
        context_size=context_length,
        temperature=0.8,
        top_k=40,
        generator=None,
    )
    print(args.input + continuation)


if __name__ == "__main__":
    main()
