"""Train PD-GAN or sample completions from an image and a mask."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

from .inference import load_model


def main():
    parser = argparse.ArgumentParser(prog="pdgan", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train or resume a 256px PD-GAN on Linux")
    train.add_argument("--config", required=True, help="Training recipe in JSON format")
    train.add_argument("--output", required=True, help="Run directory")
    train.add_argument("--resume", help="Path to the run's latest.pt")
    train.add_argument(
        "--max-updates", type=int, help="Stop and save after this many additional updates"
    )
    train.add_argument("--device", choices=("cuda", "cpu"), default="cuda")

    infer = commands.add_parser("infer", help="Sample completions from a binary mask")
    infer.add_argument("--image", type=Path, required=True)
    infer.add_argument("--mask", type=Path, required=True, help="White = hole, black = keep")
    infer.add_argument(
        "--model", default="general", help="general, face or a local .safetensors file"
    )
    infer.add_argument("--seed", type=int, default=42)
    infer.add_argument("--count", type=int, default=4, choices=range(1, 9))
    infer.add_argument("--output", type=Path, default=Path("outputs"))
    infer.add_argument("--device", default="cpu", help="cpu, cuda or cuda:0")
    args = parser.parse_args()
    if args.command == "train":
        if args.max_updates is not None and args.max_updates < 1:
            train.error("--max-updates must be positive")
        from pdgan_stage2.train import run

        return run(args)

    with Image.open(args.image) as image, Image.open(args.mask) as mask:
        model = load_model(args.model, device=args.device)
        results = model.generate(image, mask, seed=args.seed, count=args.count)
    args.output.mkdir(parents=True, exist_ok=True)
    for seed, result in enumerate(results, args.seed):
        path = args.output / f"{args.image.stem}-{model.domain}-{seed}.png"
        result.save(path)
        print(path)
