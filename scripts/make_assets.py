"""Render the overview and pipeline tiles from the released models and examples.

Use CUBLAS_WORKSPACE_CONFIG=:4096:8 python scripts/make_assets.py --device cuda
for deterministic CUDA inference. Small rounding differences across systems
and PyTorch versions are expected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

from pdgan import load_model
from pdgan.inference import _composite, _prepare

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
ASSETS = ROOT / "docs" / "assets"
HIGHLIGHTS = ("Sunset ridge", "Sandstone arch", "HDTF #454", "Side light")


def montage(rows: list[list[Image.Image]]) -> Image.Image:
    width, gap, margin, top = 256, 8, 14, 54
    sheet = Image.new(
        "RGB",
        (5 * width + 4 * gap + 2 * margin, top + (width + gap) * len(rows) + margin - gap),
        "#f7faf9",
    )
    draw = ImageDraw.Draw(sheet)
    headings = ["Masked input", "Sample 1", "Sample 2", "Sample 3", "Sample 4"]
    for col, label in enumerate(headings):
        x = margin + col * (width + gap)
        draw.text(
            (x + width // 2, top // 2),
            label,
            fill="#173844" if col == 0 else "#066d61",
            font=ImageFont.load_default(size=23),
            anchor="mm",
        )
        for i, row in enumerate(rows):
            sheet.paste(row[col], (x, top + i * (width + gap)))
    return sheet


@torch.inference_mode()
def main(device: str):
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    tiles = ASSETS / "tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    samples = {s["label"]: s for s in json.loads((EXAMPLES / "index.json").read_text())}
    rows = []
    model = None
    for title in HIGHLIGHTS:
        s = samples[title]
        if model is None or model.domain != s["model"]:
            model = load_model(s["model"], device)
        with Image.open(EXAMPLES / s["image"]) as image, Image.open(EXAMPLES / s["mask"]) as mask:
            white = Image.new("RGB", image.size, "white")
            masked = Image.composite(white, image, mask)
            outputs = model.generate(image, mask, seed=s["seed"], count=4)
            rows.append([masked, *outputs])
            if title == HIGHLIGHTS[0]:
                rgb, valid = _prepare(image, mask, model.device)
                prior = _composite(model.prior(rgb, valid), rgb, valid)
                for name, tile in zip(
                    ("input", "mask", "prior", "z1", "z2", "z3"),
                    (masked, mask, prior, *outputs[:3]),
                    strict=True,
                ):
                    tile.save(tiles / f"{name}.png")
    montage(rows).save(ASSETS / "pdgan-preview.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    main(parser.parse_args().device)
