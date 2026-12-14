"""Load an EMA bundle and sample one or more completions of a masked image."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from safetensors import safe_open
from torch import Tensor, nn

from pdgan_stage2.networks import SPDNormGenerator
from pdgan_stage2.prior import prior_from_export, tensor_digest

REPO_ID = "KumaPower/PD-GAN"
RELEASES = {
    "general": "d762554db87e5b5533c17b950615d511380d25a7bcb38b6e5ed29cbd0e1b941a",
    "face": "657ce3a4e6c201d1799800fecb8d84330341a9bbcc44b10afac7bfe773dd930e",
}
SIZE = (256, 256)


def _resolve(source: str | Path) -> Path:
    if source not in RELEASES:
        return Path(source).expanduser().resolve(strict=True)
    filename = f"pdgan-{source}.safetensors"
    if directory := os.environ.get("PDGAN_WEIGHTS_DIR"):
        path = Path(directory).expanduser() / filename
    else:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=REPO_ID, filename=filename, token=False))
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(block)
    if sha.hexdigest() != RELEASES[source]:
        raise ValueError(f"SHA-256 mismatch for {filename}. Check the weight file.")
    return path


def _read(source: str | Path, device: torch.device, *, prior_only: bool):
    path = _resolve(source)
    # Network construction initializes parameters. Keep the caller's CPU RNG intact.
    with torch.random.fork_rng(devices=[]), safe_open(str(path), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != "pdgan_ema_v1" or meta.get("domain") not in RELEASES:
            raise ValueError("Expected a PD-GAN EMA safetensors bundle")
        if source in RELEASES and meta["domain"] != source:
            raise ValueError("Checkpoint domain does not match the requested model")

        keys = f.keys()

        def state(prefix: str):
            return {k[len(prefix) :]: f.get_tensor(k) for k in keys if k.startswith(prefix)}

        prior = (
            prior_from_export(
                {
                    "format": meta["prior_format"],
                    "provenance": json.loads(meta["prior"]),
                    "state": state("prior."),
                },
                expected_kind="csa_stage1",
            )
            .eval()
            .requires_grad_(False)
            .to(device)
        )
        if prior_only:
            return prior
        ema = state("ema.")
        if tensor_digest(ema) != meta["ema_sha256"]:
            raise ValueError("Generator digest mismatch")
        generator = SPDNormGenerator()
        generator.load_state_dict(ema, strict=True, assign=True)
        generator.eval().requires_grad_(False).to(device)
        return PDGAN(prior, generator, device, meta["domain"], int(meta["step"]))


def load_prior(source: str | Path = "general", device: str | torch.device = "cpu") -> nn.Module:
    """Load only the frozen CSA module for a fresh PD-GAN training run."""
    return _read(source, torch.device(device), prior_only=True)


def load_model(source: str | Path = "general", device: str | torch.device = "cpu") -> PDGAN:
    """Load 'general', 'face', or a local file produced by scripts/export_release.py."""
    return _read(source, torch.device(device), prior_only=False)


def _prepare(image: Image.Image, mask: Image.Image, device: torch.device) -> tuple[Tensor, Tensor]:
    image, mask = ImageOps.exif_transpose(image), ImageOps.exif_transpose(mask)
    if image.size != mask.size:
        raise ValueError("Image and mask must have the same dimensions after EXIF rotation")
    image = image.convert("RGB").resize(SIZE, Image.Resampling.BICUBIC)
    rgba = mask.convert("RGBA")
    mask = Image.new("L", mask.size, 0)
    mask.paste(rgba.convert("L"), mask=rgba.getchannel("A"))
    mask = mask.resize(SIZE, Image.Resampling.NEAREST)
    valid = np.array(mask) < 128
    if valid.all() or not valid.any():
        raise ValueError("Use a mask with both white holes and black visible pixels")
    rgb = torch.from_numpy(np.array(image)).permute(2, 0, 1)[None].to(device).float() / 255
    return rgb, torch.from_numpy(valid)[None, None].to(device)


def _composite(prediction: Tensor, rgb: Tensor, valid: Tensor) -> Image.Image:
    result = torch.where(valid, rgb, (prediction + 1) * 0.5)
    pixels = result[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0)
    return Image.fromarray(pixels.cpu().numpy())


@dataclass
class PDGAN:
    prior: nn.Module
    generator: nn.Module
    device: torch.device
    domain: str
    step: int

    @torch.inference_mode()
    def generate(
        self, image: Image.Image, mask: Image.Image, *, seed: int = 42, count: int = 4
    ) -> list[Image.Image]:
        """Sample consecutive seeds. White marks missing pixels, black preserves RGB."""
        if type(count) is not int or not 1 <= count <= 8:
            raise ValueError("count must be between 1 and 8")
        if type(seed) is not int or not 0 <= seed <= 2**63 - count:
            raise ValueError("Use nonnegative seeds below 2**63")
        rgb, valid = _prepare(image, mask, self.device)
        coarse = self.prior(rgb, valid)
        images = []
        for i in range(count):
            rng = torch.Generator(device="cpu").manual_seed(seed + i)
            z = torch.randn((1, 128), generator=rng, dtype=torch.float32, device="cpu")
            pred = self.generator(z.to(self.device), coarse, valid)
            images.append(_composite(pred, rgb, valid))
        return images
