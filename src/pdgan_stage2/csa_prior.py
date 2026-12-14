"""Frozen CSA stage-one rough prior, with no dependency on a mutable CSA checkout.

The minimal network below is topology/state-key identical to RoughNetwork and
RoughInpaintingModel in the modern CSA source pinned by SOURCE_SHA256. Those
hashes identify the reference we vendored, not source metadata absent from old
CSA checkpoints. The checkpoint itself is pinned independently by file SHA256.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import re
from pathlib import Path

import torch
from torch import Tensor, nn

from .prior import tensor_digest

EXPORT_FORMAT = "pdgan_frozen_csa_stage1_v1"
ARCHITECTURE = "csa_stage1_rough_unet_v1"
ADAPTER = "rgb01_to_minus1_1_valid_to_hole_checkpoint_fill_raw_rough_fp32_v1"
TRAINING_SEMANTICS = "stage1_rough_l1_v1"
LPIPS_TRAINING_SEMANTICS = "stage1_rough_l1_completed_lpips_v1"
SOURCE_SHA256 = {
    "networks.py": "754f16d043c5d6794fc590b4f3acbbe168d9b63f33c034c0f0d3a56bcb455d90",
    "stage1.py": "e7c5c829f299d87b911862fe0041147fe98d4352d4b0a4edd7322d776a7ebff5",
}


def _integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"CSA {name} must be an integer >= {minimum}")
    return value


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _loss_semantics(semantics, lpips_weight):
    if (
        type(lpips_weight) not in (int, float)
        or not math.isfinite(lpips_weight)
        or lpips_weight < 0
    ):
        raise ValueError("Invalid CSA stage-one LPIPS weight")
    expected = LPIPS_TRAINING_SEMANTICS if lpips_weight > 0 else TRAINING_SEMANTICS
    if semantics != expected:
        raise ValueError("CSA stage-one training semantics disagree with its LPIPS configuration")


class CSARoughNetwork(nn.Module):
    """Exact vendored CSA RoughNetwork; affine IN, skip U-Net, tanh RGB head."""

    def __init__(self, width=64, depth=8):
        super().__init__()
        _integer(width, "width")
        _integer(depth, "depth", 4)
        channels = [3, *(width * min(2**i, 8) for i in range(depth))]
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for i in range(depth):
            layers = [] if i == 0 else [nn.LeakyReLU(0.2)]
            layers.append(nn.Conv2d(channels[i], channels[i + 1], 4, 2, 1))
            if 0 < i < depth - 1:
                layers.append(nn.InstanceNorm2d(channels[i + 1], affine=True))
            self.encoder.append(nn.Sequential(*layers))
        for i in range(depth - 1, -1, -1):
            incoming = channels[i + 1] * (1 if i == depth - 1 else 2)
            layers = [nn.ReLU(), nn.ConvTranspose2d(incoming, channels[i], 4, 2, 1)]
            layers.append(nn.InstanceNorm2d(channels[i], affine=True) if i else nn.Tanh())
            self.decoder.append(nn.Sequential(*layers))

    def forward(self, x):
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
        for i, layer in enumerate(self.decoder):
            if i:
                x = torch.cat((x, skips[-1 - i]), dim=1)
            x = layer(x)
        return x


class _CSARoughModel(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.width, self.depth = width, depth
        self.rough = CSARoughNetwork(width, depth)
        self.register_buffer("fill", torch.tensor([123, 104, 117]).view(1, 3, 1, 1) / 127.5 - 1)

    def forward(self, image, hole):
        return self.rough(torch.where(hole, self.fill.to(image.dtype), image))


def _make_model(width, depth):
    # Reconstructing a frozen prior must not advance stage-two initialization RNG.
    with torch.random.fork_rng(devices=[]):
        return _CSARoughModel(width, depth).float().eval().requires_grad_(False)


def _load_state(model, state):
    expected = model.state_dict()
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("CSA rough generator keys differ from the configured architecture")
    for name, target in expected.items():
        value = state[name]
        if (
            not isinstance(value, Tensor)
            or value.layout != torch.strided
            or value.shape != target.shape
            or value.dtype != target.dtype
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(f"Invalid CSA rough generator tensor: {name}")
    # Use the actual checkpoint fill, not a newly constructed model's default.
    if bool((state["fill"].abs() > 1).any()):
        raise ValueError("CSA fill must be RGB in [-1,1]")
    model.load_state_dict(state, strict=True)


class FrozenCSAPrior(nn.Module):
    """Accept RGB [0,1] and True=visible; return raw rough RGB [-1,1]."""

    def __init__(self, model, provenance):
        super().__init__()
        self.model = model.float().eval().requires_grad_(False)
        self.provenance = copy.deepcopy(provenance)
        self.eval()

    def train(self, mode=True):
        # Outer trainer .train() must never change this frozen model's mode.
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, rgb01, valid):
        if (
            rgb01.ndim != 4
            or rgb01.shape[0] < 1
            or rgb01.shape[1] != 3
            or not rgb01.is_floating_point()
            or not bool(torch.isfinite(rgb01).all())
            or bool((rgb01 < 0).any())
            or bool((rgb01 > 1).any())
        ):
            raise ValueError("CSA prior expects finite Bx3xHxW RGB in [0,1]")
        if (
            valid.shape != rgb01[:, :1].shape
            or valid.dtype != torch.bool
            or valid.device != rgb01.device
        ):
            raise ValueError("CSA prior expects a matching boolean valid mask on the image device")
        divisor = 2**self.model.depth
        if any(size < divisor or size % divisor for size in rgb01.shape[-2:]):
            raise ValueError(f"CSA image dimensions must be positive multiples of {divisor}")
        if self.model.fill.device != rgb01.device:
            raise ValueError("CSA prior and RGB must be on the same device")
        if any(value.dtype != torch.float32 for value in self.model.state_dict().values()):
            raise ValueError("Frozen CSA parameters and buffers must remain FP32")
        self.model.eval()
        with torch.autocast(rgb01.device.type, enabled=False):
            raw = self.model(rgb01.float().mul(2).sub(1), ~valid)
        if not bool(torch.isfinite(raw).all()) or bool((raw.abs() > 1).any()):
            raise FloatingPointError("CSA prior produced nonfinite or unbounded RGB")
        # In particular, no torch.where(valid, real, raw): SPD receives raw prior.
        return raw.detach()

    @classmethod
    def from_checkpoint(cls, path, expected_sha256="", *, allow_test_fixture=False):
        path = Path(path).expanduser().resolve(strict=True)
        if expected_sha256 and not _sha256(expected_sha256):
            raise ValueError("Expected CSA checkpoint SHA256 must be a full lowercase digest")
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            digest = hashlib.sha256()
            for block in iter(lambda: stream.read(8 * 1024**2), b""):
                digest.update(block)
            checksum = digest.hexdigest()
            if expected_sha256 and checksum != expected_sha256:
                raise ValueError("CSA checkpoint SHA256 mismatch")
            stream.seek(0)
            payload = torch.load(stream, map_location="cpu", weights_only=True)
            after = os.fstat(stream.fileno())
            if any(
                getattr(before, key) != getattr(after, key)
                for key in ("st_size", "st_mtime_ns", "st_ctime_ns")
            ):
                raise ValueError("CSA checkpoint changed while hashing/loading")
        if (
            not isinstance(payload, dict)
            or payload.get("format_version") != "stage1_v1"
            or payload.get("kind") != "csa_stage1"
            or type(payload.get("stage")) is not int
            or payload["stage"] != 1
        ):
            raise ValueError("Expected a CSA stage1_v1 / csa_stage1 rough-only checkpoint")
        flags = [payload.get(name, False) for name in ("fixture", "test_fixture")]
        if any(type(flag) is not bool for flag in flags):
            raise ValueError("CSA fixture flags must be boolean")
        fixture = any(flags)
        if fixture and not allow_test_fixture:
            raise ValueError("CSA test-fixture checkpoints cannot be used for production")
        step = _integer(payload.get("global_step"), "global_step", 0)
        config = payload.get("config")
        if (
            not isinstance(config, dict)
            or not isinstance(config.get("model"), dict)
            or not isinstance(config.get("train"), dict)
        ):
            raise TypeError("CSA checkpoint lacks model/train configuration")
        width, depth = config["model"].get("width"), config["model"].get("depth")
        lpips_weight = config["train"].get("lpips_weight", 0.0)
        semantics = payload.get("training_semantics")
        _loss_semantics(semantics, lpips_weight)
        model = _make_model(width, depth)
        state = payload.get("generator")
        _load_state(model, state)
        provenance = {
            "checkpoint": str(path),
            "checkpoint_sha256": checksum,
            "step": step,
            "architecture": {"name": ARCHITECTURE, "width": width, "depth": depth},
            "selection": "generator",
            "frozen": True,
            "adapter": ADAPTER,
            "format_version": "stage1_v1",
            "kind": "csa_stage1",
            "stage": 1,
            "training_semantics": semantics,
            "stage1_lpips_weight": lpips_weight,
            "reference_source": SOURCE_SHA256.copy(),
            "fill_rgb_minus1_1": state["fill"].flatten().tolist(),
            "state_sha256": tensor_digest(state),
            "fixture": fixture,
        }
        return cls(model, provenance)

    def export(self):
        state = {
            key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()
        }
        if tensor_digest(state) != self.provenance["state_sha256"]:
            raise RuntimeError("Frozen CSA prior changed during training")
        return {
            "format": EXPORT_FORMAT,
            "provenance": copy.deepcopy(self.provenance),
            "state": state,
        }

    @classmethod
    def from_export(cls, payload, *, allow_test_fixture=False):
        if not isinstance(payload, dict) or payload.get("format") != EXPORT_FORMAT:
            raise ValueError("Expected an exported frozen CSA stage-one prior")
        meta = payload.get("provenance")
        if not isinstance(meta, dict):
            raise TypeError("Frozen CSA export lacks provenance")
        if type(meta.get("fixture")) is not bool or (meta["fixture"] and not allow_test_fixture):
            raise ValueError("CSA test-fixture exports cannot be used for production")
        if (
            meta.get("selection") != "generator"
            or meta.get("frozen") is not True
            or meta.get("adapter") != ADAPTER
            or meta.get("format_version") != "stage1_v1"
            or meta.get("kind") != "csa_stage1"
            or type(meta.get("stage")) is not int
            or meta["stage"] != 1
            or meta.get("reference_source") != SOURCE_SHA256
            or not _sha256(meta.get("checkpoint_sha256"))
        ):
            raise ValueError("Frozen CSA export semantics or source identity changed")
        _integer(meta.get("step"), "source step", 0)
        _loss_semantics(meta.get("training_semantics"), meta.get("stage1_lpips_weight"))
        arch = meta.get("architecture")
        if (
            not isinstance(arch, dict)
            or set(arch) != {"name", "width", "depth"}
            or arch["name"] != ARCHITECTURE
        ):
            raise ValueError("Frozen CSA architecture changed")
        model = _make_model(arch["width"], arch["depth"])
        state = payload.get("state")
        _load_state(model, state)
        if tensor_digest(state) != meta.get("state_sha256"):
            raise ValueError("Frozen CSA state SHA256 mismatch")
        if state["fill"].flatten().tolist() != meta.get("fill_rgb_minus1_1"):
            raise ValueError("Frozen CSA fill differs from its provenance")
        return cls(model, meta)
