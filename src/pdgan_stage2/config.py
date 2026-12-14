"""Validated settings for the two released PD-GAN training recipes."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .completed_global import GlobalSettings
from .completed_hinge import HingeSettings


@dataclass(frozen=True)
class Config:
    train_manifest: str = "data/general/train.jsonl"
    validation_manifest: str = "data/general/validation.jsonl"
    prior_checkpoint: str = "general"
    lpips_backbone_weights: str = "weights/alexnet-owt-7be5be79.pth"
    lpips_calibration_weights: str = "weights/lpips-v0.1-alex.pth"
    face_masks: bool = False
    mask_min_fraction: float = 0.1
    mask_max_fraction: float = 0.4
    seed: int = 2019
    image_size: int = 256
    z_dim: int = 128
    base_channels: int = 64
    discriminator_channels: int = 64
    discriminator_scales: int = 2
    discriminator_layers: int = 4
    batch_size: int = 256
    microbatch_size: int = 4
    workers: int = 4
    learning_rate: float = 0.0002
    beta1: float = 0.0
    beta2: float = 0.9
    max_steps: int = 29_000
    amp: str = "bf16"
    grad_clip: float = 0.0
    ema_half_life_images: int = 10_000
    memory_budget_gib: float = 30.0
    log_every: int = 10
    save_every: int = 500
    keep_checkpoints: int = 2
    evaluate_every: int = 500
    validation_images: int = 16
    evaluation_variants: int = 4
    evaluation_seed: int = 20261030
    diversity: HingeSettings = field(default_factory=HingeSettings)
    global_d: GlobalSettings = field(default_factory=GlobalSettings)

    def __post_init__(self):
        for name in (
            "z_dim",
            "base_channels",
            "discriminator_channels",
            "discriminator_scales",
            "discriminator_layers",
            "batch_size",
            "microbatch_size",
            "max_steps",
            "ema_half_life_images",
            "log_every",
            "save_every",
            "keep_checkpoints",
            "evaluate_every",
            "validation_images",
            "evaluation_variants",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("seed", "evaluation_seed", "workers"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.image_size != 256 or self.amp not in ("fp32", "bf16"):
            raise ValueError("Expected 256px images with fp32 or bf16 precision")
        if self.base_channels < 2 or self.discriminator_layers < 2:
            raise ValueError("Network width or depth too small")
        if self.batch_size % self.microbatch_size:
            raise ValueError("batch_size must be divisible by microbatch_size")
        if self.microbatch_size % self.global_d.group_size:
            raise ValueError("microbatch_size must be divisible by global_d.group_size")
        if self.global_d.r1_images > self.batch_size:
            raise ValueError("global_d.r1_images must be less than or equal to batch_size")
        if (
            type(self.face_masks) is not bool
            or not 0 < self.mask_min_fraction < self.mask_max_fraction < 1
        ):
            raise ValueError("Invalid mask settings")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("Invalid Adam betas")
        for name in ("learning_rate", "grad_clip", "memory_budget_gib"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0 or self.grad_clip < 0 or self.memory_budget_gib <= 0:
            raise ValueError("Invalid optimizer or memory setting")

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        fields = dict(value)
        fields["global_d"] = GlobalSettings(**fields.get("global_d", {}))
        fields["diversity"] = HingeSettings(**fields.get("diversity", {}))
        return cls(**fields)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    def generator_kwargs(self):
        return {
            "base_channels": self.base_channels,
            "z_dim": self.z_dim,
            "profile": "spade_spd",
            "upsample": "nearest",
            "multiscale_latent": True,
            "spd_formulation": "residual_affine",
        }

    def discriminator_kwargs(self):
        return {
            "base_channels": self.discriminator_channels,
            "num_scales": self.discriminator_scales,
            "n_layers": self.discriminator_layers,
            "conditioning": "prior_rgb",
        }
