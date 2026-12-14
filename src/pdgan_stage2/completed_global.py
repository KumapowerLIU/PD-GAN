"""Whole-image ResNet discriminator and logistic loss schedule."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

KIND = "global_resnet_d"


@dataclass(frozen=True)
class GlobalSettings:
    start_step: int = 0
    weight: float = 1.0
    warmup: int = 250
    ramp: int = 250
    r1_gamma: float = 10.0
    r1_interval: int = 16
    r1_images: int = 64
    group_size: int = 4
    base_channels: int = 64
    max_channels: int = 512
    seed: int = 2027
    kind: str = KIND

    def __post_init__(self):
        if self.kind != KIND:
            raise ValueError("Not a global discriminator recipe")
        for name in ("start_step", "warmup", "ramp"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        for name in (
            "r1_interval",
            "r1_images",
            "group_size",
            "base_channels",
            "max_channels",
            "seed",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("weight", "r1_gamma"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if self.r1_images % self.group_size:
            raise ValueError("r1_images must be a multiple of group_size")

    def as_dict(self):
        return asdict(self)

    def generator_scale(self, step):
        """Weight of the global term for the update that starts at ``step``."""
        elapsed = step - self.start_step - self.warmup
        if elapsed < 0:
            return 0.0
        return self.weight * (1.0 if self.ramp == 0 else min(1.0, (elapsed + 1) / self.ramp))


def minibatch_std(values, group_size):
    """StyleGAN2 minibatch std over contiguous groups, so microbatches align."""
    batch, channels, height, width = values.shape
    if batch % group_size:
        raise ValueError("Batch must be a multiple of the minibatch-std group size")
    grouped = values.float().reshape(batch // group_size, group_size, channels, height, width)
    std = (grouped.var(1, unbiased=False) + 1e-8).sqrt().mean((1, 2, 3))
    feature = std.repeat_interleave(group_size).reshape(batch, 1, 1, 1).expand(-1, 1, height, width)
    return torch.cat((values, feature.to(values.dtype)), 1)


ACTIVATION_GAIN = math.sqrt(2)


def _act(values):
    """LeakyReLU with the StyleGAN2 gain, so activations keep unit scale."""
    return F.leaky_relu(values, 0.2) * ACTIVATION_GAIN


class EqualConv2d(nn.Module):
    """Equalized learning rate with 1/sqrt(fan_in) runtime scaling."""

    def __init__(self, inputs, outputs, kernel, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(outputs, inputs, kernel, kernel))
        self.bias = nn.Parameter(torch.zeros(outputs)) if bias else None
        self.scale, self.padding = 1 / math.sqrt(inputs * kernel * kernel), kernel // 2

    def forward(self, values):
        return F.conv2d(values, self.weight * self.scale, self.bias, padding=self.padding)


class EqualLinear(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(outputs, inputs))
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.scale = 1 / math.sqrt(inputs)

    def forward(self, values):
        return F.linear(values, self.weight * self.scale, self.bias)


class _Block(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.conv0 = EqualConv2d(inputs, inputs, 3)
        self.conv1 = EqualConv2d(inputs, outputs, 3)
        self.skip = EqualConv2d(inputs, outputs, 1, bias=False)

    def forward(self, values):
        skip = self.skip(F.avg_pool2d(values, 2))
        values = _act(self.conv0(values))
        values = _act(self.conv1(F.avg_pool2d(values, 2)))
        return (values + skip) / math.sqrt(2)


class GlobalDiscriminator(nn.Module):
    """256 px completed RGB + hole mask -> one logit; 256 -> 4 px in six blocks."""

    def __init__(self, base_channels=64, max_channels=512, group_size=4, image_size=256):
        super().__init__()
        self.group_size, self.image_size = group_size, image_size
        width = [min(base_channels * 2**i, max_channels) for i in range(7)]
        self.from_rgb = EqualConv2d(4, width[0], 1)
        self.blocks = nn.ModuleList(_Block(width[i], width[i + 1]) for i in range(6))
        self.conv = EqualConv2d(width[6] + 1, width[6], 3)
        self.fc = EqualLinear(width[6] * 16, width[6])
        self.out = EqualLinear(width[6], 1)
        self.widths = width

    def architecture(self):
        return {
            "name": "global_resnet_d_v2_equalized_lr",
            "widths": self.widths,
            "group_size": self.group_size,
            "inputs": "completed_rgb_minus1_1_plus_hole_mask",
            "output": "one_logit",
        }

    def forward(self, image, valid):
        if (
            image.shape[1:] != (3, self.image_size, self.image_size)
            or valid.shape != image[:, :1].shape
        ):
            raise ValueError("Global discriminator expects Bx3x256x256 RGB and a Bx1 mask")
        values = torch.cat((image, (~valid).to(image.dtype)), 1)
        values = _act(self.from_rgb(values))
        for block in self.blocks:
            values = block(values)
        values = _act(self.conv(minibatch_std(values, self.group_size)))
        values = _act(self.fc(values.flatten(1)))
        return self.out(values).float().squeeze(1)


def build_global(settings):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(settings.seed)
        return GlobalDiscriminator(
            settings.base_channels, settings.max_channels, settings.group_size
        )
