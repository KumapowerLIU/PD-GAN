"""Seven-block SPDNorm decoder and conditional multi-scale PatchGAN.

A valid mask is True at observed pixels. Generator and discriminator
inputs are in [-1, 1]. Both networks receive the raw frozen CSA prior.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm as _spectral_norm


def _positive_int(value: int, name: str, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _initialize(layer: nn.Module, initialization: str = "normal") -> nn.Module:
    if initialization == "normal":
        nn.init.normal_(layer.weight, mean=0.0, std=0.02)
    elif initialization == "xavier":
        nn.init.xavier_normal_(layer.weight, gain=0.02)
    else:
        raise ValueError("initialization must be normal or xavier")
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


def _conv(
    inputs: int,
    outputs: int,
    kernel: int,
    *,
    stride: int = 1,
    padding: int = 0,
    bias: bool = True,
    spectral: bool = False,
    initialization: str = "normal",
) -> nn.Module:
    layer = _initialize(
        nn.Conv2d(inputs, outputs, kernel, stride, padding, bias=bias), initialization
    )
    return _spectral_norm(layer) if spectral else layer


def spatial_norm(x: Tensor, epsilon: float = 1e-5) -> Tensor:
    """Normalize each channel over HxW with population variance."""
    if x.ndim != 4 or not x.is_floating_point():
        raise ValueError("Spatial normalization requires floating BxCxHxW")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    variance, mean = torch.var_mean(values, dim=(-2, -1), correction=0, keepdim=True)
    return ((values - mean) * torch.rsqrt(variance + epsilon)).to(x.dtype)


@torch.no_grad()
def hard_map(valid: Tensor, rings: int, kernel_size: int, decay: float = 0.25) -> Tensor:
    """Confidence map: known=1 and new dilation ring i=decay**i.

    The confidence floor applies beyond the last dilation ring.
    Mask operations are parameter free and introduce no artificial border context.
    """
    _positive_int(rings, "rings")
    _positive_int(kernel_size, "kernel_size")
    if not math.isfinite(decay) or not 0 < decay < 1:
        raise ValueError("decay must be finite and strictly between zero and one")
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd")
    if valid.ndim != 4 or valid.shape[1] != 1:
        raise ValueError("valid must have shape Bx1xHxW")
    values = valid.float()
    if not bool(((values == 0) | (values == 1)).all()):
        raise ValueError("valid mask must be binary")
    previous = values
    confidence = values.clone()
    for index in range(1, rings + 1):
        expanded = F.max_pool2d(previous, kernel_size, stride=1, padding=kernel_size // 2)
        confidence = confidence + (expanded - previous) * decay**index
        previous = expanded
    return confidence + (1 - previous) * decay**rings


class SPDNorm(nn.Module):
    """Prior-conditioned normalization with explicit equations and statistics."""

    def __init__(
        self,
        channels: int,
        profile: str = "spade_spd",
        *,
        initialization: str = "normal",
        spd_formulation: str | None = None,
    ):
        super().__init__()
        _positive_int(channels, "channels", 2)
        if profile != "spade_spd" or spd_formulation not in (None, "residual_affine"):
            raise ValueError("Expected the residual-affine SPDNorm decoder")
        self.channels, self.profile = channels, profile
        self.spd_formulation = spd_formulation
        self.mlp_activate = nn.Sequential(
            _conv(3, 128, 3, padding=1, initialization=initialization), nn.ReLU()
        )
        self.mlp_gamma = _conv(128, channels, 3, padding=1, initialization=initialization)
        self.mlp_beta = _conv(128, channels, 3, padding=1, initialization=initialization)

    def forward(self, x: Tensor, prior: Tensor, confidence: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError("SPDNorm feature shape does not match configured channels")
        if prior.shape != (x.shape[0], 3, *x.shape[-2:]):
            raise ValueError("SPDNorm prior must be RGB at feature resolution")
        if confidence.ndim != 4 or confidence.shape[0] != x.shape[0]:
            raise ValueError("SPDNorm confidence must be a matching 4D tensor")
        if confidence.shape[1] not in (1, self.channels) or confidence.shape[-2:] != x.shape[-2:]:
            raise ValueError("SPDNorm confidence must broadcast only across channels")
        activation = self.mlp_activate(prior)
        weight = confidence.to(x.dtype)
        gamma = self.mlp_gamma(activation)
        beta = self.mlp_beta(activation)
        return spatial_norm(x) * (1 + gamma * weight) + beta * weight


class SPDNormResnetBlock(nn.Module):
    """Hard-conditioned two-convolution path plus soft-conditioned shortcut."""

    def __init__(
        self,
        inputs: int,
        outputs: int,
        rings: int,
        mask_kernel: int,
        spectral_norm: bool = True,
        profile: str = "spade_spd",
        *,
        initialization: str = "normal",
        spd_formulation: str | None = None,
    ):
        super().__init__()
        _positive_int(inputs, "inputs", 2)
        _positive_int(outputs, "outputs", 2)
        _positive_int(rings, "rings")
        if mask_kernel < 1 or mask_kernel % 2 != 1:
            raise ValueError("mask_kernel must be positive and odd")
        middle = min(inputs, outputs)
        self.rings, self.mask_kernel, self.profile = rings, mask_kernel, profile
        self.decay = 0.25
        self.conv_0 = _conv(
            inputs, middle, 3, padding=1, spectral=spectral_norm, initialization=initialization
        )
        self.conv_1 = _conv(
            middle, outputs, 3, padding=1, spectral=spectral_norm, initialization=initialization
        )
        self.conv_s = _conv(
            inputs, outputs, 1, bias=False, spectral=spectral_norm, initialization=initialization
        )
        self.norm_0 = SPDNorm(
            inputs, profile, initialization=initialization, spd_formulation=spd_formulation
        )
        self.norm_1 = SPDNorm(
            middle, profile, initialization=initialization, spd_formulation=spd_formulation
        )
        self.norm_s = SPDNorm(
            inputs, profile, initialization=initialization, spd_formulation=spd_formulation
        )
        self.conv_to_f = nn.Sequential(
            _conv(3, 128, 3, padding=1, initialization=initialization),
            nn.InstanceNorm2d(128, affine=False),
            nn.ReLU(),
            _conv(128, inputs, 3, padding=1, initialization=initialization),
        )
        self.attention = nn.Sequential(
            _conv(inputs * 2, inputs, 3, padding=1, initialization=initialization), nn.Sigmoid()
        )

    def forward(
        self,
        x: Tensor,
        prior: Tensor,
        valid_mask: Tensor,
        *,
        latent: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        prior = F.interpolate(prior, size=x.shape[-2:], mode="nearest")
        valid = F.interpolate(valid_mask.detach().float(), size=x.shape[-2:], mode="nearest")
        prior_feature = self.conv_to_f(prior)
        soft = self.attention(torch.cat((prior_feature, x), dim=1))
        soft = valid + (1 - valid) * soft
        hard = hard_map(valid, self.rings, self.mask_kernel, self.decay)
        # The released soft shortcut has no activation before its 1x1 conv.
        shortcut = self.conv_s(self.norm_s(x, prior, soft))
        residual = self.conv_0(F.leaky_relu(self.norm_0(x, prior, hard), negative_slope=0.2))
        residual = self.norm_1(residual, prior, hard)
        if latent is not None:
            affine, gate = latent
            scale, bias = affine.to(residual.dtype)[:, :, None, None].chunk(2, dim=1)
            residual = residual + gate.to(residual.dtype) * (scale * residual + bias)
        residual = self.conv_1(F.leaky_relu(residual, negative_slope=0.2))
        return shortcut + residual


@torch.no_grad()
def _latent_interior_gate(valid_mask: Tensor, edge_width: int) -> Tensor:
    """Smoothly increase the added latent signal with distance into the hole."""
    known = valid_mask.float()
    distance = torch.zeros_like(known)
    for _ in range(edge_width):
        known = F.max_pool2d(known, kernel_size=3, stride=1, padding=1)
        distance += 1 - known
    fraction = distance / edge_width
    return fraction.square() * (3 - 2 * fraction)


class SPDNormGenerator(nn.Module):
    """Decode z with a frozen RGB condition at every spatial scale.

    Both confidence maps are recomputed in each block. Additional latent
    modulation at 16, 32 and 64 px is strongest inside the missing region.
    """

    _SPADE_BLOCK_NAMES = ("head_0", "G_middle_0", "G_middle_1", "up_0", "up_1", "up_2", "up_3")
    _SPADE_UPSAMPLE_BEFORE = frozenset(("G_middle_0", "up_0", "up_1", "up_2", "up_3"))
    _LATENT_SCALES: ClassVar[dict[str, int]] = {"G_middle_1": 16, "up_0": 32, "up_1": 64}
    _LATENT_EDGE_WIDTH = 8
    _SPADE_REFERENCE = "NVlabs/SPADE@fecacc920c1367a038995c45a39c15f6521ca64f:normal"

    def __init__(
        self,
        base_channels: int = 64,
        z_dim: int = 128,
        latent_size: int | None = None,
        spectral_norm: bool = True,
        upsample: str = "nearest",
        profile: str = "spade_spd",
        spd_formulation: str | None = None,
        multiscale_latent: bool = True,
    ):
        super().__init__()
        _positive_int(base_channels, "base_channels", 2)
        _positive_int(z_dim, "z_dim")
        if profile != "spade_spd" or upsample != "nearest":
            raise ValueError("Expected spade_spd with nearest upsampling")
        if spd_formulation not in (None, "residual_affine") or multiscale_latent is not True:
            raise ValueError("Expected residual affine modulation with multi-scale z")
        if latent_size not in (None, 8) or type(spectral_norm) is not bool:
            raise ValueError("Expected an 8x8 latent grid and boolean spectral_norm")
        latent_size, spd_formulation = 8, "residual_affine"
        self.base_channels, self.z_dim, self.latent_size = base_channels, z_dim, latent_size
        self.use_spectral_norm, self.upsample, self.profile = spectral_norm, upsample, profile
        self.spd_formulation = spd_formulation
        self.image_size = 256
        initialization = "xavier"
        self.fc = _initialize(nn.Linear(z_dim, 16 * base_channels * latent_size**2), initialization)
        # Input width, output width (multiples of base_channels) and dilation count.
        specifications = (
            (16, 16, 2),
            (16, 16, 2),
            (16, 16, 2),
            (16, 8, 4),
            (8, 4, 4),
            (4, 2, 4),
            (2, 1, 4),
        )
        for name, (inputs, outputs, rings) in zip(
            self._SPADE_BLOCK_NAMES, specifications, strict=True
        ):
            self.add_module(
                name,
                SPDNormResnetBlock(
                    base_channels * inputs,
                    base_channels * outputs,
                    rings,
                    3,
                    spectral_norm,
                    profile="spade_spd",
                    initialization=initialization,
                    spd_formulation=spd_formulation,
                ),
            )
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_img = _conv(base_channels, 3, 3, padding=1, initialization=initialization)
        self.latent_affines = nn.ModuleDict()
        with torch.random.fork_rng(devices=[]):
            for name in self._LATENT_SCALES:
                block = getattr(self, name)
                affine = nn.Linear(z_dim, 2 * block.conv_1.in_channels)
                nn.init.zeros_(affine.weight)
                nn.init.zeros_(affine.bias)
                self.latent_affines[name] = affine

    def architecture(self) -> dict:
        return {
            "name": "pdgan_spade_spd_multiscale_latent_v1",
            "profile": self.profile,
            "base_channels": self.base_channels,
            "z_dim": self.z_dim,
            "latent_size": self.latent_size,
            "image_size": self.image_size,
            "latent_geometry": "spade_normal_seven_blocks_8x8",
            "topology_reference": self._SPADE_REFERENCE,
            "block_names": list(self._SPADE_BLOCK_NAMES),
            "block_resolutions": [8, 16, 16, 32, 64, 128, 256],
            "upsampling_operations": 5,
            "spectral_norm": self.use_spectral_norm,
            "initialization": "xavier_normal_gain_0.02_before_spectral_parametrization",
            "upsample": "nearest",
            "upsample_convolution": False,
            "normalization": "spatial_population",
            "spd_formulation": self.spd_formulation,
            "modulation": "norm_times_1_plus_D_gamma_plus_D_beta",
            "soft_shortcut": "always_learned_1x1_no_activation",
            "conditioning_channels": 128,
            "hard_map_decay": 0.25,
            "hard_map_rings": [getattr(self, name).rings for name in self._SPADE_BLOCK_NAMES],
            "hard_map_kernels": [3] * 7,
            "hard_map_schedule_source": "explicit_resolution_based_adaptation_to_seven_blocks",
            "hard_map_interior": "decay_to_ring_count_floor",
            "mask_one": "valid",
            "rgb_range": "minus_one_to_one",
            "multiscale_latent": {
                "resolutions": list(self._LATENT_SCALES.values()),
                "insertion": "after_second_hard_spd_norm_before_activation_and_convolution",
                "affine_initialization": "zero",
                "gate": "area_pooled_smoothstep_chebyshev_interior",
                "edge_width_pixels": self._LATENT_EDGE_WIDTH,
            },
        }

    def forward(self, z: Tensor, prior: Tensor, valid_mask: Tensor) -> Tensor:
        if z.ndim != 2 or z.shape[1] != self.z_dim or not z.is_floating_point():
            raise ValueError("z must be floating Bxz_dim")
        expected = (z.shape[0], 3, self.image_size, self.image_size)
        if prior.shape != expected or not prior.is_floating_point():
            raise ValueError(f"prior must be floating RGB with shape {expected}")
        if valid_mask.shape != (z.shape[0], 1, self.image_size, self.image_size):
            raise ValueError("valid_mask must be Bx1xHxW matching the output image")
        values = self.fc(z).reshape(
            z.shape[0], 16 * self.base_channels, self.latent_size, self.latent_size
        )
        affines = self.latent_affines
        gate = _latent_interior_gate(valid_mask, self._LATENT_EDGE_WIDTH)
        for name in self._SPADE_BLOCK_NAMES:
            if name in self._SPADE_UPSAMPLE_BEFORE:
                values = self.up(values)
            block = getattr(self, name)
            if name in affines:
                size = self.image_size // self._LATENT_SCALES[name]
                latent = affines[name](z), F.avg_pool2d(gate, kernel_size=size, stride=size)
                values = block(values, prior, valid_mask, latent=latent)
            else:
                values = block(values, prior, valid_mask)
        return self.conv_img(F.leaky_relu(values, negative_slope=0.2)).tanh()


class _PatchDiscriminator(nn.Module):
    def __init__(
        self, base_channels: int, n_layers: int, spectral_norm: bool, initialization: str = "normal"
    ):
        super().__init__()
        width = base_channels
        groups = [
            nn.Sequential(
                _conv(6, width, 4, stride=2, padding=2, initialization=initialization),
                nn.LeakyReLU(0.2),
            )
        ]
        for index in range(1, n_layers):
            previous, width = width, min(width * 2, 512)
            stride = 1 if index == n_layers - 1 else 2
            groups.append(
                nn.Sequential(
                    _conv(
                        previous,
                        width,
                        4,
                        stride=stride,
                        padding=2,
                        bias=False,
                        spectral=spectral_norm,
                        initialization=initialization,
                    ),
                    nn.InstanceNorm2d(width, affine=False),
                    nn.LeakyReLU(0.2),
                )
            )
        groups.append(nn.Sequential(_conv(width, 1, 4, padding=2, initialization=initialization)))
        self.groups = nn.ModuleList(groups)

    def forward(self, values: Tensor) -> list[Tensor]:
        result = []
        for group in self.groups:
            values = group(values)
            result.append(values)
        return result


class MultiscaleDiscriminator(nn.Module):
    """Judge completed RGB concatenated with the frozen three-channel prior."""

    def __init__(
        self,
        base_channels: int = 64,
        num_scales: int = 2,
        n_layers: int = 4,
        spectral_norm: bool = True,
        conditioning: str = "prior_rgb",
    ):
        super().__init__()
        _positive_int(base_channels, "base_channels")
        _positive_int(num_scales, "num_scales")
        _positive_int(n_layers, "n_layers", 2)
        if type(spectral_norm) is not bool:
            raise ValueError("spectral_norm must be bool")
        if conditioning != "prior_rgb":
            raise ValueError("Expected prior_rgb conditioning")
        self.base_channels, self.num_scales, self.n_layers = base_channels, num_scales, n_layers
        self.use_spectral_norm = spectral_norm
        self.conditioning = conditioning
        initialization = "xavier"
        self.discriminators = nn.ModuleList(
            _PatchDiscriminator(base_channels, n_layers, spectral_norm, initialization)
            for _ in range(num_scales)
        )

    def architecture(self) -> dict:
        return {
            "name": "pdgan_spade_conditional_patch_v1",
            "conditioning": "prior_rgb",
            "base_channels": self.base_channels,
            "num_scales": self.num_scales,
            "n_layers": self.n_layers,
            "spectral_norm": self.use_spectral_norm,
            "input_channels": 6,
            "input_order": "prior_rgb_then_rgb",
            "normalization": "instance_affine_false",
            "initialization": "xavier_normal_gain_0.02_before_spectral_parametrization",
        }

    def forward(self, image: Tensor, condition: Tensor) -> list[list[Tensor]]:
        if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
            raise ValueError("Discriminator image must be floating Bx3xHxW")
        if condition.shape != image.shape or not condition.is_floating_point():
            raise ValueError("prior_rgb condition must be floating Bx3xHxW matching RGB")
        values = torch.cat((condition.to(image.dtype), image), dim=1)
        outputs = []
        for index, discriminator in enumerate(self.discriminators):
            outputs.append(discriminator(values))
            if index + 1 < self.num_scales:
                values = F.avg_pool2d(values, 3, stride=2, padding=1, count_include_pad=False)
        return outputs
