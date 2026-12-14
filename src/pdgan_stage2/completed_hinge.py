"""Conditional PatchGAN and area-normalized diversity on completed RGB."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

Predictions = Sequence[Sequence[Tensor]]


def _logits(predictions: Predictions) -> list[Tensor]:
    if not predictions or any(not features for features in predictions):
        raise ValueError("Expected a nonempty feature/logit list for each discriminator scale")
    return [features[-1].float() for features in predictions]


def generator_single_hinge(fake: Predictions) -> Tensor:
    """Official SPADE: mean discriminator scales for one generated image."""
    values = _logits(fake)
    return sum(-value.mean() for value in values) / len(values)


def discriminator_single_hinge(real: Predictions, fake: Predictions) -> Tensor:
    """Official SPADE: real hinge plus fake hinge, without a factor of 1/2.

    Each term averages discriminator scales. The official trainer sums its
    ``D_real`` and ``D_Fake`` entries. Generated images must be detached before
    the discriminator forward, not by detaching the logits here.
    """
    r, f = _logits(real), _logits(fake)
    if len(r) != len(f):
        raise ValueError("Discriminator scale counts differ")
    return sum(
        F.relu(1 - x).mean() + F.relu(1 + y).mean() for x, y in zip(r, f, strict=True)
    ) / len(r)


def complete_rgb(generated, target, valid):
    if generated.shape != target.shape or valid.shape != generated[:, :1].shape:
        raise ValueError("Image/mask shape mismatch")
    if valid.dtype != torch.bool:
        raise ValueError("True must identify visible pixels")
    return torch.where(valid, target.detach().float(), generated.float())


@dataclass(frozen=True)
class HingeSettings:
    tau: float = 0.19
    weight: float = 1.0

    def __post_init__(self):
        for value in (self.tau, self.weight):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Diversity margin and weight must be finite and positive")

    def as_dict(self):
        return {**asdict(self), "kind": "hinge_lpips", "reconstruction": "adversarial_only"}


def lpips_layers(network, first, second):
    """Per-image, per-layer calibrated LPIPS, B x 5, FP32, gradients to both inputs."""

    def run(a, b):
        with torch.autocast(a.device.type, enabled=False):
            _, layers = network(a.float(), b.float(), retPerLayer=True, normalize=False)
        return torch.cat([value.flatten(1) for value in layers], 1)

    if torch.is_grad_enabled() and (first.requires_grad or second.requires_grad):
        values = checkpoint(run, first, second, use_reentrant=False)
    else:
        values = run(first, second)
    if values.shape != (first.shape[0], 5):
        raise ValueError("LPIPS must return five spatially averaged layers per image")
    return values


class CompletedHingeObjective(nn.Module):
    """Average the two adversarial terms and penalize insufficient diversity.

    Gradients flow through both predictions inside the hole. The visible
    context is identical and detached in both completions.
    """

    def __init__(self, lpips, settings: HingeSettings):
        super().__init__()
        self.lpips = lpips.eval().requires_grad_(False)
        self.settings = settings
        self.objective_config = settings.as_dict()
        self.weights = {"adversarial": 1.0, "diversity": settings.weight}
        self.provenance = {
            "version": "pdgan_completed_hinge_lpips_diversity_v1",
            "mask_one": "visible",
            "weights": self.weights.copy(),
            "lpips": lpips.provenance,
            "diversity_config": self.objective_config,
            "diversity": "mean_i relu(tau - LPIPS(C_a, C_b)_i / hole_fraction_i)",
            "latent_samples_per_image": 2,
        }

    def pair_distance(self, fake_a, fake_b, target, valid):
        """Per-image hole-normalized LPIPS between two display-bounded completions."""
        if fake_a.shape != fake_b.shape:
            raise ValueError("Paired generated shapes differ")
        a = complete_rgb(fake_a.float().clamp(-1, 1), target, valid)
        b = complete_rgb(fake_b.float().clamp(-1, 1), target, valid)
        fraction = (~valid).float().flatten(1).mean(1)
        if not bool((fraction > 0).all()):
            raise ValueError("Each image must contain a hole")
        return lpips_layers(self.lpips.network, a, b).sum(1) / fraction

    def diversity(self, fake_a, fake_b, target, valid):
        distance = self.pair_distance(fake_a, fake_b, target, valid)
        hinge = torch.relu(self.settings.tau - distance)
        # Per-image hinge before averaging keeps gradient accumulation additive.
        return hinge.mean(), distance.mean(), (distance >= self.settings.tau).float().mean()

    def forward(self, fake_a, fake_b, target, valid, pred_a, pred_b):
        terms = {
            "adversarial": 0.5 * (generator_single_hinge(pred_a) + generator_single_hinge(pred_b))
        }
        terms["diversity"], distance, satisfied = self.diversity(fake_a, fake_b, target, valid)
        terms.update(
            {name + "_weighted": terms[name] * weight for name, weight in self.weights.items()}
        )
        total = sum(terms[name + "_weighted"] for name in self.weights)
        terms.update(diversity_distance=distance, diversity_satisfied=satisfied, generator=total)
        return total, terms
