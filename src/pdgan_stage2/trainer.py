"""One effective update of PD-GAN with two independent latent pairs."""

from __future__ import annotations

import copy
import hashlib
import math

import torch
import torch.nn.functional as F
from torch import nn

from .completed_global import build_global
from .completed_hinge import complete_rgb, discriminator_single_hinge
from .networks import MultiscaleDiscriminator, SPDNormGenerator
from .prior import tensor_digest


@torch.no_grad()
def refresh_spectral_norm(model):
    """Update power vectors explicitly; normal forwards never mutate them.

    Frozen power vectors keep D/G gradient boundaries and microbatch reductions
    independent of the number/order of forward calls. Accessing a parametrized
    weight in training mode runs its registered power iteration once.
    """
    for module in model.modules():
        parametrizations = getattr(module, "parametrizations", None)
        if parametrizations is not None and "weight" in parametrizations:
            transforms = parametrizations.weight
            flags = [p.training for p in transforms]
            for p in transforms:
                p.train(True)
            _ = module.weight
            for p, flag in zip(transforms, flags, strict=True):
                p.train(flag)


def finite_grad_norm(model, clip=0.0):
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters:
        raise RuntimeError("No trainable parameter received gradients")
    return float(
        nn.utils.clip_grad_norm_(
            parameters, clip if clip > 0 else math.inf, error_if_nonfinite=True
        )
    )


def latent_batch(step, batch, dimension, phase):
    seed = 20261102 + 2 * step + (phase == "D")
    values = torch.randn(batch, dimension, generator=torch.Generator().manual_seed(seed))
    return values, hashlib.sha256(values.numpy().tobytes()).hexdigest()


def secondary_latent_batch(step, batch, dimension, phase):
    """Independent pair member; primary legacy latent sequence remains unchanged."""
    # CPU MT19937 may alias seeds differing only above bit 31. Use an odd
    # low-bit offset, and verify distinct draws in tests rather than seed text.
    seed = 1_000_000_007 + 20261102 + 2 * step + (phase == "D")
    values = torch.randn(batch, dimension, generator=torch.Generator().manual_seed(seed))
    return values, hashlib.sha256(values.numpy().tobytes()).hexdigest()


class Trainer:
    """Accumulate the generator, PatchGAN and global discriminator in microbatches."""

    def __init__(self, config, prior, criterion, device):
        self.config, self.device = config, torch.device(device)
        self.prior = prior.to(device).eval().requires_grad_(False)
        self.criterion = criterion.to(device).eval().requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self.generator = SPDNormGenerator(**config.generator_kwargs()).to(device).eval()
            torch.manual_seed(config.seed + 1)
            self.discriminator = (
                MultiscaleDiscriminator(**config.discriminator_kwargs()).to(device).eval()
            )
        self.ema = copy.deepcopy(self.generator).eval().requires_grad_(False)
        adam = {"betas": (config.beta1, config.beta2), "fused": self.device.type == "cuda"}
        self.g_optimizer = torch.optim.Adam(
            self.generator.parameters(), lr=config.learning_rate / 2, **adam
        )
        self.d_optimizer = torch.optim.Adam(
            self.discriminator.parameters(), lr=config.learning_rate * 2, **adam
        )
        self.step, self.seen_images = 0, 0

        self.global_settings = config.global_d
        self.global_discriminator = build_global(config.global_d).to(device).eval()
        self.global_d_optimizer = torch.optim.Adam(
            self.global_discriminator.parameters(), lr=config.learning_rate * 2, **adam
        )

    def _autocast(self):
        return torch.autocast(
            self.device.type, dtype=torch.bfloat16, enabled=self.config.amp == "bf16"
        )

    def _chunks(self, image, valid):
        size = self.config.microbatch_size
        for begin in range(0, image.shape[0], size):
            end = min(begin + size, image.shape[0])
            yield begin, end, image[begin:end].to(self.device), valid[begin:end].to(self.device)

    def generator_extra(self, completed, completed_b, valid):
        scale = self.global_settings.generator_scale(self.step)
        outputs = [completed, completed_b]
        if scale == 0:
            with torch.no_grad():
                loss = sum(F.softplus(-self.global_discriminator(x, valid)).mean() for x in outputs)
            loss = loss / len(outputs)
            return None, {"global_adversarial": loss, "global_scale": torch.tensor(0.0)}
        loss = sum(F.softplus(-self.global_discriminator(x, valid)).mean() for x in outputs) / len(
            outputs
        )
        return loss * scale, {"global_adversarial": loss, "global_scale": torch.tensor(scale)}

    def discriminator_extra(self, target, completed, completed_b, valid):
        real = self.global_discriminator(target, valid)
        fakes = [completed, completed_b]
        logits = [self.global_discriminator(x.detach(), valid) for x in fakes]
        fake = sum(F.softplus(x).mean() for x in logits) / len(logits)
        loss = F.softplus(-real).mean() + fake
        return loss, {
            "global_discriminator": loss,
            "global_real_logit": real.detach().mean(),
            "global_fake_logit": logits[0].detach().mean(),
        }

    def r1_due(self):
        return self.step % self.global_settings.r1_interval == 0

    def discriminator_extra_step(self, image, valid):
        settings = self.global_settings
        terms = {}
        if self.r1_due():
            count, total = settings.r1_images, 0.0
            size = self.config.microbatch_size
            for begin in range(0, count, size):
                end = min(begin + size, count)
                rgb = image[begin:end].to(self.device).mul(2).sub(1).float().requires_grad_(True)
                mask = valid[begin:end].to(self.device)
                logits = self.global_discriminator(rgb, mask)
                (gradient,) = torch.autograd.grad(logits.sum(), rgb, create_graph=True)
                penalty = gradient.square().flatten(1).sum(1).mean()
                scale = (end - begin) / count
                (penalty * (settings.r1_gamma / 2) * settings.r1_interval * scale).backward()
                total += float(penalty.detach()) * scale
            terms["global_r1"] = total
        terms["global_discriminator_grad_norm"] = finite_grad_norm(
            self.global_discriminator, self.config.grad_clip
        )
        self.global_d_optimizer.step()
        self.global_d_optimizer.zero_grad(set_to_none=True)
        return terms

    def extra_state(self):
        state = self.global_discriminator.state_dict()
        return {
            "global_config": self.global_settings.as_dict(),
            "global_architecture": self.global_discriminator.architecture(),
            "global_discriminator": state,
            "global_discriminator_sha256": tensor_digest(state),
            "global_d_optimizer": self.global_d_optimizer.state_dict(),
        }

    def load_extra_state(self, payload):
        if payload.get("global_config") != self.global_settings.as_dict():
            raise ValueError("Global discriminator recipe differs")
        if payload["global_architecture"] != self.global_discriminator.architecture():
            raise ValueError("Global discriminator architecture differs")
        if tensor_digest(payload["global_discriminator"]) != payload["global_discriminator_sha256"]:
            raise ValueError("Global discriminator tensors changed")
        self.global_discriminator.load_state_dict(payload["global_discriminator"], strict=True)
        self.global_d_optimizer.load_state_dict(payload["global_d_optimizer"])

    def train_batch(self, image, valid):
        if (
            image.shape != (self.config.batch_size, 3, 256, 256)
            or valid.dtype != torch.bool
            or valid.shape != image[:, :1].shape
        ):
            raise ValueError("Full effective batch and boolean visible mask required")
        if not bool(torch.isfinite(image).all()) or image.min() < 0 or image.max() > 1:
            raise ValueError("Expected finite RGB [0,1]")
        z_g, hash_g = latent_batch(self.step, len(image), self.config.z_dim, "G")
        z_d, hash_d = latent_batch(self.step, len(image), self.config.z_dim, "D")
        z_g_b, hash_g_b = secondary_latent_batch(self.step, len(image), self.config.z_dim, "G")
        z_d_b, hash_d_b = secondary_latent_batch(self.step, len(image), self.config.z_dim, "D")
        self.generator.eval()
        self.discriminator.eval().requires_grad_(False)
        self.global_discriminator.eval().requires_grad_(False)
        refresh_spectral_norm(self.generator)
        refresh_spectral_norm(self.discriminator)
        self.g_optimizer.zero_grad(set_to_none=True)
        self.d_optimizer.zero_grad(set_to_none=True)
        prior_cache, totals = [], {}
        for begin, end, rgb, mask in self._chunks(image, valid):
            prior = self.prior(rgb, mask)
            prior_cache.append(prior.detach().cpu())
            target = rgb.mul(2).sub(1)
            with self._autocast():
                fake = self.generator(z_g[begin:end].to(self.device), prior, mask)
                completed = complete_rgb(fake, target, mask)
                pred_fake = self.discriminator(completed, prior)
                fake_b = self.generator(z_g_b[begin:end].to(self.device), prior, mask)
                completed_b = complete_rgb(fake_b, target, mask)
                pred_b = self.discriminator(completed_b, prior)
                loss, terms = self.criterion(fake, fake_b, target, mask, pred_fake, pred_b)
                extra, extra_terms = self.generator_extra(completed, completed_b, mask)
                terms = {**terms, **extra_terms}
                if extra is not None:
                    loss = loss + extra
                    terms["generator"] = terms["generator"] + extra
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite G loss")
            if self.step == 0 and begin == 0:
                gradient = torch.autograd.grad(loss, fake, retain_graph=True)[0]
                if (
                    torch.count_nonzero(gradient[mask.expand_as(gradient)])
                    or not gradient[(~mask).expand_as(gradient)].abs().sum() > 0
                ):
                    raise RuntimeError("Expected generator gradients only inside the hole")
            scale = (end - begin) / len(image)
            (loss * scale).backward()
            for name, value in terms.items():
                totals[name] = totals.get(name, 0) + float(value.detach()) * scale
        g_norm = finite_grad_norm(self.generator, self.config.grad_clip)
        if g_norm == 0:
            raise FloatingPointError("Zero generator gradient")
        self.g_optimizer.step()
        self.g_optimizer.zero_grad(set_to_none=True)
        refresh_spectral_norm(self.generator)
        refresh_spectral_norm(self.discriminator)
        self.discriminator.requires_grad_(True)
        self.global_discriminator.requires_grad_(True)
        d_total, d_terms = 0.0, {}
        for chunk, (begin, end, rgb, mask) in enumerate(self._chunks(image, valid)):
            prior = prior_cache[chunk].to(self.device)
            target = rgb.mul(2).sub(1)
            with torch.no_grad(), self._autocast():
                fake = self.generator(z_d[begin:end].to(self.device), prior, mask)
                completed = complete_rgb(fake, target, mask)
                fake_b = self.generator(z_d_b[begin:end].to(self.device), prior, mask)
                completed_b = complete_rgb(fake_b, target, mask)
            with self._autocast():
                real = self.discriminator(target, prior)
                loss = discriminator_single_hinge(
                    real, self.discriminator(completed.detach(), prior)
                )
                loss = 0.5 * (
                    loss
                    + discriminator_single_hinge(
                        real, self.discriminator(completed_b.detach(), prior)
                    )
                )
                extra, extra_terms = self.discriminator_extra(target, completed, completed_b, mask)
            scale = (end - begin) / len(image)
            if not bool(torch.isfinite(extra)):
                raise FloatingPointError("Nonfinite extra D loss")
            (extra * scale).backward()
            for name, value in extra_terms.items():
                d_terms[name] = d_terms.get(name, 0) + float(value.detach()) * scale
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite D loss")
            (loss * scale).backward()
            d_total += float(loss.detach()) * scale
        d_terms.update(self.discriminator_extra_step(image, valid))
        d_norm = finite_grad_norm(self.discriminator, self.config.grad_clip)
        self.d_optimizer.step()
        self.d_optimizer.zero_grad(set_to_none=True)
        self.step += 1
        self.seen_images += len(image)
        with torch.no_grad():
            decay = 0.5 ** (len(image) / self.config.ema_half_life_images)
            for a, b in zip(self.ema.parameters(), self.generator.parameters(), strict=True):
                a.lerp_(b, 1 - decay)
            for a, b in zip(self.ema.buffers(), self.generator.buffers(), strict=True):
                a.copy_(b)
            refresh_spectral_norm(self.ema)
        totals.update(
            **d_terms,
            discriminator=d_total,
            generator_grad_norm=g_norm,
            discriminator_grad_norm=d_norm,
            g_lr=self.g_optimizer.param_groups[0]["lr"],
            d_lr=self.d_optimizer.param_groups[0]["lr"],
        )
        if not all(math.isfinite(v) for v in totals.values()):
            raise FloatingPointError("Nonfinite metric")
        return dict(
            **totals,
            z_g_sha256=hash_g,
            z_d_sha256=hash_d,
            z_g_b_sha256=hash_g_b,
            z_d_b_sha256=hash_d_b,
        )
