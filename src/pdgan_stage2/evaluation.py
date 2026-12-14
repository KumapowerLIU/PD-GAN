"""Fixed-input, all-variant evaluation for the probabilistic second stage.

Every sample uses its own CPU noise generator. Primary reconstruction metrics
always use variant zero; means and oracle best-of-K scores are labeled apart.
The evaluator never loads weights, moves a live module, or updates the trainer.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from .prior import prior_label

NOISE_INDEX_STRIDE = 1009
NOISE_VARIANT_STRIDE = 1_000_003
PSNR_MSE_FLOOR = 1e-12


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _integer_seed(seed):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative integer below 2**63")


def _device(device):
    selected = torch.device(device)
    if selected.type == "cuda" and selected.index is None:
        selected = torch.device("cuda", torch.cuda.current_device())
    return selected


def _check_modules(generator, prior, device):
    for name, model in (("generator", generator), ("prior", prior)):
        if not isinstance(model, nn.Module):
            raise TypeError(f"{name} must be a torch module")
        for value in [*model.parameters(), *model.buffers()]:
            if value.device != device:
                raise ValueError(f"Move {name} to {device} before evaluating")
            if value.is_floating_point() and value.dtype != torch.float32:
                raise ValueError(f"{name} must retain FP32 parameters and buffers")
    _positive(getattr(generator, "z_dim", None), "generator.z_dim")


@contextmanager
def _evaluation_context(generator, prior, device):
    modules = list(dict.fromkeys([*generator.modules(), *prior.modules()]))
    modes = [(module, module.training) for module in modules]
    # SN's power-iteration vectors and the prior's BN statistics must not move.
    buffers = [
        (buffer, buffer.detach().clone())
        for module in modules
        for buffer in module.buffers(recurse=False)
    ]
    rng = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None,
        "mps": torch.mps.get_rng_state() if device.type == "mps" else None,
    }
    completed = False
    changed = False
    try:
        generator.eval()
        prior.eval()
        with torch.inference_mode(), torch.autocast(device.type, enabled=False):
            yield
        completed = True
    finally:
        with torch.no_grad():
            for original, snapshot in buffers:
                if not torch.equal(original, snapshot):
                    changed = True
                    original.copy_(snapshot)
        for module, mode in modes:
            # Restore heterogeneous submodule modes without recursively
            # overwriting them or calling the frozen prior's .train override.
            module.training = mode
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None:
            torch.cuda.set_rng_state_all(rng["cuda"])
        if rng["mps"] is not None:
            torch.mps.set_rng_state(rng["mps"])
        if changed and completed:
            raise RuntimeError(
                "Evaluation changed model buffers; original values have been restored"
            )


def _prepare(image, valid, device):
    if image.ndim == 3:
        image = image.unsqueeze(0)
    if valid.ndim == 3:
        valid = valid.unsqueeze(0)
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 3:
        raise ValueError("Evaluation operates on one RGB image at a time")
    if not image.is_floating_point() or not bool(torch.isfinite(image).all()):
        raise ValueError("image must contain finite floating RGB values")
    if bool((image < 0).any()) or bool((image > 1).any()):
        raise ValueError("image values must be in [0,1]")
    if valid.shape != (1, 1, *image.shape[-2:]) or valid.dtype != torch.bool:
        raise ValueError("valid must be boolean Bx1xHxW, True means known")
    return image.to(device=device, dtype=torch.float32), valid.to(device=device)


def _hash_tensor(tensor):
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str((str(value.dtype), tuple(value.shape))).encode("ascii"))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _raw_rgb(raw, image, name):
    if raw.shape != image.shape or not raw.is_floating_point():
        raise ValueError(f"{name} must return floating Bx3xHxW matching the input")
    if not bool(torch.isfinite(raw).all()):
        raise FloatingPointError(f"{name} returned nonfinite pixels")
    if bool((raw < -1).any()) or bool((raw > 1).any()):
        raise ValueError(f"{name} must return RGB in [-1,1]")
    return (raw.float() + 1) * 0.5


def _sample(generator, prior, image, valid, device, *, variants, seed, index):
    image, valid = _prepare(image, valid, device)
    prior_raw = prior(image, valid)
    prior_rgb = _raw_rgb(prior_raw, image, "prior")
    prior_display = torch.where(valid, image, prior_rgb)
    outputs, noises, latent_seeds = [], [], []
    for variant in range(variants):
        latent_seed = seed + index * NOISE_INDEX_STRIDE + variant * NOISE_VARIANT_STRIDE
        if latent_seed >= 2**63:
            raise ValueError("Derived noise seed exceeds the supported range")
        rng = torch.Generator(device="cpu").manual_seed(latent_seed)
        z_cpu = torch.randn(1, generator.z_dim, generator=rng, dtype=torch.float32)
        raw = generator(z_cpu.to(device), prior_raw, valid)
        rgb = _raw_rgb(raw, image, "generator")
        completed = torch.where(valid, image, rgb)
        # No rounding/compositing arithmetic may perturb known pixels.
        if not torch.equal(completed[valid.expand_as(image)], image[valid.expand_as(image)]):
            raise RuntimeError("Completion changed known pixels")
        outputs.append(completed[0].cpu())
        noises.append(_hash_tensor(z_cpu))
        latent_seeds.append(latent_seed)
    return {
        "image": image[0].cpu(),
        "valid": valid[0].cpu(),
        "masked": torch.where(valid, image, torch.full_like(image, 0.5))[0].cpu(),
        "prior": prior_display[0].cpu(),
        "outputs": outputs,
        "noise_seeds": latent_seeds,
        "noise_sha256": noises,
    }


def sample_completions(
    generator,
    prior,
    image,
    valid,
    device,
    *,
    variants=4,
    seed=20261030,
    index=0,
):
    """Sample a single image without altering module modes, buffers or RNG.

    Accepts CHW/1CHW RGB01 and a matching 1HW/11HW boolean valid mask. Returns
    CPU CHW tensors under ``image``, ``masked``, ``prior`` and ``outputs``; prior
    and outputs are composited only for presentation. The generator always
    receives the raw frozen prior in [-1,1], as in training.
    """
    _positive(variants, "variants")
    _integer_seed(seed)
    if type(index) is not int or index < 0:
        raise ValueError("index must be a nonnegative integer")
    selected = _device(device)
    _check_modules(generator, prior, selected)
    with _evaluation_context(generator, prior, selected):
        return _sample(
            generator, prior, image, valid, selected, variants=variants, seed=seed, index=index
        )


def _hole_metrics(prediction, target, valid):
    hole = ~valid.expand_as(target)
    if not bool(hole.any()):
        return {"hole_l1": None, "hole_psnr": None}
    difference = (prediction.double() - target.double())[hole]
    mse = float(difference.square().mean())
    return {
        "hole_l1": float(difference.abs().mean()),
        "hole_psnr": -10 * math.log10(max(mse, PSNR_MSE_FLOOR)),
    }


def _mean(values):
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _rgb(tensor):
    pixels = (tensor.detach().cpu().float().clamp(0, 1) * 255).round().to(torch.uint8)
    return Image.fromarray(pixels.permute(1, 2, 0).numpy())


def _save_preview(samples, output, step, variants, model_name, prior_name="CSA prior"):
    if not samples:
        return
    labels = ["Masked input", prior_name]
    labels.extend(f"{model_name} {step}: sample {variant}" for variant in range(variants))
    labels.append("Ground truth")
    height, width = samples[0][1]["image"].shape[-2:]
    heading, caption = 28, 24
    for page in range((len(samples) + 3) // 4):
        page_samples = samples[page * 4 : page * 4 + 4]
        canvas = Image.new(
            "RGB",
            (len(labels) * width, heading + len(page_samples) * (height + caption)),
            "#20242a",
        )
        draw = ImageDraw.Draw(canvas)
        for column, label in enumerate(labels):
            draw.text((column * width + 8, 8), label, fill="white")
        for slot, (index, sample) in enumerate(page_samples):
            y = heading + slot * (height + caption)
            images = [sample["masked"], sample["prior"], *sample["outputs"], sample["image"]]
            for column, value in enumerate(images):
                canvas.paste(_rgb(value), (column * width, y))
            draw.text(
                (8, y + height + 5),
                f"Validation index {index}; fixed noise samples 0..{variants - 1}",
                fill="white",
            )
        canvas.save(output / f"preview-{page + 1}.png", format="PNG")


def evaluate(
    generator,
    prior,
    dataset,
    device,
    output,
    step,
    *,
    variants=4,
    count=32,
    seed=20261030,
    model_name="ema",
):
    """Evaluate fixed linspace validation images and retain every sampled variant.

    Mask/RGB hashes cover all evaluated inputs. ``hole_l1`` and ``hole_psnr``
    alias variant zero only; ``summary`` separately labels mean-of-variants and
    oracle best-of-K. Hole diversity is mean pairwise RGB L1, not LPIPS/FID.
    Empty-hole cases receive null hole metrics and are excluded from averages.
    """
    _positive(variants, "variants")
    _positive(count, "count")
    _integer_seed(seed)
    if type(step) is not int or step < 0:
        raise ValueError("step must be a nonnegative integer")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("model_name must be a nonempty string")
    if getattr(dataset, "training", None) is not False or len(dataset) < 1:
        raise ValueError("Evaluation requires a nonempty validation dataset with training=False")
    selected = _device(device)
    _check_modules(generator, prior, selected)
    destination = Path(output)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Evaluation output directory must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    indices = np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=int).tolist()
    rows, previews = [], []
    with _evaluation_context(generator, prior, selected):
        for index in indices:
            item = dataset[index]
            if int(item.get("index", index)) != index:
                raise ValueError("Dataset returned a different validation index")
            sample = _sample(
                generator,
                prior,
                item["image"],
                item["valid"],
                selected,
                variants=variants,
                seed=seed,
                index=index,
            )
            results = []
            for variant, prediction in enumerate(sample["outputs"]):
                results.append(
                    {
                        "variant": variant,
                        "noise_seed": sample["noise_seeds"][variant],
                        "noise_sha256": sample["noise_sha256"][variant],
                        **_hole_metrics(prediction, sample["image"], sample["valid"]),
                    }
                )
            pairs = []
            for first in range(variants):
                for second in range(first + 1, variants):
                    difference = _hole_metrics(
                        sample["outputs"][first], sample["outputs"][second], sample["valid"]
                    )
                    pairs.append(
                        {"variants": [first, second], "hole_rgb_l1": difference["hole_l1"]}
                    )
            row = {
                "id": str(item.get("id", index)),
                "index": index,
                "rgb_sha256": _hash_tensor(sample["image"]),
                "valid_mask_sha256": _hash_tensor(sample["valid"]),
                "hole_fraction": float((~sample["valid"]).float().mean()),
                "prior": _hole_metrics(sample["prior"], sample["image"], sample["valid"]),
                "variants": results,
                "pairwise_diversity": pairs,
                "mean_pairwise_hole_rgb_l1": _mean(pair["hole_rgb_l1"] for pair in pairs),
            }
            rows.append(row)
            if len(previews) < 8:
                previews.append((index, sample))
        _save_preview(previews, destination, step, variants, model_name, prior_label(prior))
    # All contexts have exited successfully: inference left model buffers intact.
    sample0 = {
        key: _mean(row["variants"][0][key] for row in rows) for key in ("hole_l1", "hole_psnr")
    }
    mean_variants = {
        key: _mean(value[key] for row in rows for value in row["variants"])
        for key in ("hole_l1", "hole_psnr")
    }
    best = {}
    for key, select in (("hole_l1", min), ("hole_psnr", max)):
        best[key] = _mean(
            select(value[key] for value in row["variants"])
            for row in rows
            if row["variants"][0][key] is not None
        )
    report = {
        "step": step,
        "model": model_name,
        "images": len(rows),
        "variants": variants,
        "indices": indices,
        "primary_variant": 0,
        **sample0,
        "summary": {
            "sample0": sample0,
            "mean_over_variants": mean_variants,
            "oracle_best_of_k_per_metric": best,
            "mean_pairwise_hole_rgb_l1": _mean(row["mean_pairwise_hole_rgb_l1"] for row in rows),
            "prior": {
                key: _mean(row["prior"][key] for row in rows) for key in ("hole_l1", "hole_psnr")
            },
        },
        "best_of_k_policy": "oracle per image and metric; never the primary reported sample",
        "precision": "FP32",
        "autocast": False,
        "allow_tf32": {
            "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn": bool(torch.backends.cudnn.allow_tf32),
        },
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "device": str(selected),
        "metric_rgb_range": [0, 1],
        "psnr_mse_floor": PSNR_MSE_FLOOR,
        "empty_mask_policy": "null hole metrics; excluded from hole averages",
        "empty_mask_images": sum(row["variants"][0]["hole_l1"] is None for row in rows),
        "validation_sha256": getattr(dataset, "sha256", None),
        "seed": seed,
        "noise_distribution": "independent standard normal on CPU",
        "noise_seed_rule": "seed + index * 1009 + variant * 1000003",
        "prior_provenance": copy.deepcopy(getattr(prior, "provenance", None)),
        "generator_architecture": generator.architecture()
        if hasattr(generator, "architecture")
        else None,
        "buffer_integrity_verified": True,
        "known_pixels_bit_exact": True,
        "hash_definition": "SHA256 of (dtype,shape) text then contiguous CPU tensor bytes; RGB float32, valid bool",
        "preview_columns": [
            "masked",
            "prior_completed",
            *[f"variant_{i}" for i in range(variants)],
            "ground_truth",
        ],
        "preview_policy": "first eight fixed validation inputs; all variants; unscaled RGB pixels",
        "per_image": rows,
    }
    (destination / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
