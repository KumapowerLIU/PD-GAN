"""Atomic training checkpoints with source, random state and progress checks."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from .prior import tensor_digest

FORMAT = "pdgan_completed_training_v1"


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def source_signature():
    result = {}
    for package in ("pdgan_pconv", "pdgan_stage2"):
        directory = Path(__file__).parent.parent / package
        for path in sorted(directory.glob("*.py")):
            result[f"{package}/{path.name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def capture_rng():
    numpy = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [numpy[0], numpy[1].tolist(), *numpy[2:]],
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device topology changed")
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save(trainer, output, progress):
    states = {
        key: getattr(trainer, key).state_dict()
        for key in ["generator", "ema", "discriminator", "criterion"]
    }
    payload = dict(
        format=FORMAT,
        variant="legacy",
        config=trainer.config.as_dict(),
        source=source_signature(),
        step=trainer.step,
        seen_images=trainer.seen_images,
        data_progress=progress.copy(),
        prior=trainer.prior.export(),
        loss_provenance=trainer.criterion.provenance,
        generator_architecture=trainer.generator.architecture(),
        **states,
        state_sha256={key: tensor_digest(state) for key, state in states.items()},
        g_optimizer=trainer.g_optimizer.state_dict(),
        d_optimizer=trainer.d_optimizer.state_dict(),
        rng=capture_rng(),
        **trainer.extra_state(),
    )
    payload["diversity_config"] = trainer.criterion.objective_config
    path = output / f"checkpoint-{trainer.step:08d}.pt"
    atomic_save(path, payload)
    temp = output / "latest.pt.tmp"
    temp.unlink(missing_ok=True)
    temp.symlink_to(path.name)
    os.replace(temp, output / "latest.pt")
    for old in sorted(output.glob("checkpoint-*.pt"))[: -trainer.config.keep_checkpoints]:
        old.unlink()
    return path


def restore(trainer, payload):
    if (
        payload["format"] != FORMAT
        or payload["variant"] != "legacy"
        or payload["source"] != source_signature()
    ):
        raise ValueError("Checkpoint format/variant/source differs")
    if (
        payload["config"] != trainer.config.as_dict()
        or payload["generator_architecture"] != trainer.generator.architecture()
    ):
        raise ValueError("Checkpoint config/architecture differs")
    if payload["loss_provenance"] != trainer.criterion.provenance:
        raise ValueError("Loss provenance differs")
    if payload.get("diversity_config") != getattr(trainer.criterion, "objective_config", None):
        raise ValueError("Diversity recipe differs")
    for key in ["generator", "ema", "discriminator", "criterion"]:
        if tensor_digest(payload[key]) != payload["state_sha256"][key]:
            raise ValueError("Checkpoint tensors changed")
        getattr(trainer, key).load_state_dict(payload[key], strict=True)
    current_prior = trainer.prior.export()
    if current_prior["provenance"] != payload["prior"]["provenance"] or tensor_digest(
        current_prior["state"]
    ) != tensor_digest(payload["prior"]["state"]):
        raise ValueError("Pinned prior differs from checkpoint")
    if payload["seen_images"] != payload["step"] * trainer.config.batch_size:
        raise ValueError("Checkpoint step and seen image count differ")
    trainer.g_optimizer.load_state_dict(payload["g_optimizer"])
    trainer.d_optimizer.load_state_dict(payload["d_optimizer"])
    trainer.load_extra_state(payload)
    trainer.step, trainer.seen_images = payload["step"], payload["seen_images"]
    restore_rng(payload["rng"])
