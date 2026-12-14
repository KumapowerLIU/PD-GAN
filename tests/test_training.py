"""Offline tests for both release recipes and the train/save/resume path."""

from __future__ import annotations

import json
import random
import runpy
from pathlib import Path

import pytest
import torch
from PIL import Image
from torch import nn

from pdgan_pconv.data import EpochMicrobatches, IndexedImages
from pdgan_pconv.face_masks import FACE_MASK_KINDS, FaceGeometry, face_mask
from pdgan_stage2.checkpoint import restore, save
from pdgan_stage2.completed_global import GlobalSettings
from pdgan_stage2.completed_hinge import (
    CompletedHingeObjective,
    HingeSettings,
    complete_rgb,
)
from pdgan_stage2.config import Config
from pdgan_stage2.csa_prior import FrozenCSAPrior, _make_model
from pdgan_stage2.lpips_loss import LPIPSLoss
from pdgan_stage2.prior import tensor_digest
from pdgan_stage2.trainer import Trainer, latent_batch, secondary_latent_batch

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = [0.2, 0.1, 0.8, 0.8, 0.4, 0.36, 0.6, 0.36, 0.5, 0.49, 0.42, 0.62, 0.58, 0.62]


class _TestMetric(nn.Module):
    """Substitute a differentiable, five-layer distance to run without downloads."""

    def forward(self, first, second, retPerLayer=False, normalize=False):
        distance = (first - second).square().mean((1, 2, 3), keepdim=True)
        if retPerLayer:
            return distance, [distance / 5] * 5
        return distance


def _criterion():
    metric = LPIPSLoss(fixture_network=_TestMetric(), allow_test_fixture=True)
    return CompletedHingeObjective(metric, HingeSettings())


def test_released_configs():
    general = Config.load(ROOT / "configs/general.json")
    face = Config.load(ROOT / "configs/face.json")
    assert general.max_steps == 29_000 and not general.face_masks
    assert face.max_steps == 21_500 and face.face_masks
    assert general.generator_kwargs() == face.generator_kwargs()
    assert general.discriminator_kwargs() == face.discriminator_kwargs()
    assert general.diversity == face.diversity == HingeSettings(tau=0.19, weight=1)
    assert general.global_d == face.global_d
    assert [general.global_d.generator_scale(i) for i in (249, 250, 499)] == [0, 1 / 250, 1]
    with pytest.raises(ValueError, match="group_size"):
        Config(microbatch_size=2)


def test_manifest_masks_and_resume_cursor(tmp_path):
    images = tmp_path / "imgs"
    images.mkdir()
    for name in ("b.png", "a.jpg"):
        Image.new("RGB", (60, 90), (255, 0, 0)).save(images / name)
    index_images = runpy.run_path(str(ROOT / "scripts/index_images.py"))["index_images"]
    output = tmp_path / "train.jsonl"
    assert index_images([images], output) == 2
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [Path(row["path"]).name for row in rows] == ["a.jpg", "b.png"]
    with pytest.raises(FileExistsError):
        index_images([images], output)
    dataset = IndexedImages(output, training=False)
    try:
        first = dataset[0]
        assert first["image"].shape == (3, 256, 256)
        assert 0.1 <= (~first["valid"]).float().mean() <= 0.4
        assert torch.equal(first["valid"], dataset[0, 5]["valid"])
    finally:
        dataset.close()
    with pytest.raises(ValueError, match="annotation"):
        IndexedImages(output, face_masks=True)
    faces = tmp_path / "face.jsonl"
    faces.write_text(json.dumps({**rows[0], "face_geometry": GEOMETRY}) + "\n")
    face_data = IndexedImages(faces, face_masks=True)
    try:
        assert (~face_data[0]["valid"]).any()
    finally:
        face_data.close()
    full = list(EpochMicrobatches(11, 4, 4, 2, 42))
    assert list(EpochMicrobatches(11, 4, 4, 2, 42, start=4)) == full[1:]


@pytest.mark.parametrize("kind", FACE_MASK_KINDS)
def test_face_masks(kind):
    mask = face_mask(256, 256, random.Random(123), FaceGeometry.from_record(GEOMETRY), kind=kind)
    assert mask.dtype == torch.bool and mask.shape == (1, 256, 256)
    assert mask.any() and not mask[:, :, :45].any() and not mask[:, :, 210:].any()


def test_paired_hinge_uses_both_holes_and_preserves_visible_rgb():
    target = torch.full((1, 3, 8, 8), 0.9, requires_grad=True)
    first = torch.zeros_like(target, requires_grad=True)
    second = torch.full_like(target, 0.1, requires_grad=True)
    valid = torch.ones_like(target[:, :1], dtype=torch.bool)
    valid[:, :, 2:6, 2:6] = False
    completed = complete_rgb(first, target, valid)
    visible = valid.expand_as(first)
    assert torch.equal(completed[visible], target[visible])
    assert torch.equal(completed[~visible], first[~visible])
    loss, distance, satisfied = _criterion().diversity(first, second, target, valid)
    assert distance.item() == pytest.approx(0.01)
    assert loss.item() == pytest.approx(0.18)
    assert satisfied == 0
    loss.backward()
    assert target.grad is None
    for value in (first, second):
        assert value.grad[~visible].abs().sum() > 0
        assert not value.grad[visible].any()


def test_training_step_and_restore(tmp_path):
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(2)
        _training_step_and_restore(tmp_path)
    finally:
        torch.set_num_threads(old_threads)


def _training_step_and_restore(tmp_path):
    config = Config(
        batch_size=1,
        microbatch_size=1,
        amp="fp32",
        base_channels=2,
        z_dim=4,
        discriminator_channels=2,
        discriminator_layers=2,
        global_d=GlobalSettings(
            group_size=1, r1_images=1, base_channels=2, max_channels=8, warmup=0, ramp=0
        ),
    )
    model = _make_model(2, 4)
    prior = FrozenCSAPrior(
        model, {"fixture": True, "state_sha256": tensor_digest(model.state_dict())}
    )
    trainer = Trainer(config, prior, _criterion(), "cpu")
    image = torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(7))
    valid = torch.ones(1, 1, 256, 256, dtype=torch.bool)
    valid[:, :, 50:190, 50:190] = False
    terms = trainer.train_batch(image, valid)
    assert trainer.step == 1 and trainer.seen_images == 1
    assert len({value for key, value in terms.items() if key.startswith("z_")}) == 4
    assert terms["z_g_sha256"] == latent_batch(0, 1, 4, "G")[1]
    assert terms["z_g_b_sha256"] == secondary_latent_batch(0, 1, 4, "G")[1]
    assert terms["generator_grad_norm"] > 0 and terms["discriminator_grad_norm"] > 0
    assert terms["global_discriminator_grad_norm"] > 0 and terms["global_r1"] >= 0
    assert terms["global_scale"] == 1
    assert terms["generator"] == pytest.approx(
        terms["adversarial"] + terms["global_adversarial"] + terms["diversity"]
    )
    assert all(p.grad is None for p in trainer.prior.parameters())
    path = save(trainer, tmp_path, {"epoch": 0, "cursor": 1})
    assert (tmp_path / "latest.pt").resolve() == path
    payload = torch.load(path, map_location="cpu", weights_only=True)
    resumed = Trainer(config, prior, _criterion(), "cpu")
    restore(resumed, payload)
    assert resumed.step == trainer.step and resumed.seen_images == trainer.seen_images
    for name in ("generator", "ema", "discriminator", "global_discriminator"):
        assert tensor_digest(getattr(resumed, name).state_dict()) == tensor_digest(
            getattr(trainer, name).state_dict()
        )
    payload["source"] = {}
    with pytest.raises(ValueError, match="source"):
        restore(resumed, payload)
