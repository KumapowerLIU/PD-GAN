"""Inference tests use a tiny deterministic generator. No downloads required."""

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file

from pdgan import PDGAN, load_model
from pdgan.inference import _resolve


@pytest.fixture
def sampler():
    def prior(rgb, valid):
        assert valid.dtype == torch.bool
        return torch.where(valid, rgb * 2 - 1, 0)

    def generator(z, coarse, valid):
        assert z.shape == (1, 128)
        return z[:, :3, None, None].tanh().expand_as(coarse)

    return PDGAN(prior, generator, torch.device("cpu"), "general", 29000)


def inputs():
    image = Image.new("RGB", (128, 128), (20, 42, 71))
    mask = Image.new("L", image.size, 127)
    mask.paste(128, (32, 32, 96, 96))
    return image, mask


def test_sampling_and_mask(sampler):
    image, mask = inputs()
    before = torch.random.get_rng_state()
    samples = sampler.generate(image, mask, seed=120, count=4)
    assert torch.equal(before, torch.random.get_rng_state())
    assert len({s.tobytes() for s in samples}) == 4
    replay = sampler.generate(image, mask, seed=122, count=1)
    assert replay[0].tobytes() == samples[2].tobytes()
    for s in samples:
        assert s.size == (256, 256)
        valid = np.array(mask.resize(s.size, Image.Resampling.NEAREST)) < 128
        assert (np.array(s)[valid] == [20, 42, 71]).all()
        assert (np.array(s)[~valid] != [20, 42, 71]).any()


@pytest.mark.parametrize("seed,count", [(-1, 1), (1, 9), (1, 0), (True, 1), (2**63 - 1, 2)])
def test_invalid_seeds(sampler, seed, count):
    with pytest.raises(ValueError):
        sampler.generate(*inputs(), seed=seed, count=count)


@pytest.mark.parametrize("size,value", [((127, 128), 0), ((128, 128), 0), ((128, 128), 255)])
def test_invalid_mask(sampler, size, value):
    with pytest.raises(ValueError):
        sampler.generate(inputs()[0], Image.new("L", size, value))


def test_bad_bundle(tmp_path, monkeypatch):
    path = tmp_path / "pdgan-general.safetensors"
    save_file({"test": torch.ones(3)}, path)
    monkeypatch.setenv("PDGAN_WEIGHTS_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="SHA-256"):
        _resolve("general")
    with pytest.raises(ValueError, match="EMA"):
        load_model(path)


def test_train_cli(monkeypatch):
    import sys

    from pdgan import cli
    from pdgan_stage2 import train

    calls = []
    monkeypatch.setattr(train, "run", calls.append)
    flags = ["pdgan", "train", "--config", "configs/face.json", "--output", "runs/face"]
    monkeypatch.setattr(sys, "argv", flags + ["--max-updates", "1"])
    cli.main()
    (args,) = calls
    assert (args.config, args.output, args.device, args.max_updates) == (
        "configs/face.json",
        "runs/face",
        "cuda",
        1,
    )
    monkeypatch.setattr(sys, "argv", flags + ["--max-updates", "0"])
    with pytest.raises(SystemExit):
        cli.main()
    assert len(calls) == 1
