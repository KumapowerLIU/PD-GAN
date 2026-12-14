"""Offline tests for the editor, gallery, and generator contract."""

import json
import random
import sys
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

pytest.importorskip("gradio")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo import app


def sample():
    image = Image.new("RGB", app.SIZE, (16, 90, 60))
    mask = Image.new("L", app.SIZE)
    ImageDraw.Draw(mask).rectangle((24, 56, 81, 120), fill=255)
    return image, mask


def test_edit_mask_roundtrip_and_stale_updates():
    image, mask = sample()
    payload = app.canvas_value(image, mask, "v1")
    assert app.painted_mask(payload, "v1").tobytes() == mask.tobytes()
    with pytest.raises(ValueError, match="Wait"):
        app.painted_mask(payload, "v2")
    value = json.loads(payload)
    del value["background"]
    assert app.painted_mask(json.dumps(value), "v1").tobytes() == mask.tobytes()


@pytest.mark.parametrize("fill", [0, 255])
def test_editor_needs_both_hole_and_context(fill):
    value = app.canvas_value(sample()[0], Image.new("L", app.SIZE, fill), "v1")
    with pytest.raises(ValueError, match="Paint"):
        app.painted_mask(value, "v1")


@pytest.mark.parametrize("bad", ["not JSON", "[]", '{"revision":"v1","mask":"file:///bad"}'])
def test_invalid_editor_payload(bad):
    with pytest.raises(ValueError):
        app.painted_mask(bad, "v1")


def test_read_uploaded_mask():
    source = Image.new("RGBA", (2, 2), color=(255, 255, 255, 0))
    source.putpixel((0, 1), (255, 255, 255, 255))
    payload = BytesIO()
    source.save(payload, format="PNG")
    mask = app.read_image(payload.getvalue(), mask=True)
    assert mask.size == app.SIZE
    assert mask.getbbox() == (0, 128, 128, 256)
    with pytest.raises(ValueError):
        app.read_image(b"not an image")


@pytest.mark.parametrize("model", ["general", "face"])
def test_mask_sampling(model):
    masks = [app.sample_mask(model, random.Random(i)) for i in range(5)]
    for hole in masks:
        assert hole.mode == "L" and hole.size == app.SIZE
        assert hole.getextrema() == (0, 255)
    assert len({mask.tobytes() for mask in masks}) == len(masks)


def test_gallery_and_model_dispatch(tmp_path, monkeypatch):
    image, mask = sample()
    image.save(tmp_path / "image.png")
    mask.save(tmp_path / "mask.png")
    item = {
        "label": "Portrait",
        "image": "image.png",
        "mask": "mask.png",
        "model": "face",
        "seed": 42,
    }
    (tmp_path / "index.json").write_text(json.dumps([item]))
    samples = app.read_samples(tmp_path)
    assert [s.model for s in samples] == ["face"]
    assert samples[0].mask.tobytes() == mask.tobytes()

    class MockModel:
        def generate(self, src, hole, *, seed, count):
            assert src is image and hole is mask and seed == 42
            return [src.copy() for _ in range(count)]

    monkeypatch.setattr(app, "get_model", {"face": MockModel()}.__getitem__)
    for count in (4, 8):
        tiles = app.infer(image, mask, "face", 42, count)
        assert [label for _, label in tiles] == [f"Seed {42 + i}" for i in range(count)]
    with pytest.raises(ValueError):
        app.infer(image, mask, "face", -1, 4)
    with pytest.raises(ValueError):
        app.infer(image, mask, "face", 42, 256)
    studio, _ = app.build_demo(samples)
    assert studio.enable_queue


def test_sample_manifest():
    items = app.read_samples(app.ROOT / "examples")
    assert {item.model for item in items} == {"general", "face"}
    for item in items:
        assert item.image.mode == "RGB" and item.image.size == app.SIZE
        assert item.mask.mode == "L" and item.mask.getextrema() == (0, 255)


def test_sample_manifest_rejects_outside_paths(tmp_path):
    item = {"label": "Outside", "image": "../image.png", "mask": "mask.png", "model": "general"}
    (tmp_path / "index.json").write_text(json.dumps([item]))
    with pytest.raises(ValueError, match="inside the examples directory"):
        app.read_samples(tmp_path)
