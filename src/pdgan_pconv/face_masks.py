"""Landmark-centered hole masks for aligned portrait training."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

FACE_MASK_KINDS = ("eyes", "nose", "mouth", "half_face", "face")


@dataclass(frozen=True)
class FaceGeometry:
    """Normalized xyxy box, then two eyes, nose and two mouth corners."""

    box: tuple[float, float, float, float]
    points: tuple[tuple[float, float], ...]

    @classmethod
    def from_record(cls, values):
        if (
            not isinstance(values, list)
            or len(values) != 14
            or any(
                type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1
                for v in values
            )
        ):
            raise ValueError("face_geometry requires 14 finite normalized coordinates")
        x0, y0, x1, y1 = values[:4]
        if x1 - x0 < 0.1 or y1 - y0 < 0.1:
            raise ValueError("face_geometry box is too small")
        return cls((x0, y0, x1, y1), tuple(zip(values[4::2], values[5::2], strict=True)))

    def mirrored(self):
        x0, y0, x1, y1 = self.box
        return FaceGeometry((1 - x1, y0, 1 - x0, y1), tuple((1 - x, y) for x, y in self.points))


def face_mask(
    height: int,
    width: int,
    rng: random.Random,
    geometry: FaceGeometry,
    kind: str | None = None,
) -> Tensor:
    """Return a Boolean hole mask clipped to the detected face's oval.

    The five mask kinds are sampled equally by default. The three landmark
    categories make up 60% of samples, and the large-face categories make up 40%.
    Coordinates and perturbations scale with each face, independently of framing.
    """
    kind = rng.choice(FACE_MASK_KINDS) if kind is None else kind
    if kind not in FACE_MASK_KINDS:
        raise ValueError(f"Unknown face mask kind: {kind}")

    x0, y0, x1, y1 = (v * s for v, s in zip(geometry.box, (width - 1, height - 1) * 2, strict=True))
    fw, fh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    eye0, eye1, nose, mouth0, mouth1 = [
        (x * (width - 1), y * (height - 1)) for x, y in geometry.points
    ]
    canvas = Image.new("L", (width, height))
    draw = ImageDraw.Draw(canvas)

    def oval(point, rx, ry, jitter=0.045):
        px = point[0] + rng.uniform(-jitter, jitter) * fw
        py = point[1] + rng.uniform(-jitter, jitter) * fh
        draw.ellipse((px - rx, py - ry, px + rx, py + ry), fill=1)

    if kind == "eyes":
        points = (eye0, eye1) if rng.random() < 0.5 else (rng.choice((eye0, eye1)),)
        for point in points:
            oval(point, fw * rng.uniform(0.15, 0.21), fh * rng.uniform(0.09, 0.14))
    elif kind == "nose":
        oval(nose, fw * rng.uniform(0.15, 0.22), fh * rng.uniform(0.13, 0.2))
    elif kind == "mouth":
        mouth = ((mouth0[0] + mouth1[0]) / 2, (mouth0[1] + mouth1[1]) / 2)
        radius = max(abs(mouth0[0] - mouth1[0]) * 0.63, fw * 0.19)
        oval(mouth, radius * rng.uniform(1, 1.23), fh * rng.uniform(0.11, 0.17))
    elif kind == "half_face":
        side = rng.choice((-1, 1))
        oval((cx + side * fw * 0.2, cy), fw * rng.uniform(0.28, 0.36), fh * rng.uniform(0.43, 0.56))
    else:
        oval((cx, cy), fw * rng.uniform(0.39, 0.53), fh * rng.uniform(0.43, 0.57))

    support = Image.new("L", (width, height))
    ImageDraw.Draw(support).ellipse((x0, y0, x1, y1), fill=1)
    hole = np.asarray(canvas).astype(bool) & np.asarray(support).astype(bool)
    if not hole.any():
        raise ValueError(f"Landmarks do not intersect the face box for {kind}")
    return torch.from_numpy(hole).unsqueeze(0)
