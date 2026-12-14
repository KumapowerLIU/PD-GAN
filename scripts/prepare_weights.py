"""Prepare verified AlexNet and LPIPS weights for training, optionally adding YuNet."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from importlib.util import find_spec
from pathlib import Path

from torch.hub import download_url_to_file

from pdgan_stage2.lpips_loss import (
    ALEX_CALIBRATION_SHA256,
    ALEXNET_SHA256,
    ALEXNET_WEIGHTS_URL,
)

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/{YUNET_FILENAME}"
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


def verify(path: Path, checksum: str):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    if digest.hexdigest() != checksum:
        raise ValueError(f"{path} failed SHA-256 verification")


def prepare(path: Path, source: str | Path, checksum: str):
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
            staged = Path(temporary) / path.name
            if isinstance(source, Path):
                shutil.copyfile(source, staged)
            else:
                download_url_to_file(source, str(staged), hash_prefix=checksum)
            verify(staged, checksum)
            staged.replace(path)
    else:
        verify(path, checksum)
    print(f"Verified {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("weights"))
    parser.add_argument(
        "--face", action="store_true", help="Also download the OpenCV Zoo face detector"
    )
    args = parser.parse_args()
    spec = find_spec("lpips")
    if not spec or not spec.origin:
        parser.error("Install lpips==0.1.4 first")
    args.output.mkdir(parents=True, exist_ok=True)
    calibration = Path(spec.origin).parent / "weights/v0.1/alex.pth"
    prepare(args.output / "lpips-v0.1-alex.pth", calibration, ALEX_CALIBRATION_SHA256)
    prepare(args.output / "alexnet-owt-7be5be79.pth", ALEXNET_WEIGHTS_URL, ALEXNET_SHA256)
    if args.face:
        prepare(args.output / YUNET_FILENAME, YUNET_URL, YUNET_SHA256)


if __name__ == "__main__":
    main()
