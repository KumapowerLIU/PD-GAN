"""Index one or more local image trees into a deterministic JSONL training manifest."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from PIL import Image

from pdgan_pconv.data import MAX_RECORD_BYTES

EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def index_images(roots: list[Path], output: Path) -> int:
    """Publish the manifest only after checking every supported file."""
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "manifest.jsonl"
        with staged.open("w", encoding="utf-8") as stream:
            for root in roots:
                if not root.is_dir():
                    raise NotADirectoryError(root)
                candidates = (
                    p
                    for p in root.resolve().rglob("*")
                    if p.suffix.lower() in EXTENSIONS and p.is_file()
                )
                for path in sorted(candidates):
                    if not 0 < path.stat().st_size <= MAX_RECORD_BYTES:
                        raise ValueError(f"Image file empty or too large: {path}")
                    with Image.open(path) as image:
                        image.verify()
                    row = {"format": "image", "path": str(path)}
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
        if not count:
            raise ValueError("No supported images found")
        output.hardlink_to(staged)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        action="append",
        help="Repeat to include multiple folders",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = index_images(args.root, args.output)
    print(f"Wrote {count:,} image rows to {args.output}")


if __name__ == "__main__":
    main()
