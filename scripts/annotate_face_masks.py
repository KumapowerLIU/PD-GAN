"""Annotate image-only JSONL rows with one face's box and five landmarks.

Example:
  python scripts/annotate_face_masks.py --input frames.jsonl --output faces.jsonl \
    --yunet weights/face_detection_yunet_2023mar.onnx --workers 8

The 14 face_geometry values are unit coordinates in the EXIF-oriented original
image: [x0,y0,x1,y1, eye0x,eye0y, eye1x,eye1y, nosex,nosey,
        mouth0x,mouth0y, mouth1x,mouth1y]. Landmark order is YuNet's native order
(right eye, left eye, nose, right mouth corner, left mouth corner). No left/right
sorting is performed. This tool annotates geometry; it does not generate masks.

Undetected, ambiguous and unreadable frames are excluded and written to
<output>.rejected.jsonl. <output>.report.json is published last, as the completion
record. All output rows retain input order. Existing destination files are
refused. Requires Pillow, NumPy and OpenCV with FaceDetectorYN; no GPU is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import sys
import tempfile
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Official OpenCV Zoo model downloaded by prepare_weights.py.
YUNET_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
YUNET_BYTES = 232_589
FIELDS = [
    "bbox_x0",
    "bbox_y0",
    "bbox_x1",
    "bbox_y1",
    "eye0_x",
    "eye0_y",
    "eye1_x",
    "eye1_y",
    "nose_x",
    "nose_y",
    "mouth0_x",
    "mouth0_y",
    "mouth1_x",
    "mouth1_y",
]
_DETECTOR = _CV2 = None
_DETECT_SIZE = 320


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_yunet(path):
    if Path(path).stat().st_size != YUNET_BYTES or _hash_file(path) != YUNET_SHA256:
        raise ValueError(
            "YuNet must be the pinned official face_detection_yunet_2023mar.onnx binary"
        )


def _single_thread_environment():
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"


def _init_worker(model_path, detect_size, score_threshold):
    global _DETECTOR, _CV2, _DETECT_SIZE
    _single_thread_environment()
    import cv2

    if not hasattr(cv2, "FaceDetectorYN"):
        raise RuntimeError("Install a recent opencv-python-headless with FaceDetectorYN support")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    _verify_yunet(model_path)
    _CV2, _DETECT_SIZE = cv2, detect_size
    _DETECTOR = cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (detect_size, detect_size),
        score_threshold,
        0.3,
        5000,
        cv2.dnn.DNN_BACKEND_OPENCV,
        cv2.dnn.DNN_TARGET_CPU,
    )


def _unit_geometry(detection, size):
    values = [float(value) for value in detection]
    if len(values) != 15 or not all(math.isfinite(value) for value in values):
        raise ValueError("nonfinite_or_invalid_detection")
    x, y, width, height = values[:4]
    if width <= 0 or height <= 0 or not 0 <= values[-1] <= 1:
        raise ValueError("invalid_face_box")
    sx, sy = size
    box = [
        max(0.0, x / sx),
        max(0.0, y / sy),
        min(1.0, (x + width) / sx),
        min(1.0, (y + height) / sy),
    ]
    if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError("face_box_outside_image")
    if box[2] - box[0] < 0.1 or box[3] - box[1] < 0.1:
        raise ValueError("face_box_too_small")
    points = [value / (sx if i % 2 == 0 else sy) for i, value in enumerate(values[4:14])]
    # Invalid landmarks are rejected, not moved to the border by clipping.
    if not all(0 <= value <= 1 for value in points):
        raise ValueError("landmark_outside_image")
    return box + points


def _annotate(item):
    import numpy as np
    from PIL import Image, ImageOps

    line, row = item
    info = {"line": line, "path": row["path"]}
    try:
        with Image.open(row["path"]) as opened:
            original = opened.size
            if min(original) < 32 or original[0] * original[1] > 24_000_000:
                return line, None, {**info, "reason": "unsupported_image_size", "size": original}
            orientation = opened.getexif().get(274, 1)
            oriented_size = original[::-1] if orientation in (5, 6, 7, 8) else original
            # JPEG can decode at a reduced resolution before conversion. PIL
            # safely treats draft() as a no-op for formats without draft support.
            opened.draft("RGB", (_DETECT_SIZE, _DETECT_SIZE))
            rgb = ImageOps.exif_transpose(opened).convert("RGB")
        scale = min(1.0, _DETECT_SIZE / max(rgb.size))
        size = tuple(max(1, round(axis * scale)) for axis in rgb.size)
        if rgb.size != size:
            rgb = rgb.resize(size, Image.Resampling.BICUBIC)
        bgr = np.ascontiguousarray(np.asarray(rgb)[..., ::-1])
        _DETECTOR.setInputSize(size)
        _, detections = _DETECTOR.detect(bgr)
        count = 0 if detections is None else len(detections)
        if count != 1:
            return (
                line,
                None,
                {
                    **info,
                    "reason": "no_face" if count == 0 else "multiple_faces",
                    "detections": count,
                },
            )
        try:
            geometry = _unit_geometry(detections[0], size)
        except ValueError as exc:
            return line, None, {**info, "reason": str(exc)}
        # Scaling detection coordinates back to original and then dividing by
        # original width/height is exactly division by detector width/height.
        annotated = dict(row)
        annotated["face_geometry"] = geometry
        return line, annotated, {"size": list(oriented_size), "score": float(detections[0][14])}
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        return line, None, {**info, "reason": "image_decode_error", "error": str(exc)[:500]}
    except _CV2.error as exc:
        return line, None, {**info, "reason": "detector_error", "error": str(exc)[:500]}


def _rows(stream, limit):
    count = 0
    for line, raw in enumerate(stream, 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if not isinstance(row, dict) or row.get("format") != "image":
            raise ValueError(f"Line {line}: expected an image-only JSON object with format=image")
        if not isinstance(row.get("path"), str) or not Path(row["path"]).is_absolute():
            raise ValueError(f"Line {line}: image path must be absolute")
        yield line, row
        count += 1
        if limit is not None and count >= limit:
            break


def _ordered_results(executor, rows, window):
    # executor.map() on older Python eagerly queues the whole manifest. Bound
    # memory and outstanding image reads while keeping original row order.
    source = iter(rows)
    pending = deque()
    for _ in range(window):
        item = next(source, None)
        if item is None:
            break
        pending.append(executor.submit(_annotate, item))
    while pending:
        yield pending.popleft().result()
        item = next(source, None)
        if item is not None:
            pending.append(executor.submit(_annotate, item))


def _write(stream, value):
    data = (
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")
    stream.write(data)


def _stat_identity(stream):
    value = os.fstat(stream.fileno())
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "--input-manifest", dest="input", type=Path, required=True)
    parser.add_argument("--output", "--output-manifest", dest="output", type=Path, required=True)
    parser.add_argument("--yunet", "--detector", dest="yunet", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--detect-size", type=int, choices=(256, 320), default=320)
    parser.add_argument("--score-threshold", type=float, default=0.85)
    parser.add_argument(
        "--limit", type=int, help="Annotate only the first N nonempty rows for a pilot"
    )
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("workers and limit must be positive")
    if not math.isfinite(args.score_threshold) or not 0 < args.score_threshold <= 1:
        parser.error("score-threshold must be finite and in (0,1]")
    source, output, detector = (
        path.expanduser().resolve() for path in (args.input, args.output, args.yunet)
    )
    rejected = Path(str(output) + ".rejected.jsonl")
    report_path = Path(str(output) + ".report.json")
    targets = (output, rejected, report_path)
    if source in targets or detector in targets or any(path.exists() for path in targets):
        raise FileExistsError("Use new output paths distinct from the input manifest and detector")
    _verify_yunet(detector)
    _single_thread_environment()
    # Initialize once before creating temporary files, so missing dependencies or
    # an unsupported OpenCV fail immediately rather than rejecting every frame.
    _init_worker(str(detector), args.detect_size, args.score_threshold)
    opencv_version = _CV2.__version__
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = []
    started = time.time()
    totals, reasons, sizes = Counter(), Counter(), Counter()
    score_min, score_max = 1.0, 0.0
    try:
        for target in targets:
            fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
            os.close(fd)
            temporary.append(Path(name))
        with (
            source.open("rb") as input_stream,
            temporary[0].open("wb") as accepted_stream,
            temporary[1].open("wb") as rejected_stream,
        ):
            original_stat = _stat_identity(input_stream)
            digest = hashlib.sha256()
            for block in iter(lambda: input_stream.read(8 * 1024**2), b""):
                digest.update(block)
            input_sha256 = digest.hexdigest()
            input_stream.seek(0)

            def consume(results):
                nonlocal score_min, score_max
                for _, annotated, info in results:
                    totals["attempted"] += 1
                    if annotated is None:
                        totals["rejected"] += 1
                        reasons[info["reason"]] += 1
                        _write(rejected_stream, info)
                    else:
                        totals["success"] += 1
                        sizes[f"{info['size'][0]}x{info['size'][1]}"] += 1
                        score_min, score_max = (
                            min(score_min, info["score"]),
                            max(score_max, info["score"]),
                        )
                        _write(accepted_stream, annotated)
                    if totals["attempted"] % 1000 == 0:
                        print(
                            json.dumps(
                                {
                                    "progress": dict(totals),
                                    "elapsed_seconds": round(time.time() - started, 1),
                                }
                            ),
                            file=sys.stderr,
                            flush=True,
                        )

            rows = _rows(input_stream, args.limit)
            if args.workers == 1:
                consume(map(_annotate, rows))
            else:
                with ProcessPoolExecutor(
                    max_workers=args.workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_worker,
                    initargs=(str(detector), args.detect_size, args.score_threshold),
                ) as executor:
                    consume(_ordered_results(executor, rows, max(2, args.workers * 4)))
            if _stat_identity(input_stream) != original_stat:
                raise RuntimeError(
                    "Input manifest changed while hashing/annotating; outputs not published"
                )
            for stream in (accepted_stream, rejected_stream):
                stream.flush()
                os.fsync(stream.fileno())
        _verify_yunet(detector)
        report = {
            "format": "pdgan_face_geometry_annotation_v1",
            "status": "complete" if totals["success"] else "no_usable_faces",
            "input": str(source),
            "input_sha256": input_sha256,
            "output": str(output),
            "output_sha256": _hash_file(temporary[0]),
            "rejected_output": str(rejected),
            "rejected_sha256": _hash_file(temporary[1]),
            "attempted_rows": totals["attempted"],
            "success_rows": totals["success"],
            "rejected_rows": totals["rejected"],
            "rejected_by_reason": dict(sorted(reasons.items())),
            "accepted_oriented_image_sizes": dict(sorted(sizes.items())),
            "accepted_score_range": [score_min, score_max] if totals["success"] else None,
            "detector": {
                "path": str(detector),
                "sha256": YUNET_SHA256,
                "bytes": YUNET_BYTES,
                "opencv_version": opencv_version,
                "backend": "opencv_cpu",
                "input_max_side": args.detect_size,
                "score_threshold": args.score_threshold,
                "nms_threshold": 0.3,
                "top_k": 5000,
            },
            "geometry_fields": FIELDS,
            "coordinate_space": "EXIF-oriented original image; x/original_width and y/original_height; unit interval",
            "landmark_order": "YuNet native: right eye, left eye, nose, right mouth corner, left mouth corner",
            "box_policy": "clip bounding box to image; reject nonpositive box or out-of-image landmarks",
            "face_policy": "exactly one detected face; no fallback geometry or random mask",
            "workers": args.workers,
            "opencv_threads_per_worker": 1,
            "input_order_preserved": True,
            "limit": args.limit,
            "pilot": args.limit is not None,
            "elapsed_seconds": time.time() - started,
            "tool_sha256": _hash_file(Path(__file__)),
        }
        with temporary[2].open("wb") as stream:
            _write(stream, report)
            stream.flush()
            os.fsync(stream.fileno())
        # Publish each complete file atomically, refuse races with another writer,
        # and publish the report last as the completion record.
        for temp, target in zip(temporary, targets):
            os.link(temp, target)
            temp.unlink()
        print(
            json.dumps(
                {
                    "report": str(report_path),
                    "success": totals["success"],
                    "rejected": totals["rejected"],
                    "output_sha256": report["output_sha256"],
                }
            ),
            flush=True,
        )
        return 0 if totals["success"] else 2
    finally:
        for path in temporary:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
