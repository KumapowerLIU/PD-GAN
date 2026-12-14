"""Train a 256px PD-GAN from a frozen CSA prior, or resume a saved run."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from pdgan_pconv.data import EpochMicrobatches, IndexedImages

from .checkpoint import atomic_json, restore, save, source_signature
from .completed_hinge import CompletedHingeObjective
from .config import Config
from .evaluation import evaluate
from .lpips_loss import LPIPSLoss
from .prior import prior_from_export
from .trainer import Trainer


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_init(_):
    torch.set_num_threads(1)


def make_dataset(config, validation=False):
    return IndexedImages(
        config.validation_manifest if validation else config.train_manifest,
        config.image_size,
        config.seed,
        not validation,
        None,
        config.mask_min_fraction,
        config.mask_max_fraction,
        face_masks=config.face_masks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Training recipe in JSON format")
    parser.add_argument("--output", required=True, help="Run directory")
    parser.add_argument("--resume", help="Path to the run's latest.pt")
    parser.add_argument(
        "--max-updates", type=int, help="Stop and save after this many additional updates"
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.max_updates is not None and args.max_updates < 1:
        parser.error("--max-updates must be positive")
    config = Config.load(args.config)
    if Path(config.train_manifest).resolve() == Path(config.validation_manifest).resolve():
        raise ValueError("Use separate training and validation manifests")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (output / "latest.pt").exists() and not args.resume:
        raise ValueError("Existing run requires explicit resume")
    if (
        args.resume
        and (output / "latest.pt").exists()
        and Path(args.resume).resolve() != (output / "latest.pt").resolve()
    ):
        raise ValueError("Resume must use the latest committed checkpoint")
    if (output / "config.json").exists() and json.loads(
        (output / "config.json").read_text()
    ) != config.as_dict():
        raise ValueError("Existing configuration differs")
    atomic_json(output / "config.json", config.as_dict())
    torch.set_num_threads(4)
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Install a CUDA-enabled build of PyTorch or use --device cpu for small tests"
            )
        torch.cuda.set_device(0)
        if config.amp == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Use "amp": "fp32" on a GPU without BF16 support')
        free, total = torch.cuda.mem_get_info()
        budget = config.memory_budget_gib * 1024**3
        if free < budget + 1024**3:
            raise RuntimeError(
                "Insufficient free GPU memory for memory_budget_gib plus 1 GiB of headroom"
            )
        torch.cuda.set_per_process_memory_fraction(budget / total)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False
    seed_all(config.seed)
    stopping = False

    def stop(_sig, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    base = {
        "pid": os.getpid(),
        "device": str(device),
        "created_at": time.time(),
    }
    (output / "worker.pid").write_text(str(os.getpid()) + "\n")
    atomic_json(output / "state.json", dict(**base, status="initializing"))
    try:
        train, validation = make_dataset(config), make_dataset(config, True)
        if len(train) < config.batch_size:
            raise ValueError("Training requires at least one full effective batch")
        progress = {
            "epoch": 0,
            "cursor": 0,
            "size": len(train),
            "sha256": train.sha256,
            "validation_sha256": validation.sha256,
        }
        if args.resume:
            payload = torch.load(args.resume, map_location="cpu", weights_only=True)
            saved_progress = payload["data_progress"]
            for key in ("size", "sha256", "validation_sha256"):
                if progress[key] != saved_progress[key]:
                    raise ValueError("Training or validation manifest changed")
            progress = saved_progress
            prior = prior_from_export(payload["prior"])
        else:
            from pdgan import load_prior

            prior = load_prior(config.prior_checkpoint, device="cpu")
        lpips = LPIPSLoss(config.lpips_backbone_weights, config.lpips_calibration_weights)
        criterion = CompletedHingeObjective(lpips, config.diversity)
        trainer = Trainer(config, prior, criterion, device)
        if args.resume:
            restore(trainer, payload)
            del payload
        usable = len(train) // config.batch_size * config.batch_size
        if progress["epoch"] * usable + progress["cursor"] != trainer.seen_images:
            raise ValueError("Dataset cursor and completed samples differ")
        initial = trainer.step
        atomic_json(
            output / "run.json",
            dict(
                **base,
                source=source_signature(),
                loss=criterion.provenance,
                generator=trainer.generator.architecture(),
                train_records=len(train),
                data_counts=train.counts,
                validation_records=len(validation),
                z_rule="private CPU generator; seed20261102+2*step for G and +1 for D",
                secondary_z_rule="primary seed + 1000000007; verified distinct CPU draws",
                memory_budget_gib=config.memory_budget_gib,
            ),
        )
        with (output / "metrics.jsonl").open("a", buffering=1) as log:
            while trainer.step < config.max_steps and not stopping:
                if args.max_updates and trainer.step - initial >= args.max_updates:
                    break
                if progress["cursor"] == usable:
                    progress["epoch"] += 1
                    progress["cursor"] = 0
                sampler = EpochMicrobatches(
                    len(train),
                    config.batch_size,
                    config.batch_size,
                    progress["epoch"],
                    config.seed,
                    progress["cursor"],
                )
                loader = DataLoader(
                    train,
                    batch_sampler=sampler,
                    num_workers=config.workers,
                    pin_memory=device.type == "cuda",
                    worker_init_fn=worker_init,
                    generator=torch.Generator().manual_seed(config.seed + progress["epoch"]),
                )
                for batch in loader:
                    start = time.monotonic()
                    terms = trainer.train_batch(batch["image"], batch["valid"])
                    progress["cursor"] += len(batch["image"])
                    record = dict(
                        event="step",
                        step=trainer.step,
                        epoch=progress["epoch"],
                        seconds=time.monotonic() - start,
                        indices_sha256=hashlib.sha256(batch["index"].numpy().tobytes()).hexdigest(),
                        **terms,
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3
                        if device.type == "cuda"
                        else 0,
                        reserved_gib=torch.cuda.memory_reserved() / 1024**3
                        if device.type == "cuda"
                        else 0,
                    )
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    atomic_json(
                        output / "state.json",
                        dict(
                            **base,
                            status="running",
                            step=trainer.step,
                            seen_images=trainer.seen_images,
                            data_progress=progress.copy(),
                            time=time.time(),
                            last_update=record,
                        ),
                    )
                    if trainer.step % config.log_every == 0 or trainer.step == initial + 1:
                        print(json.dumps(record), flush=True)
                    if trainer.step == 1 or trainer.step % config.save_every == 0:
                        save(trainer, output, progress)
                    if trainer.step % config.evaluate_every == 0:
                        result = evaluate(
                            trainer.ema,
                            trainer.prior,
                            validation,
                            device,
                            output / "evaluations" / f"step-{trainer.step:08d}",
                            trainer.step,
                            variants=config.evaluation_variants,
                            count=config.validation_images,
                            seed=config.evaluation_seed,
                        )
                        log.write(
                            json.dumps(
                                {
                                    "event": "evaluation",
                                    "step": trainer.step,
                                    "summary": result["summary"],
                                }
                            )
                            + "\n"
                        )
                    if (
                        stopping
                        or trainer.step >= config.max_steps
                        or (args.max_updates and trainer.step - initial >= args.max_updates)
                    ):
                        break
                del loader
            saved = output / f"checkpoint-{trainer.step:08d}.pt"
            if not saved.exists():
                saved = save(trainer, output, progress)
            atomic_json(
                output / "state.json",
                dict(
                    **base,
                    status="complete" if trainer.step >= config.max_steps else "stopped",
                    step=trainer.step,
                    checkpoint=str(saved),
                    seen_images=trainer.seen_images,
                    data_progress=progress,
                    time=time.time(),
                ),
            )
        train.close()
        validation.close()
    except BaseException as error:
        atomic_json(
            output / "state.json",
            dict(**base, status="failed", error=repr(error), time=time.time()),
        )
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
