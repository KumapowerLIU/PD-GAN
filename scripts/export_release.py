"""Export only the EMA and its frozen coarse prior from a trusted training run."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from pdgan_stage2.prior import tensor_digest


def export(checkpoint: Path, output: Path, domain: str) -> None:
    payload = torch.load(checkpoint, weights_only=True, mmap=True, map_location="cpu")
    arch = payload["generator_architecture"]
    if (
        arch["name"] != "pdgan_spade_spd_multiscale_latent_v1"
        or arch["base_channels"] != 64
        or arch["z_dim"] != 128
    ):
        raise ValueError("This exporter requires the 256px multiscale SPDNorm generator")
    prior = payload["prior"]
    provenance = dict(prior["provenance"])
    provenance.pop("checkpoint", None)
    if provenance["fixture"] or provenance["kind"] != "csa_stage1":
        raise ValueError("Expected a trained CSA stage-one prior")
    states = {"ema": payload["ema"], "prior": prior["state"]}
    digests = {"ema": payload["state_sha256"]["ema"], "prior": provenance["state_sha256"]}
    flat = {}
    for name, state in states.items():
        if tensor_digest(state) != digests[name]:
            raise ValueError(f"{name} digest mismatch")
        for key, value in state.items():
            if not torch.isfinite(value).all():
                raise ValueError(f"Non-finite values in {key}")
            flat[f"{name}.{key}"] = value.detach().contiguous()
    metadata = {
        "format": "pdgan_ema_v1",
        "domain": domain,
        "step": str(payload["step"]),
        "ema_sha256": digests["ema"],
        "prior_format": prior["format"],
        "prior": json.dumps(provenance, sort_keys=True),
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    temp = output.with_suffix(".partial")
    save_file(flat, temp, metadata=metadata)
    restored = load_file(temp)
    if set(restored) != set(flat) or any(not torch.equal(restored[k], flat[k]) for k in flat):
        raise ValueError("Export failed its exact tensor round trip")
    digest = hashlib.sha256()
    with temp.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    temp.replace(output)
    print(
        json.dumps(
            dict(
                file=output.name,
                domain=domain,
                step=payload["step"],
                bytes=output.stat().st_size,
                sha256=digest.hexdigest(),
                **digests,
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--domain", choices=["general", "face"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    export(args.checkpoint, args.output, args.domain)
