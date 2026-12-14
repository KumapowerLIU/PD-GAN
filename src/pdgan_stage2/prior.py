"""Integrity checks and loading for the frozen CSA stage-one prior."""

from __future__ import annotations

import hashlib

import torch


def tensor_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((value.dtype, tuple(value.shape))).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def prior_kind_from_provenance(provenance):
    name = provenance.get("architecture", {}).get("name")
    kinds = {"csa_stage1_rough_unet_v1": "csa_stage1"}
    if name not in kinds:
        raise ValueError(f"Unsupported frozen prior architecture: {name}")
    return kinds[name]


def _prior_class(kind):
    if kind == "csa_stage1":
        from .csa_prior import FrozenCSAPrior

        return FrozenCSAPrior
    raise ValueError(f"Unsupported frozen prior kind: {kind}")


def prior_from_checkpoint(path, expected_sha256="", *, kind="csa_stage1", allow_test_fixture=False):
    return _prior_class(kind).from_checkpoint(
        path, expected_sha256, allow_test_fixture=allow_test_fixture
    )


def prior_from_export(payload, *, expected_kind=None, allow_test_fixture=False):
    kind = prior_kind_from_provenance(payload["provenance"])
    if expected_kind is not None and kind != expected_kind:
        raise ValueError("Embedded prior kind differs from configuration")
    return _prior_class(kind).from_export(payload, allow_test_fixture=allow_test_fixture)


def prior_label(prior):
    name = getattr(prior, "provenance", {}).get("architecture", {}).get("name")
    return "CSA stage-one prior" if name == "csa_stage1_rough_unet_v1" else "Coarse prior"
