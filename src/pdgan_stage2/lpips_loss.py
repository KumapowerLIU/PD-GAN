"""Frozen official LPIPS AlexNet v0.1 with strictly verified local weights.

``pnet_rand=True`` prevents implicit torchvision downloads during construction.
Every trainable tensor is then replaced by a verified official pretrained tensor
before the metric becomes usable. Random features are never a fallback.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path

import torch
from torch import Tensor, nn

LPIPS_PACKAGE_VERSION = "0.1.4"
LPIPS_REFERENCE_COMMIT = "082bb24f84c091ea94de2867d34c4544f68e0963"
ALEXNET_WEIGHTS_URL = "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"
ALEXNET_SHA256 = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
ALEX_CALIBRATION_URL = (
    "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/"
    f"{LPIPS_REFERENCE_COMMIT}/lpips/weights/v0.1/alex.pth"
)
ALEX_CALIBRATION_SHA256 = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


def _verified_state(path: str | Path, expected: str, label: str) -> tuple[dict[str, Tensor], dict]:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Provide cached official LPIPS {label} weights: {path}")
    # Hash and deserialize the same file descriptor.
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
        actual = digest.hexdigest()
        if actual != expected:
            raise ValueError(f"LPIPS {label} weights failed official SHA256 verification")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(
        isinstance(value, Tensor) for value in state.values()
    ):
        raise ValueError(f"Invalid LPIPS {label} tensor state")
    return state, {"path": str(path.resolve()), "sha256": actual, "expected_sha256": expected}


def _strict_load(module: nn.Module, state: dict[str, Tensor], label: str) -> None:
    expected = module.state_dict()
    if set(state) != set(expected):
        raise ValueError(f"LPIPS {label} tensor keys differ from the audited architecture")
    for key, value in state.items():
        if (
            value.shape != expected[key].shape
            or value.dtype != expected[key].dtype
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(f"Invalid LPIPS {label} tensor: {key}")
    module.load_state_dict(state, strict=True)


def lpips_state_sha256(state: dict[str, Tensor]) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _state_sha256(module: nn.Module) -> str:
    return lpips_state_sha256(module.state_dict())


class LPIPSLoss(nn.Module):
    """Frozen AlexNet metric with a differentiable path to both completions."""

    def __init__(
        self,
        backbone_weights: str | Path | None = None,
        calibration_weights: str | Path | None = None,
        *,
        net: str = "alex",
        fixture_network: nn.Module | None = None,
        allow_test_fixture: bool = False,
    ):
        super().__init__()
        if net != "alex":
            raise ValueError("This audited LPIPS objective supports only the alex backbone")
        fixture = fixture_network is not None
        if fixture:
            if (
                not allow_test_fixture
                or backbone_weights is not None
                or calibration_weights is not None
            ):
                raise ValueError(
                    "Custom LPIPS networks require explicit diagnostic fixture mode without weights"
                )
            self.network = fixture_network
            asset_provenance = {"backbone": "fixture", "calibration": "fixture"}
        else:
            if allow_test_fixture:
                raise ValueError("Diagnostic fixture mode requires an explicit LPIPS network")
            if backbone_weights is None or calibration_weights is None:
                raise ValueError(
                    "Production LPIPS requires local official backbone and calibration weights"
                )
            backbone, backbone_info = _verified_state(backbone_weights, ALEXNET_SHA256, "AlexNet")
            calibration, calibration_info = _verified_state(
                calibration_weights, ALEX_CALIBRATION_SHA256, "AlexNet calibration"
            )
            try:
                import lpips
            except ImportError as error:
                raise ImportError(
                    "Install lpips==0.1.4 to use the production LPIPS objective"
                ) from error
            if version("lpips") != LPIPS_PACKAGE_VERSION:
                raise ValueError("Production LPIPS requires the audited lpips==0.1.4 package")
            # Construction cannot download. Its temporary random parameters do
            # not perturb the caller's generator/discriminator initialization.
            with torch.random.fork_rng(devices=[]):
                self.network = lpips.LPIPS(
                    net=net,
                    version="0.1",
                    pretrained=False,
                    pnet_rand=True,
                    pnet_tune=False,
                    use_dropout=True,
                    spatial=False,
                    eval_mode=True,
                    verbose=False,
                )
            feature_mapping = {
                key: "features." + key.split(".", 1)[1] for key in self.network.net.state_dict()
            }
            if {key for key in backbone if key.startswith("features.")} != set(
                feature_mapping.values()
            ):
                raise ValueError(
                    "Official AlexNet feature keys differ from the audited LPIPS backbone"
                )
            _strict_load(
                self.network.net,
                {key: backbone[source] for key, source in feature_mapping.items()},
                "backbone",
            )
            expected_calibration = {f"lin{index}.model.1.weight" for index in range(5)}
            if set(calibration) != expected_calibration:
                raise ValueError(
                    "LPIPS calibration tensor keys differ from the official AlexNet metric"
                )
            # linN and lins.N alias the same modules. Load each calibrated layer
            # strictly instead of the upstream whole-module strict=False load.
            for index in range(5):
                _strict_load(
                    getattr(self.network, f"lin{index}"),
                    {"model.1.weight": calibration[f"lin{index}.model.1.weight"]},
                    "calibration",
                )
            self.network.pnet_rand = False
            asset_provenance = {
                "backbone": {**backbone_info, "source": ALEXNET_WEIGHTS_URL},
                "calibration": {**calibration_info, "source": ALEX_CALIBRATION_URL},
            }
        self.network.float().eval().requires_grad_(False)
        self.provenance = {
            "kind": "lpips_v0.1",
            "package": "fixture" if fixture else "lpips",
            "package_version": "fixture" if fixture else LPIPS_PACKAGE_VERSION,
            "reference_repository": "https://github.com/richzhang/PerceptualSimilarity",
            "reference_commit": LPIPS_REFERENCE_COMMIT,
            "net": net,
            "version": "0.1",
            "fixture": fixture,
            "pretrained": not fixture,
            "calibrated": not fixture,
            "pnet_rand": False if not fixture else "fixture",
            "pnet_tune": False,
            "normalize": False,
            "input_range": [-1, 1],
            "input_color": "RGB",
            "input_region": "two_complete_rgb_images_with_shared_visible_context",
            "precision": "float32; autocast disabled",
            "dropout": "disabled; metric always eval",
            "target": "second_generated_completion_with_gradients",
            "reduction": "per-image calibrated LPIPS",
            "state_sha256": _state_sha256(self.network),
            **asset_provenance,
        }
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def _apply(self, fn, recurse: bool = True):
        # A parent .half()/.bfloat16() must not lower this frozen metric's precision.
        def preserve_float32(tensor):
            transformed = fn(tensor)
            if tensor.is_floating_point() and transformed.dtype != torch.float32:
                return tensor.to(device=transformed.device, dtype=torch.float32)
            return transformed

        return super()._apply(preserve_float32, recurse=recurse)

    def forward(self, first: Tensor, second: Tensor) -> Tensor:
        """Return the paired perceptual distance per image in FP32."""
        with torch.autocast(first.device.type, enabled=False):
            scores = self.network(first.float(), second.float(), normalize=False)
        if scores.shape != (first.shape[0], 1, 1, 1):
            raise ValueError("LPIPS must return one scalar per image")
        return scores.flatten()
