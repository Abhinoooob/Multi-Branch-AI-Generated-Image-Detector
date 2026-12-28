import json
from pathlib import Path
from typing import Optional

import torch

from .config import GridFixConfig
from .model import MaskedSpectralTransformer


def resolve_device(
    requested: str = "auto",
) -> torch.device:
    requested = requested.lower()

    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but torch.cuda.is_available() is False."
            )
        return torch.device("cuda")

    if requested == "cpu":
        return torch.device("cpu")

    raise ValueError(
        "device must be one of: auto, cpu, cuda"
    )


def _torch_load(
    checkpoint_path: Path,
    device: torch.device,
):
    try:
        return torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        # Compatibility with older PyTorch.
        return torch.load(
            checkpoint_path,
            map_location=device,
        )


def load_gridfix_model(
    checkpoint_path: str | Path,
    device: torch.device,
    config: Optional[GridFixConfig] = None,
) -> MaskedSpectralTransformer:
    """
    Load MST GridFix v2 from the original training checkpoint.

    Expected notebook checkpoint:
        {
          "architecture_version": "mst-gridfix-v2",
          "model_state": ...
        }
    """
    cfg = config or GridFixConfig()
    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    print(f"[LOAD] checkpoint: {path}")
    print(f"[LOAD] device:     {device}")

    checkpoint = _torch_load(
        path,
        device,
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Checkpoint must be a dictionary produced by the GridFix training code."
        )

    version = checkpoint.get(
        "architecture_version"
    )

    if version is not None and version != cfg.architecture_version:
        raise RuntimeError(
            f"Checkpoint architecture={version!r}, "
            f"but this package expects {cfg.architecture_version!r}."
        )

    if "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        # Permit a raw state_dict only if all values look tensor-like.
        if checkpoint and all(
            isinstance(k, str)
            for k in checkpoint.keys()
        ) and any(
            k.startswith("encoder.")
            or k.startswith("patch_embeds.")
            or k.startswith("decoder_heads.")
            for k in checkpoint.keys()
        ):
            state_dict = checkpoint
        else:
            raise RuntimeError(
                "Could not find model weights. Expected key 'model_state'."
            )

    model = MaskedSpectralTransformer(
        cfg
    ).to(device)

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"[LOAD] GridFix v2 loaded: "
        f"{parameters / 1e6:.1f}M parameters"
    )

    return model


def load_tstar(
    threshold: float | None = None,
    threshold_json: str | Path | None = None,
) -> float | None:
    """
    Load a fixed T*. A direct numeric --threshold overrides JSON.
    """
    if threshold is not None:
        return float(threshold)

    if threshold_json is None:
        return None

    path = Path(threshold_json)

    if not path.is_file():
        raise FileNotFoundError(
            f"T* JSON not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:
        payload = json.load(handle)

    for key in (
        "tstar",
        "threshold",
        "best_threshold",
    ):
        if key in payload:
            return float(
                payload[key]
            )

    raise KeyError(
        f"No T* value found in {path}. "
        "Expected one of: tstar, threshold, best_threshold."
    )
