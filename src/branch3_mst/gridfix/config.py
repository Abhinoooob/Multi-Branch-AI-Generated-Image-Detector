from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class GridFixConfig:
    """
    Architecture constants copied from MST GridFix v2 inference/training code.
    Changing these values will make the model incompatible with the trained
    checkpoint.
    """
    architecture_version: str = "mst-gridfix-v2"

    spectrum_size: int = 256
    embed_dim: int = 512
    num_heads: int = 8
    encoder_layers: int = 12
    decoder_layers: int = 4
    mask_ratio: float = 0.40

    stage_patch_sizes: Tuple[int, int, int] = (8, 16, 32)
    srs_weights: Tuple[float, float, float] = (0.2, 0.3, 0.5)

    input_patch_stride_ratio: float = 0.50
    output_blend_margin_ratio: float = 0.25
    conv_decoder_channels: int = 32
    radial_pe_strength: float = 0.25

    score_direction: str = "lower_is_ai"
