"""Frozen SAM 2 image encoder, the Laplacian residual input, and token pooling."""
import numpy as np
import torch
import torch.nn.functional as F

from .config import GRID, MODEL

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
LAPLACE = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])


def load_encoder(device, random_init=False, seed=42, model_id=MODEL):
    """SAM 2 vision encoder (Hiera + FPN), frozen, eval mode. random_init=True is the untrained control."""
    from transformers import Sam2Config, Sam2Model
    if random_init:
        torch.manual_seed(seed)
        model = Sam2Model(Sam2Config())
    else:
        model = Sam2Model.from_pretrained(model_id)
    return model.vision_encoder.eval().requires_grad_(False).to(device)


def sam_input(x, mode):
    """(B,3,H,W) in [0,1] -> (B,3,1024,1024) SAM 2 input, zero-padded bottom/right (never upsampled).

    mode "rgb":      ImageNet-normalised pixels.
    mode "residual": per-channel Laplacian high-pass, standardised per image.
    """
    if mode == "rgb":
        x = (x - MEAN.to(x)) / STD.to(x)
    else:
        k = LAPLACE.to(x).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        x = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), k, groups=3)
        m = x.mean((1, 2, 3), keepdim=True)
        x = (x - m) / (x.std((1, 2, 3), keepdim=True) + 1e-6)
    return F.pad(x, (0, 1024 - x.shape[-1], 0, 1024 - x.shape[-2]))


@torch.no_grad()
def pooled(encoder, x, crop, grid=GRID):
    """(B, 3*grid*grid, 512) features: 3 FPN levels x grid x grid cells, [mean | std] of 256 channels.

    Only the area covered by the image is pooled (the zero padding is excluded).
    """
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        feats = encoder(pixel_values=x).fpn_hidden_states
    out = []
    for f in feats:
        f = f.float()
        v = int(np.ceil(crop * f.shape[-1] / 1024))
        f = f[..., :v, :v]
        mu = F.adaptive_avg_pool2d(f, grid)
        sd = (F.adaptive_avg_pool2d(f * f, grid) - mu * mu).clamp_min(0).sqrt()
        out.append(torch.cat([mu, sd], 1).flatten(2).transpose(1, 2))
    return torch.cat(out, 1)
