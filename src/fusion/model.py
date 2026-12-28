"""Fusion model. Consumes the frozen features from extract.py; only the parts here are trained.

PROPOSED     the report's design: one boundary token, one spectral token (DCT + MST merged), CLIP token as the
             query of one cross-attention, then LayerNorm and a two-layer MLP. No residual connection.
RECOMMENDED  6 boundary tokens (rgb / residual x 3 feature levels), separate spectral tokens (DCT, MST-8, MST-16,
             MST-32), one cross-attention per branch, and a gated residual so that the CLIP token itself reaches
             the classifier. docs/FUSION.md has the test behind each choice.
"""
from dataclasses import dataclass, replace

import torch
import torch.nn as nn

from ..branch1_clip.clip_branch import CLIPBranchConfig, build_projection_head_only
from ..branch2_sam.head import Head

SPECTRAL_NAMES = {"single": ("dct+mst",), "separate": ("dct", "mst"),
                  "per_scale": ("dct", "mst8", "mst16", "mst32")}


@dataclass(frozen=True)
class FusionConfig:
    boundary: str = "pool"        # pool (1 token) | levels (6 tokens) | all (96 tokens)
    spectral: str = "single"      # single | separate | per_scale
    attention: str = "joint"      # joint (one attention over all tokens) | per_branch
    residual: bool = False        # add the CLIP token back after attention
    branches: tuple = ("boundary", "spectral")  # () = CLIP only; use subsets for ablations
    dim: int = 512
    heads: int = 8
    dropout: float = 0.1

    def __post_init__(self):
        if self.boundary not in ("pool", "levels", "all") or self.spectral not in SPECTRAL_NAMES:
            raise ValueError("unknown boundary/spectral mode")
        if self.attention not in ("joint", "per_branch"):
            raise ValueError("attention must be 'joint' or 'per_branch'")
        if not set(self.branches) <= {"boundary", "spectral"}:
            raise ValueError("branches must be a subset of ('boundary', 'spectral')")
        if not self.residual and not self.branches:
            raise ValueError("CLIP only needs residual=True")


PROPOSED = FusionConfig()
RECOMMENDED = FusionConfig(boundary="levels", spectral="per_scale", attention="per_branch", residual=True)
CLIP_ONLY = replace(RECOMMENDED, branches=())


def to_token(d_in, dim):
    return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, dim), nn.GELU(), nn.Linear(dim, dim), nn.LayerNorm(dim))


class SpectralTokens(nn.Module):
    """dct (B,512) + mst (B,3,1024) -> (B, n, dim) with n = 1, 2 or 4."""

    def __init__(self, mode, dim=512):
        super().__init__()
        self.mode = mode
        sizes = {"single": (512 + 3 * 1024,), "separate": (512, 3 * 1024), "per_scale": (512, 1024, 1024, 1024)}[mode]
        self.proj = nn.ModuleList(to_token(s, dim) for s in sizes)
        self.kind = nn.Parameter(torch.randn(len(sizes), dim) * 0.02)

    def forward(self, dct, mst):
        parts = {"single": lambda: [torch.cat([dct, mst.flatten(1)], -1)], "separate": lambda: [dct, mst.flatten(1)],
                 "per_scale": lambda: [dct, *mst.unbind(1)]}[self.mode]()
        return torch.stack([p(x) for p, x in zip(self.proj, parts)], 1) + self.kind


class BoundaryLevels(nn.Module):
    """sam (B,96,512) -> (B,6,dim): average the 16 cells of each input (rgb, residual) and FPN level first, then
    project. Averaging before the projection removes noise, and 6 tokens do not drown the 4 spectral ones."""

    def __init__(self, dim=512):
        super().__init__()
        self.proj = to_token(512, dim)
        self.kind = nn.Parameter(torch.randn(6, dim) * 0.02)

    def forward(self, sam):
        return self.proj(sam.unflatten(1, (6, 16)).mean(2)) + self.kind


class FusionModel(nn.Module):
    def __init__(self, cfg=PROPOSED):
        super().__init__()
        self.cfg, d = cfg, cfg.dim
        self.semantic = build_projection_head_only(CLIPBranchConfig(output_dim=d))
        if "boundary" in cfg.branches and cfg.boundary == "levels":
            self.boundary = BoundaryLevels(d)
        elif "boundary" in cfg.branches:
            self.boundary = Head(96, dim=d)
            self.boundary.cls = nn.Identity()  # Branch 2's temporary classifier is replaced by the fusion head
        if "spectral" in cfg.branches:
            self.spectral = SpectralTokens(cfg.spectral, d)
        groups = [] if not cfg.branches else (["joint"] if cfg.attention == "joint" else list(cfg.branches))
        self.attn = nn.ModuleDict({g: nn.MultiheadAttention(d, cfg.heads, cfg.dropout, batch_first=True) for g in groups})
        self.gate = nn.ModuleDict({g: nn.Linear(2 * d, 1) for g in groups} if cfg.residual else {})
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(256, 1))

    def tokens(self, f):
        t = {}
        if "boundary" in self.cfg.branches:
            if self.cfg.boundary == "levels":
                t["boundary"] = self.boundary(f["sam"])
            else:
                b = self.boundary.tokens(f["sam"])
                t["boundary"] = b.mean(1, keepdim=True) if self.cfg.boundary == "pool" else b
        if "spectral" in self.cfg.branches:
            t["spectral"] = self.spectral(f["dct"], f["mst"])
        return t

    def forward(self, f, details=False):
        """f: dict of features (see extract.py). Returns logits (B,), or (logits, details) for the interface."""
        q = self.semantic(f["clip"])
        t = self.tokens(f)
        if self.cfg.attention == "joint" and t:
            groups = {"joint": torch.cat(list(t.values()), 1)}
        else:
            groups = t
        fused, info = q if self.cfg.residual else 0.0, {}
        for g, kv in groups.items():
            out, w = self.attn[g](q.unsqueeze(1), kv, kv, need_weights=details)
            out = out.squeeze(1)
            if self.cfg.residual:
                s = torch.sigmoid(self.gate[g](torch.cat([q, out], -1)))
                out = s * out
                info[f"gate_{g}"] = s.squeeze(-1)
            fused = fused + out
            if details:
                info[f"attention_{g}"] = w.squeeze(1)
        logit = self.head(self.norm(fused)).squeeze(-1)
        return (logit, info) if details else logit
