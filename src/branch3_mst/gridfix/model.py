import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GridFixConfig


def _sincos_1d(positions: torch.Tensor, dim: int) -> torch.Tensor:
    """Deterministic sine/cosine features for arbitrary scalar positions."""
    if dim % 2 != 0:
        raise ValueError("1D sine/cosine dimension must be even")

    half = dim // 2
    omega = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, dtype=torch.float32)
        / max(1, half - 1)
    )
    phase = positions.reshape(-1, 1) * omega.reshape(1, -1) * math.pi
    return torch.cat([torch.sin(phase), torch.cos(phase)], dim=-1)


def build_2d_sinusoidal_pe(
    grid_h: int,
    grid_w: int,
    embed_dim: int,
    radial_strength: float,
) -> torch.Tensor:
    """
    Centred 2D sine/cosine positional encoding with the same deterministic
    radial component used by MST GridFix v2.
    """
    if embed_dim % 4 != 0:
        raise ValueError("embed_dim must be divisible by 4")

    y = torch.linspace(-1.0, 1.0, steps=grid_h, dtype=torch.float32)
    x = torch.linspace(-1.0, 1.0, steps=grid_w, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")

    y_pe = _sincos_1d(yy.reshape(-1), embed_dim // 2)
    x_pe = _sincos_1d(xx.reshape(-1), embed_dim // 2)
    xy_pe = torch.cat([y_pe, x_pe], dim=-1)

    radius = torch.sqrt(xx.square() + yy.square()) / math.sqrt(2.0)
    radial_pe = _sincos_1d(radius.reshape(-1), embed_dim)

    return xy_pe + radial_strength * radial_pe


class SpectralPatchEmbed(nn.Module):
    """Overlap-aware spectral patch embedding used by GridFix v2."""

    def __init__(
        self,
        patch_size: int,
        in_channels: int,
        embed_dim: int,
        stride_ratio: float,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.stride = max(1, int(round(patch_size * stride_ratio)))

        self.unfold = nn.Unfold(
            kernel_size=patch_size,
            stride=self.stride,
        )
        self.proj = nn.Linear(
            in_channels * patch_size * patch_size,
            embed_dim,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        target_grid: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        b, c, h, w = x.shape
        ps = self.patch_size
        st = self.stride

        if h < ps or w < ps:
            raise ValueError(
                f"Input {(h, w)} is smaller than patch size {ps}"
            )

        raw = self.unfold(x)
        overlap_h = (h - ps) // st + 1
        overlap_w = (w - ps) // st + 1
        raw = raw.view(
            b,
            c * ps * ps,
            overlap_h,
            overlap_w,
        )

        if target_grid is None:
            target_grid = (h // ps, w // ps)

        pooled = F.adaptive_avg_pool2d(
            raw,
            target_grid,
        )
        pooled = pooled.flatten(2).transpose(1, 2)

        return self.norm(
            self.proj(pooled)
        )


class SharedViTEncoder(nn.Module):
    """Shared global-attention ViT encoder for all scales."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
    ):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        visible_tokens: torch.Tensor,
    ) -> torch.Tensor:
        return self.norm(
            self.encoder(visible_tokens)
        )


class SpectralDecoderHead(nn.Module):
    """
    Transformer decoder + overlap-add pixel projection + Conv2D refinement.
    """

    def __init__(
        self,
        patch_size: int,
        embed_dim: int,
        num_heads: int,
        num_layers: int,
        blend_margin_ratio: float,
        conv_channels: int,
    ):
        super().__init__()

        self.patch_size = patch_size
        self.blend_margin = max(
            1,
            int(round(patch_size * blend_margin_ratio)),
        )
        self.output_patch_size = (
            patch_size + 2 * self.blend_margin
        )
        self.patch_dim = (
            self.output_patch_size
            * self.output_patch_size
        )

        self.dec_embed = nn.Linear(
            embed_dim,
            embed_dim,
            bias=True,
        )
        self.mask_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )
        nn.init.normal_(
            self.mask_token,
            std=0.02,
        )

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.decoder = nn.TransformerEncoder(
            decoder_layer,
            num_layers=num_layers,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.pred = nn.Linear(
            embed_dim,
            self.patch_dim,
        )

        self.conv_refiner = nn.Sequential(
            nn.Conv2d(
                1,
                conv_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                conv_channels,
                conv_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.GELU(),
            nn.Conv2d(
                conv_channels,
                1,
                kernel_size=3,
                padding=1,
            ),
        )

        # Same initialization as training architecture.
        nn.init.zeros_(
            self.conv_refiner[-1].weight
        )
        nn.init.zeros_(
            self.conv_refiner[-1].bias
        )

    def forward(
        self,
        encoded_visible: torch.Tensor,
        visible_indices: torch.Tensor,
        masked_indices: torch.Tensor,
        num_patches: int,
        pe: torch.Tensor,
    ):
        b, _, d = encoded_visible.shape

        x_vis = (
            self.dec_embed(encoded_visible)
            + pe[visible_indices]
        )

        full_seq = torch.zeros(
            b,
            num_patches,
            d,
            device=encoded_visible.device,
            dtype=x_vis.dtype,
        )

        full_seq.scatter_(
            1,
            visible_indices.unsqueeze(-1).expand(-1, -1, d),
            x_vis,
        )

        if masked_indices.shape[1] > 0:
            mask_tokens = (
                self.mask_token
                .to(dtype=x_vis.dtype)
                .expand(
                    b,
                    masked_indices.shape[1],
                    -1,
                )
            )

            full_seq.scatter_(
                1,
                masked_indices.unsqueeze(-1).expand(-1, -1, d),
                (
                    mask_tokens
                    + pe[masked_indices].to(dtype=x_vis.dtype)
                ),
            )

        out = self.norm(
            self.decoder(full_seq)
        )

        full_recon = self.pred(out)

        pred_masked = full_recon.gather(
            1,
            masked_indices.unsqueeze(-1).expand(
                -1,
                -1,
                self.patch_dim,
            ),
        )

        return pred_masked, full_recon

    def tokens_to_map(
        self,
        recon_seq: torch.Tensor,
        output_size: Tuple[int, int],
    ) -> torch.Tensor:
        """
        Normalised overlap-add reconstruction followed by residual Conv2D
        blending. This is the GridFix v2 reconstruction path.
        """
        h, w = output_size
        m = self.blend_margin
        padded_size = (
            h + 2 * m,
            w + 2 * m,
        )

        patches = recon_seq.transpose(1, 2)

        recon_sum = F.fold(
            patches,
            output_size=padded_size,
            kernel_size=self.output_patch_size,
            stride=self.patch_size,
        )

        overlap_count = F.fold(
            torch.ones_like(patches),
            output_size=padded_size,
            kernel_size=self.output_patch_size,
            stride=self.patch_size,
        )

        coarse_padded = (
            recon_sum
            / overlap_count.clamp_min(1e-6)
        )

        coarse = coarse_padded[
            :,
            :,
            m:m + h,
            m:m + w,
        ]

        return (
            coarse
            + self.conv_refiner(coarse)
        )


class MaskedSpectralTransformer(nn.Module):
    """
    MST GridFix v2 inference architecture.

    The module hierarchy/names match the notebook/training checkpoint so
    `load_state_dict(..., strict=True)` remains valid.
    """

    def __init__(
        self,
        config: Optional[GridFixConfig] = None,
    ):
        super().__init__()

        cfg = config or GridFixConfig()
        self.config = cfg
        self.spectrum_size = cfg.spectrum_size
        self.mask_ratio = cfg.mask_ratio
        self.embed_dim = cfg.embed_dim
        self.architecture_version = (
            cfg.architecture_version
        )

        self.encoder = SharedViTEncoder(
            cfg.embed_dim,
            cfg.num_heads,
            cfg.encoder_layers,
        )

        self.patch_embeds = nn.ModuleDict()
        self.decoder_heads = nn.ModuleDict()

        for ps in cfg.stage_patch_sizes:
            key = str(ps)
            grid = cfg.spectrum_size // ps

            self.patch_embeds[key] = SpectralPatchEmbed(
                ps,
                1,
                cfg.embed_dim,
                cfg.input_patch_stride_ratio,
            )

            self.decoder_heads[key] = SpectralDecoderHead(
                ps,
                cfg.embed_dim,
                cfg.num_heads,
                cfg.decoder_layers,
                cfg.output_blend_margin_ratio,
                cfg.conv_decoder_channels,
            )

            pe = build_2d_sinusoidal_pe(
                grid,
                grid,
                cfg.embed_dim,
                cfg.radial_pe_strength,
            )
            self.register_buffer(
                f"pe_{ps}",
                pe,
            )

    def _get_pe(
        self,
        patch_size: int,
    ) -> torch.Tensor:
        return getattr(
            self,
            f"pe_{patch_size}",
        )

    @torch.inference_mode()
    def reconstruct_scale(
        self,
        spectrum: torch.Tensor,
        patch_size: int,
    ) -> torch.Tensor:
        """Reconstruct one spectral scale without masking."""
        key = str(patch_size)
        grid = (
            self.spectrum_size
            // patch_size
        )
        n_tokens = grid * grid
        pe = self._get_pe(patch_size)

        tokens = self.patch_embeds[key](
            spectrum,
            target_grid=(grid, grid),
        )
        tokens = (
            tokens
            + pe.unsqueeze(0).to(
                dtype=tokens.dtype
            )
        )

        batch = tokens.shape[0]
        visible_indices = (
            torch.arange(
                n_tokens,
                device=spectrum.device,
            )
            .unsqueeze(0)
            .expand(batch, -1)
        )

        masked_indices = torch.empty(
            batch,
            0,
            dtype=torch.long,
            device=spectrum.device,
        )

        encoded = self.encoder(tokens)

        _, full_recon_seq = (
            self.decoder_heads[key](
                encoded,
                visible_indices,
                masked_indices,
                n_tokens,
                pe,
            )
        )

        return self.decoder_heads[
            key
        ].tokens_to_map(
            full_recon_seq,
            spectrum.shape[-2:],
        )

    @torch.inference_mode()
    def compute_srs_delta(
        self,
        spectrum: torch.Tensor,
    ) -> torch.Tensor:
        """
        Weighted multi-scale SRS map:
            0.2 * |x-r8| + 0.3 * |x-r16| + 0.5 * |x-r32|
        """
        deltas = []

        for ps, weight in zip(
            self.config.stage_patch_sizes,
            self.config.srs_weights,
        ):
            recon_map = self.reconstruct_scale(
                spectrum,
                ps,
            )
            delta = (
                spectrum
                - recon_map
            ).abs()
            deltas.append(
                weight * delta
            )

        return torch.stack(
            deltas,
            dim=0,
        ).sum(dim=0)

    @torch.inference_mode()
    def compute_scores(
        self,
        spectrum: torch.Tensor,
    ):
        """
        Return scalar weighted SRS and per-scale scalar residuals for a batch.
        """
        weighted_maps = []
        per_scale_maps = []

        for ps, weight in zip(
            self.config.stage_patch_sizes,
            self.config.srs_weights,
        ):
            recon_map = self.reconstruct_scale(
                spectrum,
                ps,
            )
            delta = (
                spectrum
                - recon_map
            ).abs()

            per_scale_maps.append(delta)
            weighted_maps.append(
                weight * delta
            )

        srs_map = torch.stack(
            weighted_maps,
            dim=0,
        ).sum(dim=0)

        srs_scores = srs_map.mean(
            dim=(1, 2, 3)
        )

        per_scale_scores = torch.stack(
            [
                d.mean(dim=(1, 2, 3))
                for d in per_scale_maps
            ],
            dim=1,
        )

        return (
            srs_scores,
            per_scale_scores,
            srs_map,
        )
