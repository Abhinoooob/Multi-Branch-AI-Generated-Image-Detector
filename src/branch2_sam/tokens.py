"""BoundaryTokenGenerator: image -> boundary tokens, end to end (frozen SAM 2 + the trained head).

    gen = BoundaryTokenGenerator.from_checkpoint("sam_out/final_ss384_c384/branch2_token_projection.pt")
    tokens = gen.from_pil([Image.open("a.jpg"), Image.open("b.jpg")])   # (2, 96, 512)

Tokens made this way match the cached ones up to fp16 rounding and the JPEG quality used in
preprocessing (the cache draws a random quality 75-95 per image; from_pil uses a fixed one).
"""
import torch
import torch.nn as nn

from .config import MODEL, MODES
from .data import preprocess
from .encoder import load_encoder, pooled, sam_input
from .head import Head


class BoundaryTokenGenerator(nn.Module):
    def __init__(self, encoder, head, variant="both", crop=384, short_side=384):
        super().__init__()
        self.encoder, self.head = encoder, head.eval()
        self.variant, self.crop, self.short_side = variant, crop, short_side

    @classmethod
    def from_checkpoint(cls, path, device=None, random_init=False, variant=None, crop=384, short_side=384):
        """Load `branch2_token_projection.pt`.

        Two formats are accepted: the full one written by evaluate.py (dict with "head", "variant",
        "n_tokens", "crop", "short_side", "model_id"), and a bare Head state_dict from older scripts.
        A bare state_dict carries no preprocessing settings, so `crop`/`short_side` (default 384/384, the main
        protocol) are assumed and `variant` is inferred from the token count (96 = "both"); pass `variant`
        explicitly for 48-token heads.
        """
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(path, map_location="cpu")
        if "head" not in ck:  # legacy: the file IS the Head state_dict
            n = ck["pos"].shape[1]
            if variant is None and n != 96:
                raise ValueError(f"{n}-token head: pass variant='rgb' or 'residual'")
            ck = {"head": ck, "n_tokens": n, "variant": variant or "both", "crop": crop, "short_side": short_side}
            print(f"note: {path} is a bare state_dict; assuming variant={ck['variant']}, crop={crop}, short_side={short_side}")
        head = Head(ck["n_tokens"])
        head.load_state_dict(ck["head"])
        enc = load_encoder(device, random_init, model_id=ck.get("model_id", MODEL))
        return cls(enc, head.to(device), ck["variant"], ck["crop"], ck["short_side"])

    @property
    def device(self):
        return next(self.head.parameters()).device

    @torch.no_grad()
    def forward(self, x):
        """x: (B,3,crop,crop) float in [0,1], already preprocessed. Returns (B, n_tokens, 512)."""
        x = x.to(self.device)
        modes = MODES if self.variant == "both" else (self.variant,)
        feats = torch.cat([pooled(self.encoder, sam_input(x, m), self.crop) for m in modes], 1)
        return self.head.tokens(feats)

    def from_pil(self, images, jpeg_quality=85):
        """List of PIL images -> tokens, using the same preprocessing as training."""
        x = torch.stack([preprocess(im, self.short_side, self.crop, jpeg_quality) for im in images])
        return self(x)
