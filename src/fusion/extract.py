"""Frozen features of every branch for the SAME image, and a cache for the SAME dataset rows.

    python -m src.fusion.extract --mst-ckpt <mst.pth> --dct-ckpt <dct best.pt>

Every image first goes through one shared recipe (Branch 2's protocol): short side -> 384, JPEG re-encode with
quality 75-95 for both classes, centre crop 384x384. Only then does each branch apply its own transform. Without
this, each branch sees a different picture, and Defactify's per-generator image sizes leak into the features.

Output per image
    clip  (768,)       CLIP ViT-L/14 image embedding
    sam   (96, 512)    pooled SAM 2 features, [rgb | residual], before the trainable projection
    mst   (3, 1024)    MST encoder output at patch 8, 16, 32: [mean | std] over the patches of that scale
    dct   (512,)       DCT branch token
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ..branch1_clip.clip_branch import CLIPPreprocess
from ..branch2_sam.config import DATASET, MODES
from ..branch2_sam.data import column, make_splits, preprocess, rejpeg
from ..branch2_sam.encoder import load_encoder, pooled, sam_input
from ..branch3_dct.dct_model import DCTBranch, load_dct_model
from ..branch3_dct.dct_preprocessing import gray_to_tensor, prepare_eval_image
from ..branch3_mst.gridfix.checkpoint import load_gridfix_model
from ..branch3_mst.gridfix.config import GridFixConfig
from ..branch3_mst.gridfix.model import MaskedSpectralTransformer
from ..branch3_mst.gridfix.preprocessing import SpectrumPreprocessor

SIZE = 384
FEATURES = ("clip", "sam", "mst", "dct")


def canonical(img, jpeg_quality=85):
    """The shared recipe. PIL image -> 384x384 RGB PIL image."""
    img = img.convert("RGB")
    f = SIZE / min(img.size)
    img = img.resize((max(SIZE, round(img.width * f)), max(SIZE, round(img.height * f))), Image.BICUBIC)
    if jpeg_quality:
        img = rejpeg(img, jpeg_quality)
    left, top = (img.width - SIZE) // 2, (img.height - SIZE) // 2
    return img.crop((left, top, left + SIZE, top + SIZE))


def row_quality(row, seed=42):
    """Same per-row JPEG quality as Branch 2's own cache."""
    return random.Random(seed * 1_000_003 + row).randint(75, 95)


class Prepare:
    """Canonical image -> the input tensor of each branch."""

    def __init__(self):
        self.clip, self.spectrum = CLIPPreprocess(), SpectrumPreprocessor()

    def __call__(self, img, jpeg_quality=85):
        img = canonical(img, jpeg_quality)
        crop, _ = prepare_eval_image(img, 256)
        return {"clip": self.clip(img), "sam": preprocess(img, 0, SIZE, None),
                "mst": self.spectrum(img), "dct": gray_to_tensor(crop)}


@torch.no_grad()
def mst_features(model, spectrum):
    """(B,1,256,256) -> (B, 3, 1024): encoder output per patch scale, [mean | std] over patches. No masking."""
    out = []
    for ps in model.config.stage_patch_sizes:
        grid = model.spectrum_size // ps
        x = model.patch_embeds[str(ps)](spectrum, target_grid=(grid, grid))
        x = model.encoder(x + model._get_pe(ps).unsqueeze(0).to(x.dtype)).float()
        out.append(torch.cat([x.mean(1), x.std(1)], -1))
    return torch.stack(out, 1)


class FrozenBranches:
    """All frozen encoders. random_init=True builds them untrained (tests only: the numbers mean nothing)."""

    def __init__(self, mst_ckpt=None, dct_ckpt=None, device="cpu", random_init=False, clip_config=None):
        from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        self.device = torch.device(device)
        if random_init:
            cfg = clip_config or CLIPVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                                  num_attention_heads=4, patch_size=14, projection_dim=768)
            clip = CLIPVisionModelWithProjection(cfg)
            mst, dct = MaskedSpectralTransformer(GridFixConfig()), DCTBranch()
        else:
            if not (mst_ckpt and dct_ckpt):
                raise ValueError("--mst-ckpt and --dct-ckpt are required (the checkpoints are not in the repository)")
            clip = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14")
            mst = load_gridfix_model(mst_ckpt, self.device)
            dct = load_dct_model(dct_ckpt, self.device)[0].branch
        self.clip, self.mst, self.dct = (m.to(self.device).eval().requires_grad_(False) for m in (clip, mst, dct))
        self.sam = load_encoder(self.device, random_init)

    @torch.no_grad()
    def __call__(self, batch):
        b = {k: batch[k].to(self.device) for k in FEATURES}
        return {"clip": self.clip(pixel_values=b["clip"]).image_embeds.float(),
                "sam": torch.cat([pooled(self.sam, sam_input(b["sam"], m), SIZE) for m in MODES], 1),
                "mst": mst_features(self.mst, b["mst"]),
                "dct": self.dct(b["dct"]).float()}

    def from_pil(self, images, jpeg_quality=85):
        prep = Prepare()
        rows = [prep(im, jpeg_quality) for im in images]
        return self({k: torch.stack([r[k] for r in rows]) for k in FEATURES})


class Rows(Dataset):
    def __init__(self, ds, idx, seed=42):
        self.ds, self.idx, self.seed, self.prep = ds, idx, seed, Prepare()
        self.c = column(ds, "image"), column(ds, "label_a", "label_1"), column(ds, "label_b", "label_2")

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        row = self.ds[j]
        x = self.prep(row[self.c[0]], row_quality(j, self.seed))
        return {**x, "y": int(row[self.c[1]]), "g": str(row[self.c[2]]), "idx": j}


def extract_split(branches, ds, idx, path, batch=8, workers=0, seed=42):
    out = {k: [] for k in FEATURES + ("y", "g", "idx")}
    for n, b in enumerate(DataLoader(Rows(ds, idx, seed), batch_size=batch, num_workers=workers)):
        for k, v in branches(b).items():
            out[k].append(v.half().cpu().numpy())
        out["y"].append(b["y"].numpy())
        out["g"].append(np.array(b["g"]))
        out["idx"].append(b["idx"].numpy())
        if n % 20 == 0:
            print(f"  {Path(path).name}: {(n + 1) * batch}/{len(idx)}", flush=True)
    data = {k: np.concatenate(v) for k, v in out.items()}
    for k in FEATURES:
        if not np.isfinite(data[k]).all():
            raise RuntimeError(f"non-finite values in {k} features")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mst-ckpt", required=True)
    ap.add_argument("--dct-ckpt", required=True)
    ap.add_argument("--data", default=DATASET)
    ap.add_argument("--out", default="fusion_out")
    ap.add_argument("--n-train", type=int, default=2000, help="images PER CLASS; defaults equal Branch 2's sample")
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    from datasets import load_dataset
    device = "cuda" if torch.cuda.is_available() else "cpu"
    branches = FrozenBranches(a.mst_ckpt, a.dct_ckpt, device)
    for split, (ds, idx) in make_splits(load_dataset(a.data), a.n_train, a.n_val, a.n_test, a.seed).items():
        d = extract_split(branches, ds, idx, Path(a.out) / f"features_{split}.npz", a.batch, a.workers, a.seed)
        print(split, {k: d[k].shape for k in FEATURES})


if __name__ == "__main__":
    main()
