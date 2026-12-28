"""Real / AI verdict for your own images.

    python -m src.fusion.predict photo.jpg --fusion fusion_out/fusion_recommended.pt --mst-ckpt <..> --dct-ckpt <..>
"""
import argparse
import json

import torch
from PIL import Image

from .extract import FrozenBranches
from .model import SPECTRAL_NAMES
from .train import load_model


@torch.no_grad()
def verdict(branches, model, thr, images):
    logits, info = model(branches.from_pil(images), details=True)
    out = []
    for i, p in enumerate(logits.sigmoid().tolist()):
        r = {"prediction": "AI-generated" if p >= thr else "Real", "score": round(p, 4), "threshold": round(thr, 4)}
        r.update({k: round(float(v[i]), 3) for k, v in info.items() if k.startswith("gate")})
        if "attention_spectral" in info:
            names = SPECTRAL_NAMES[model.cfg.spectral]
            r["spectral_attention"] = {n: round(float(w), 3) for n, w in zip(names, info["attention_spectral"][i])}
        out.append(r)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--fusion", required=True)
    ap.add_argument("--mst-ckpt", required=True)
    ap.add_argument("--dct-ckpt", required=True)
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, thr = load_model(a.fusion, device)
    for path, r in zip(a.images, verdict(FrozenBranches(a.mst_ckpt, a.dct_ckpt, device), model, thr,
                                         [Image.open(p) for p in a.images])):
        print(path, json.dumps(r))


if __name__ == "__main__":
    main()
