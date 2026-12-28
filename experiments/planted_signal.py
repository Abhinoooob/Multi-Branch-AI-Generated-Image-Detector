"""Can each fusion design USE evidence that sits in only one branch?

    python experiments/planted_signal.py --seeds 3

Features are pure noise except in one place, where the label is planted as a small shift along a random direction.
A design that cannot reach high AUROC here cannot use that branch in the real system either. This is a test of the
wiring on synthetic data. It says nothing about how much real evidence each branch holds.
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fusion.extract import mst_features  # noqa: E402
from src.fusion.model import PROPOSED, RECOMMENDED, FusionModel, SpectralTokens  # noqa: E402
from src.fusion.train import fit, score  # noqa: E402

DESIGNS = {
    "proposed": PROPOSED,
    "proposed + residual": replace(PROPOSED, residual=True),
    "all tokens in one attention": replace(RECOMMENDED, boundary="all", attention="joint"),
    "per-branch attention, 1 spectral token": replace(RECOMMENDED, boundary="all", spectral="single"),
    "per-branch attention, dct + mst": replace(RECOMMENDED, boundary="all", spectral="separate"),
    "per-branch attention, dct + 3 mst": replace(RECOMMENDED, boundary="all"),
    "recommended (6 boundary tokens)": RECOMMENDED,
    "recommended, 1 spectral token": replace(RECOMMENDED, spectral="single"),
}
PLACES = {"clip": 768, "sam_spread": 512, "sam_local": 512, "dct": 512, "mst32": 1024}


def make(n, place, direction, strength, rng):
    y = rng.permutation(np.tile([0, 1], n // 2))
    shapes = {"clip": (n, 768), "sam": (n, 96, 512), "mst": (n, 3, 1024), "dct": (n, 512)}
    d = {k: rng.standard_normal(s, dtype=np.float32) for k, s in shapes.items()}
    shift = (((y - 0.5) * strength)[:, None] * direction).astype(np.float32)
    if place == "mst32":
        d["mst"][:, 2] += shift
    elif place.startswith("sam"):  # the same total evidence, in all 96 region tokens or in only 6 of them
        k = 96 if place == "sam_spread" else 6
        d["sam"][:, :k] += shift[:, None] / np.sqrt(k)
    else:
        d[place] += shift
    return {**d, "y": y, "g": y.astype(str), "idx": np.arange(n)}


def planted(seeds, n, strength, places, designs):
    out = {}
    for place in places:
        for s in range(seeds):
            rng = np.random.default_rng(100 + s)
            u = rng.normal(size=PLACES[place])
            u /= np.linalg.norm(u)
            tr, va, te = (make(m, place, u, strength, rng) for m in (n, n // 4, n // 2))
            for name in designs:
                model, thr = fit(DESIGNS[name], tr, va, seed=s, epochs=25, patience=5)
                out.setdefault(name, {}).setdefault(place, []).append(score(model, thr, te)["auroc"])
                print(place, s, name, round(out[name][place][-1], 3), flush=True)
    return out


def cost():
    """Seconds per image for each MST scale, and the size of the three spectral-token options."""
    from src.branch3_mst.gridfix.config import GridFixConfig
    from src.branch3_mst.gridfix.model import MaskedSpectralTransformer
    m, x, r = MaskedSpectralTransformer(GridFixConfig()).eval(), torch.randn(2, 1, 256, 256), {}
    mst_features(m, x)  # warm-up
    for ps in (8, 16, 32):
        grid, t = 256 // ps, time.perf_counter()
        with torch.no_grad():
            for _ in range(5):
                m.encoder(m.patch_embeds[str(ps)](x, target_grid=(grid, grid)))
        r[f"mst{ps}_seconds_per_image"] = (time.perf_counter() - t) / 10
    dct, mst = torch.randn(256, 512), torch.randn(256, 3, 1024)
    for mode in ("single", "separate", "per_scale"):
        s = SpectralTokens(mode).eval()
        with torch.no_grad():
            s(dct, mst)
            t = time.perf_counter()
            for _ in range(20):
                s(dct, mst)
        r[f"tokens_{mode}"] = {"params": sum(p.numel() for p in s.parameters()),
                               "microseconds_per_image": (time.perf_counter() - t) / 20 / 256 * 1e6}
    r["encoder_params"] = sum(p.numel() for p in m.encoder.parameters())
    f = {"clip": torch.randn(64, 768), "sam": torch.randn(64, 96, 512), "mst": torch.randn(64, 3, 1024),
         "dct": torch.randn(64, 512)}
    with torch.no_grad():
        w = FusionModel(DESIGNS["all tokens in one attention"]).eval()(f, details=True)[1]["attention_joint"]
    r["spectral_share_of_joint_attention_untrained"] = float(w[:, 96:].sum(1).mean())
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--strength", type=float, default=4.0)
    ap.add_argument("--places", nargs="+", default=list(PLACES), choices=list(PLACES))
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS), choices=list(DESIGNS))
    ap.add_argument("--out", default="results/planted_signal.json")
    a = ap.parse_args()
    res = {"settings": vars(a), "cost": cost(), "auroc": planted(a.seeds, a.n, a.strength, a.places, a.designs)}
    Path(a.out).write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res["auroc"].items():
        print(f"{k:<42}", {p: f"{np.mean(x):.3f} ± {np.std(x):.3f}" for p, x in v.items()})
    print(json.dumps(res["cost"], indent=2))
