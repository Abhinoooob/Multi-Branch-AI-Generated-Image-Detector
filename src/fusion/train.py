"""Train and compare fusion variants on cached features.

    python -m src.fusion.train --features fusion_out                 # all variants, 5 seeds, leave-one-generator-out
    python -m src.fusion.train --features fusion_out --variants clip_only proposed recommended --seeds 3

The number to look at first is whether a fusion variant beats `clip_only`, especially on unseen generators.
Epoch and threshold are chosen on validation only. Writes <features>/fusion_results.{json,md} and one checkpoint
per variant (seed 42).
"""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .extract import FEATURES
from .model import CLIP_ONLY, PROPOSED, RECOMMENDED, FusionConfig, FusionModel

VARIANTS = {
    "clip_only": CLIP_ONLY,
    "proposed": PROPOSED,
    "proposed+residual": replace(PROPOSED, residual=True),
    "rec, 1 spectral token": replace(RECOMMENDED, spectral="single"),
    "rec, dct + mst": replace(RECOMMENDED, spectral="separate"),
    "recommended": RECOMMENDED,
    "rec, 96 boundary tokens": replace(RECOMMENDED, boundary="all"),
    "rec, no boundary": replace(RECOMMENDED, branches=("spectral",)),
    "rec, no spectral": replace(RECOMMENDED, branches=("boundary",)),
}


def load(path):
    d = dict(np.load(path, allow_pickle=False))
    n = {len(d[k]) for k in FEATURES + ("y", "g", "idx")}
    if len(n) != 1:
        raise ValueError(f"{path}: branches have different row counts {n}")
    return d


def tensors(d, device="cpu"):
    return {k: torch.from_numpy(d[k]).float().to(device) for k in FEATURES}


def sub(d, m):
    return {k: v[m] for k, v in d.items()}


@torch.no_grad()
def predict(model, f, batch=512):
    model.eval()
    n = len(f["clip"])
    return torch.cat([model({k: v[i:i + batch] for k, v in f.items()}).sigmoid() for i in range(0, n, batch)]).cpu().numpy()


def fit(cfg, tr, va, seed=42, epochs=40, patience=6, lr=3e-4, batch=128, device="cpu"):
    """Returns (model, threshold)."""
    torch.manual_seed(seed)
    model = FusionModel(cfg).to(device)
    ftr, fva = tensors(tr, device), tensors(va, device)
    y = torch.from_numpy(tr["y"]).float().to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(y == 0).sum() / (y == 1).sum())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    best, state, stale = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(y), device=device).split(batch):
            loss = loss_fn(model({k: v[b] for k, v in ftr.items()}), y[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        auc = roc_auc_score(va["y"], predict(model, fva))
        if auc > best:
            best, stale, state = auc, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(state)
    p = predict(model, fva)
    cuts = np.unique(np.quantile(p, np.linspace(0, 1, 501)))
    thr = float(max(cuts, key=lambda t: balanced_accuracy_score(va["y"], p >= t)))
    return model, thr


def score(model, thr, te, device="cpu"):
    p, y = predict(model, tensors(te, device)), te["y"]
    return {"auroc": float(roc_auc_score(y, p)), "bal_acc": float(balanced_accuracy_score(y, p >= thr)),
            "false_alarm_real": float((p[y == 0] >= thr).mean())}


def save(path, model, thr):
    torch.save({"config": asdict(model.cfg), "state": model.state_dict(), "threshold": thr}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=True)
    cfg = FusionConfig(**{**ck["config"], "branches": tuple(ck["config"]["branches"])})
    model = FusionModel(cfg).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck["threshold"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="fusion_out")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--no-logo", action="store_true", help="skip leave-one-generator-out")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(a.features)
    tr, va, te = (load(root / f"features_{s}.npz") for s in ("train", "val", "test"))
    gens = [g for g in np.unique(tr["g"]) if g != "0"]
    out = {}
    md = ["| Variant | Trainable params | AUROC | Balanced acc | Real flagged as AI | Unseen generator AUROC |",
          "|---|---|---|---|---|---|"]
    for name in a.variants:
        cfg, runs, logo = VARIANTS[name], [], {}
        for s in range(a.seeds):
            model, thr = fit(cfg, tr, va, 42 + s, a.epochs, device=device)
            runs.append(score(model, thr, te, device))
            if s == 0:
                save(root / f"fusion_{name.replace(' ', '_').replace(',', '')}.pt", model, thr)
        for g in [] if a.no_logo else gens:
            t = (te["g"] == "0") | (te["g"] == g)
            model, thr = fit(cfg, sub(tr, tr["g"] != g), sub(va, va["g"] != g), 42, a.epochs, device=device)
            logo[g] = score(model, thr, sub(te, t), device)
        mean = {k: (float(np.mean([r[k] for r in runs])), float(np.std([r[k] for r in runs]))) for k in runs[0]}
        unseen = float(np.mean([v["auroc"] for v in logo.values()])) if logo else float("nan")
        n = sum(p.numel() for p in FusionModel(cfg).parameters())
        out[name] = {"config": asdict(cfg), "params": n, "test": mean, "unseen": logo, "unseen_mean_auroc": unseen}
        md.append(f"| {name} | {n / 1e6:.2f}M | " + " | ".join(
            f"{mean[k][0]:.3f} ± {mean[k][1]:.3f}" for k in ("auroc", "bal_acc", "false_alarm_real")) + f" | {unseen:.3f} |")
        print(md[-1], flush=True)
    (root / "fusion_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (root / "fusion_results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    main()
