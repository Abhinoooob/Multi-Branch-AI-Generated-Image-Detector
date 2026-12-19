"""Report figures from cached features: ROC, confusion matrices, correct-by-generator, examples.

    python -m src.branch2_sam.figures --short-side 384

Writes PNGs to <out>/figures/ss<short_side>_c<crop>/ .
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score, roc_curve

from .config import DATASET, VARIANTS
from .data import column, fixed_crop
from .encoder import sam_input
from .features import find_features
from .head import inputs, predict, train


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="sam_out")
    ap.add_argument("--short-side", type=int, default=384)
    ap.add_argument("--crop", type=int, default=384)
    a = ap.parse_args(argv)
    try:
        tr, va, te = (find_features(a.out, s, a.crop, a.short_side)[0] for s in ("train", "val", "test"))
    except FileNotFoundError as e:
        sys.exit(str(e))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args = SimpleNamespace(seed=42, epochs=60)
    figs = Path(a.out) / "figures" / f"ss{a.short_side}_c{a.crop}"
    figs.mkdir(parents=True, exist_ok=True)

    fig_roc, ax_roc = plt.subplots(figsize=(5, 5))
    fig_cm, ax_cm = plt.subplots(1, 3, figsize=(11, 3.5))
    recall = {}
    for ax, variant in zip(ax_cm, VARIANTS):
        head, thr = train(tr, va, variant, args, device)
        p = predict(head, inputs(te, variant), device)
        pred = (p >= thr).astype(int)
        fpr, tpr, _ = roc_curve(te["y"], p)
        ax_roc.plot(fpr, tpr, label=f"{variant} (AUROC {roc_auc_score(te['y'], p):.3f})")
        ConfusionMatrixDisplay.from_predictions(te["y"], pred, display_labels=["Real", "AI"],
                                                ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(variant)
        recall[variant] = [(pred == te["y"])[te["g"] == g].mean() for g in np.unique(te["g"])]
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC, test set")
    ax_roc.legend(loc="lower right")

    sources = np.unique(te["g"])
    fig_src, ax_src = plt.subplots(figsize=(8, 4))
    x = np.arange(len(sources))
    for i, (variant, r) in enumerate(recall.items()):
        ax_src.bar(x + (i - 1) * 0.27, r, 0.27, label=variant)
    ax_src.set_xticks(x, ["Real" if g == "0" else f"Generator {g}" for g in sources])
    ax_src.set(ylim=(0, 1), ylabel="Fraction correct", title="Correct by source")
    ax_src.legend(loc="lower right")

    # what the network sees: one crop per source, and its high-pass residual
    from datasets import load_dataset
    ds = load_dataset(DATASET, split="validation")
    g_all = np.array([str(v) for v in ds[column(ds, "label_b", "label_2")]])
    names = np.unique(g_all)
    fig_ex, axes = plt.subplots(2, len(names), figsize=(2.3 * len(names), 5))
    for col, g in enumerate(names):
        img = ds[int(np.flatnonzero(g_all == g)[0])][column(ds, "image")].convert("RGB")
        if a.short_side:
            f = a.short_side / min(img.size)
            img = img.resize((round(img.width * f), round(img.height * f)), 3)
        crop = fixed_crop(img, a.crop)
        res = sam_input(crop[None], "residual")[0, :, :a.crop, :a.crop].abs().mean(0)
        axes[0, col].imshow(crop.permute(1, 2, 0).numpy())
        axes[1, col].imshow(res.numpy(), cmap="gray", vmax=float(np.quantile(res.numpy(), 0.98)))
        axes[0, col].set_title("Real" if g == "0" else f"Generator {g}")
        axes[0, col].axis("off")
        axes[1, col].axis("off")

    for name, fig in [("roc", fig_roc), ("confusion", fig_cm), ("by_source", fig_src), ("examples", fig_ex)]:
        fig.tight_layout()
        fig.savefig(figs / f"{name}.png", dpi=200)
        print("saved", figs / f"{name}.png")


if __name__ == "__main__":
    main()
