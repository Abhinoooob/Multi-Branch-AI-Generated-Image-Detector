"""Report illustrations (not part of the detector):
  A) SAM 2 segmentation: masks and mask boundaries for one image per source
  B) per-image 512-d feature vectors + a 2-D PCA plot

    python -m src.branch2_sam.visualize --short-side 384

Writes to <out>/figures/ss<short_side>_c<crop>/ (PNGs) and <out>/final_ss<short_side>_c<crop>/branch2_vectors.npz.
The detector itself never produces masks: it only uses SAM 2's image encoder.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

from .config import DATASET, MODEL, MODES
from .data import column
from .features import find_features, protocol_dir


def load_sam(device, random_init=False):
    from transformers import Sam2Config, Sam2ImageProcessor, Sam2Model, Sam2Processor
    if random_init:  # test mode: no weights download
        torch.manual_seed(0)
        return Sam2Model(Sam2Config()).eval().to(device), Sam2Processor(Sam2ImageProcessor())
    return Sam2Model.from_pretrained(MODEL).eval().to(device), Sam2Processor.from_pretrained(MODEL)


@torch.no_grad()
def segment(model, proc, img, grid, device, chunk=24):
    """Prompt SAM 2 with a regular grid of points, keep confident masks, paint big-to-small."""
    w, h = img.size
    ys, xs = np.meshgrid((np.arange(grid) + 0.5) / grid * h, (np.arange(grid) + 0.5) / grid * w, indexing="ij")
    pts = np.stack([xs.ravel(), ys.ravel()], 1)
    base = proc(images=img, input_points=[[[pts[0].tolist()]]], input_labels=[[[1]]], return_tensors="pt")
    emb = model.get_image_embeddings(base["pixel_values"].to(device))
    masks, scores = [], []
    for i in range(0, len(pts), chunk):
        p = pts[i:i + chunk]
        inp = proc(images=img, input_points=[[[q.tolist()] for q in p]],
                   input_labels=[[[1] for _ in p]], return_tensors="pt")
        out = model(image_embeddings=emb, input_points=inp["input_points"].to(device),
                    input_labels=inp["input_labels"].to(device), multimask_output=False)
        m = proc.post_process_masks(out.pred_masks.cpu(), inp["original_sizes"])[0]  # (P,1,H,W)
        masks.append(m[:, 0].numpy().astype(bool))
        scores.append(out.iou_scores.cpu().numpy().reshape(len(p)))
    masks, scores = np.concatenate(masks), np.concatenate(scores)
    keep = np.flatnonzero(scores > 0.8)
    order = keep[np.argsort(-masks[keep].reshape(len(keep), -1).sum(1))] if len(keep) else keep
    seg = -np.ones((h, w), int)
    for k, j in enumerate(order):  # small masks painted last, so they stay visible
        seg[masks[j]] = k
    return seg


def overlay(img, seg):
    rng = np.random.default_rng(1)
    col = rng.uniform(0.2, 1, (max(seg.max() + 1, 1), 3))
    rgb = np.asarray(img).astype(float) / 255
    mix = rgb.copy()
    m = seg >= 0
    mix[m] = 0.45 * rgb[m] + 0.55 * col[seg[m]]
    edge = np.zeros(seg.shape, bool)
    edge[:, 1:] |= seg[:, 1:] != seg[:, :-1]
    edge[1:, :] |= seg[1:, :] != seg[:-1, :]
    return mix, edge


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="sam_out")
    ap.add_argument("--short-side", type=int, default=384)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--points", type=int, default=12, help="point grid is points x points")
    ap.add_argument("--random-init", action="store_true", help="test mode, no weights download")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    figs = Path(a.out) / "figures" / f"ss{a.short_side}_c{a.crop}"
    figs.mkdir(parents=True, exist_ok=True)

    # A) segmentation
    from datasets import load_dataset
    ds = load_dataset(DATASET, split="validation")
    g_all = np.array([str(v) for v in ds[column(ds, "label_b", "label_2")]])
    names = np.unique(g_all)
    model, proc = load_sam(device, a.random_init)
    fig, ax = plt.subplots(3, len(names), figsize=(2.6 * len(names), 8))
    for c, g in enumerate(names):
        img = ds[int(np.flatnonzero(g_all == g)[0])][column(ds, "image")].convert("RGB")
        if a.short_side:
            f = a.short_side / min(img.size)
            img = img.resize((round(img.width * f), round(img.height * f)), 3)
        mix, edge = overlay(img, segment(model, proc, img, a.points, device))
        for r, im, cmap in ((0, np.asarray(img), None), (1, mix, None), (2, ~edge, "gray")):
            ax[r, c].imshow(im, cmap=cmap)
            ax[r, c].axis("off")
        ax[0, c].set_title("Real" if g == "0" else f"Generator {g}")
    for r, t in enumerate(("image", "SAM 2 masks", "mask boundaries")):
        ax[r, 0].text(-0.08, 0.5, t, transform=ax[r, 0].transAxes, rotation=90, va="center", ha="right")
    fig.tight_layout()
    fig.savefig(figs / "segmentation.png", dpi=200)
    print("saved", figs / "segmentation.png")
    del model

    # B) feature vectors: mean of the 48 tokens -> one 512-d vector per image and input type
    vec = {}
    for split in ("train", "val", "test"):
        try:
            d, _ = find_features(a.out, split, a.crop, a.short_side)
        except FileNotFoundError:
            print("no cached features for", split, "- run src.branch2_sam.run first")
            continue
        for m in MODES:
            vec[f"{split}_{m}"] = d[m].astype(np.float32).mean(1)
        vec[f"{split}_y"], vec[f"{split}_g"] = d["y"], d["g"]
    if "test_y" in vec:
        path = protocol_dir(a.out, a.short_side, a.crop) / "branch2_vectors.npz"
        np.savez(path, **vec)
        print("saved", path)
        fig2, axs = plt.subplots(1, 2, figsize=(11, 4.5))
        for axx, m in zip(axs, MODES):
            z = PCA(2, random_state=0).fit_transform(vec[f"test_{m}"])
            for g in np.unique(vec["test_g"]):
                s = vec["test_g"] == g
                axx.scatter(z[s, 0], z[s, 1], s=6, alpha=0.6, label="Real" if g == "0" else f"Gen {g}")
            axx.set_title(f"{m} features, test set (PCA)")
        axs[1].legend(markerscale=3, fontsize=8)
        fig2.tight_layout()
        fig2.savefig(figs / "feature_pca.png", dpi=200)
        print("saved", figs / "feature_pca.png")


if __name__ == "__main__":
    main()
