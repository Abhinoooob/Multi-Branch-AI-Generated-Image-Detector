"""Save WHICH dataset rows Branch 2 used, so other branches can align their features with the tokens.

    python -m src.branch2_sam.indices --short-side 384     (same --short-side/--crop/--n-* as the run)

Writes <out>/final_ss<short_side>_c<crop>/branch2_indices.npz with, per split (train/val/test):
    <split>_idx        row number in the OFFICIAL Hugging Face split (same order as branch2_tokens.npz)
    <split>_label_a    0 = real, 1 = AI-generated
    <split>_label_b    0 = real, 1-5 = generator
    <split>_caption    the caption (a real image and its five AI versions share one)
Sampling is re-created with the same seed and checked against the cached labels.
"""
import argparse
import sys

import numpy as np

from .config import DATASET
from .data import column, make_splits
from .features import find_features, protocol_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="sam_out")
    ap.add_argument("--short-side", type=int, default=384)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--data", default=DATASET, help="same value as used for run.py")
    ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    from datasets import load_dataset
    sp = make_splits(load_dataset(a.data), a.n_train, a.n_val, a.n_test, a.seed)
    out = {}
    for split, (ds, idx) in sp.items():
        idx = np.array(idx)
        ya = np.array(ds[column(ds, "label_a", "label_1")])[idx]
        yb = np.array([str(v) for v in ds[column(ds, "label_b", "label_2")]])[idx]
        try:
            cached, _ = find_features(a.out, split, a.crop, a.short_side, seed=a.seed, n=len(idx))
        except FileNotFoundError as e:
            sys.exit(f"{e}\n(Check --n-train/--n-val/--n-test, --crop and --short-side.)")
        assert (cached["y"] == ya).all() and (cached["g"] == yb).all(), f"{split}: labels do not match the cache"
        out[f"{split}_idx"], out[f"{split}_label_a"], out[f"{split}_label_b"] = idx, ya, yb
        if "caption" in [c.lower() for c in ds.column_names]:
            out[f"{split}_caption"] = np.array(ds.select(idx.tolist())[column(ds, "caption")])
        print(f"{split}: {len(idx)} rows, labels match the cached features")
    path = protocol_dir(a.out, a.short_side, a.crop) / "branch2_indices.npz"
    np.savez(path, **out)
    print("saved", path)


if __name__ == "__main__":
    main()
