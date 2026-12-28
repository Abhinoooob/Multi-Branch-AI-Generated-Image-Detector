"""Do the MST scales 8 / 16 / 32 carry different information? Run this before choosing the spectral tokens.

    python -m src.fusion.scales --features fusion_out

Prints a linear-probe AUROC per scale and for all scales together, and the linear CKA similarity between scales
(1.0 = same representation). If CKA is near 1 and "all" does not beat the best single scale, three tokens add nothing.
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .train import load


def cka(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return float(np.linalg.norm(a.T @ b) ** 2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))


def analyse(tr, te):
    def views(d):
        m = d["mst"].astype(np.float64)
        dct = d["dct"].astype(np.float64)
        return {"mst8": m[:, 0], "mst16": m[:, 1], "mst32": m[:, 2], "mst all": m.reshape(len(m), -1), "dct": dct,
                "dct + mst all": np.concatenate([dct, m.reshape(len(m), -1)], 1)}
    vtr, vte, out = views(tr), views(te), {"probe_auroc": {}, "cka": {}}
    for k in vtr:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)).fit(vtr[k], tr["y"])
        out["probe_auroc"][k] = float(roc_auc_score(te["y"], clf.decision_function(vte[k])))
    for a, b in combinations(("mst8", "mst16", "mst32", "dct"), 2):
        out["cka"][f"{a} vs {b}"] = cka(vte[a], vte[b])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="fusion_out")
    a = ap.parse_args(argv)
    r = analyse(*(load(Path(a.features) / f"features_{s}.npz") for s in ("train", "test")))
    for title, d in r.items():
        print(title)
        for k, v in d.items():
            print(f"  {k:<16}{v:.3f}")
    return r


if __name__ == "__main__":
    main()
