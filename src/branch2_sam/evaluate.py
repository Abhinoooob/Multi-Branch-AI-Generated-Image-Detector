"""Final Branch 2 evaluation on cached features (no SAM 2 re-run, takes minutes).

    python -m src.branch2_sam.evaluate --short-side 384

Writes to <out>/final_ss<short_side>_c<crop>/ :
    final_tables.md, final_results.json   5-seed table + leave-one-generator-out table
    branch2_tokens.npz                    (N, 96, 512) tokens for the fusion model (train/val/test)
    branch2_token_projection.pt           the head that produced them (load with BoundaryTokenGenerator)
"""
import argparse
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

from .config import MODEL, VARIANTS
from .features import find_features, protocol_dir
from .head import inputs, score, train


def sub(d, m):
    return {k: v[m] for k, v in d.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="sam_out")
    ap.add_argument("--short-side", type=int, default=384)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        loaded = {s: find_features(a.out, s, a.crop, a.short_side) for s in ("train", "val", "test")}
    except FileNotFoundError as e:
        sys.exit(str(e))
    for s, (_, p) in loaded.items():
        print("using", p.name)
    tr, va, te = (loaded[s][0] for s in ("train", "val", "test"))
    out_dir = protocol_dir(a.out, a.short_side, a.crop)

    def run(tr_, va_, te_, variant, seed):
        ns = SimpleNamespace(seed=seed, epochs=60)
        head, thr = train(tr_, va_, variant, ns, device)
        return head, thr, score(head, thr, te_, variant, device)

    out, md = {"short_side": a.short_side, "crop": a.crop}, []

    # A) several seeds per input type
    rows = {}
    for v in VARIANTS:
        rs = [run(tr, va, te, v, 42 + s)[2] for s in range(a.seeds)]
        rows[v] = {m: [float(np.mean([r[m] for r in rs])), float(np.std([r[m] for r in rs]))]
                   for m in ("acc", "bal_acc", "f1", "auroc")}
    out["seeds"] = rows
    md += [f"### Main result ({a.seeds} seeds, test set, mean ± std)", "",
           "| Input | Balanced acc | F1 | AUROC |", "|---|---|---|---|"]
    for v, r in rows.items():
        md.append(f"| {v} | {r['bal_acc'][0]:.3f} ± {r['bal_acc'][1]:.3f} | "
                  f"{r['f1'][0]:.3f} ± {r['f1'][1]:.3f} | {r['auroc'][0]:.3f} ± {r['auroc'][1]:.3f} |")
    print("\n".join(md))

    # B) leave one generator out: train without it, test on it (+ the real test images)
    logo, n_before = {}, len(md)
    md += ["", "### Leave-one-generator-out (AUROC on the generator never seen in training)", "",
           "| Held-out generator | rgb | residual | both |", "|---|---|---|---|"]
    for g in [g for g in np.unique(tr["g"]) if g != "0"]:
        keep_tr, keep_va = tr["g"] != g, va["g"] != g
        t = (te["g"] == "0") | (te["g"] == g)
        if (len(np.unique(tr["y"][keep_tr])) < 2 or len(np.unique(va["y"][keep_va])) < 2
                or len(np.unique(te["y"][t])) < 2):
            continue
        logo[g] = {}
        for v in VARIANTS:
            r = run(sub(tr, keep_tr), sub(va, keep_va), sub(te, t), v, 42)[2]
            logo[g][v] = {"auroc": r["auroc"], "bal_acc": r["bal_acc"]}
        md.append(f"| generator {g} | " + " | ".join(f"{logo[g][v]['auroc']:.3f}" for v in VARIANTS) + " |")
    out["logo"] = logo
    if logo:
        md.append("| **mean** | " + " | ".join(
            f"**{np.mean([logo[g][v]['auroc'] for g in logo]):.3f}**" for v in VARIANTS) + " |")
    print("\n".join(md[n_before:]))

    # C) tokens for fusion, from the "both" head (seed 42)
    head, _, _ = run(tr, va, te, "both", 42)
    head.eval()
    tok = {}
    with torch.no_grad():
        for name, d in (("train", tr), ("val", va), ("test", te)):
            x = inputs(d, "both")
            tok[f"{name}_tokens"] = torch.cat([head.tokens(b.to(device)).cpu() for b in x.split(256)]).half().numpy()
            tok[f"{name}_y"], tok[f"{name}_g"] = d["y"], d["g"]
    np.savez(out_dir / "branch2_tokens.npz", **tok)
    torch.save({"head": head.state_dict(), "variant": "both", "n_tokens": tok["test_tokens"].shape[1],
                "crop": a.crop, "short_side": a.short_side, "model_id": MODEL},
               out_dir / "branch2_token_projection.pt")
    print("tokens:", tok["test_tokens"].shape)

    (out_dir / "final_results.json").write_text(json.dumps(out, indent=2))
    (out_dir / "final_tables.md").write_text("\n".join(md))
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
