"""Extract SAM 2 features, train a small head per input type, and report test metrics.

    python -m src.branch2_sam.run --short-side 384                # main protocol
    python -m src.branch2_sam.run --short-side 0 --crop 256       # native pixels (ablation)
    python -m src.branch2_sam.run --short-side 384 --random-init  # control: untrained SAM 2
    python -m src.branch2_sam.run --short-side 384 --perturb jpeg50 blur resize
    python -m src.branch2_sam.run --n-train 200 --n-val 100 --n-test 100   # quick trial

Results go to <out>/results_*.json; features are cached in <out>/feat_*.npz.
"""
import argparse
import json
from pathlib import Path

import torch

from .config import DATASET, VARIANTS
from .data import make_splits
from .features import extract
from .head import score, size_only_auroc, train


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATASET,
                    help="Hugging Face dataset id, or a local folder/parquet path (default: Defactify)")
    ap.add_argument("--n-train", type=int, default=2000, help="images PER CLASS")
    ap.add_argument("--n-val", type=int, default=500)
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--short-side", type=int, default=0,
                    help="resize every image's short side to this before cropping (0 = native pixels). "
                         "Use 384 for the main protocol.")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="sam_out")
    ap.add_argument("--perturb", nargs="*", default=[], choices=["jpeg50", "blur", "resize"])
    ap.add_argument("--random-init", action="store_true", help="control: untrained SAM 2")
    ap.add_argument("--no-jpeg-align", dest="jpeg_align", action="store_false",
                    help="ablation: keep the original file encoding")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    from datasets import load_dataset
    Path(args.out).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    dsd = load_dataset(args.data)
    print(dsd)

    sp = make_splits(dsd, args.n_train, args.n_val, args.n_test, args.seed)
    state = {}
    tr = extract("train", *sp["train"], args, device, state)
    va = extract("val", *sp["val"], args, device, state)
    te = extract("test", *sp["test"], args, device, state)
    noisy = {n: extract("test", *sp["test"], args, device, state, n) for n in args.perturb}

    results = {"args": vars(args), "size_only_auroc": size_only_auroc(tr, te)}
    print("\nShortcut check, AUROC from image size alone:", results["size_only_auroc"])
    for variant in VARIANTS:
        head, thr = train(tr, va, variant, args, device)
        res = {"clean": score(head, thr, te, variant, device), "threshold": thr}
        for n, d in noisy.items():
            res[n] = score(head, thr, d, variant, device)
        results[variant] = res
        torch.save({"state": head.state_dict(), "threshold": thr},
                   Path(args.out) / f"head_{variant}_ss{args.short_side}.pt")
        for name, r in res.items():
            if name != "threshold":
                print(f"{variant:9s} {name:7s} acc {r['acc']}  bal_acc {r['bal_acc']}  "
                      f"f1 {r['f1']}  auroc {r['auroc']}")
    tag = (f"j{int(args.jpeg_align)}_r{int(args.random_init)}_ss{args.short_side}"
           f"_c{args.crop}_n{args.n_train}")
    path = Path(args.out) / f"results_{tag}.json"
    path.write_text(json.dumps(results, indent=2))
    print("\nsaved", path)


if __name__ == "__main__":
    main()
