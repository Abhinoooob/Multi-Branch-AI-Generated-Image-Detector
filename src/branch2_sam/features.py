"""Feature extraction with an on-disk cache (SAM 2 is frozen, so it only ever runs once per setting)."""
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from .config import MODES
from .data import Crops
from .encoder import load_encoder, pooled, sam_input


def cache_name(tag, n, noise, crop, jpeg_align, random_init, seed, short_side):
    return (f"{tag}_{noise}_n{n}_c{crop}_j{int(jpeg_align)}_r{int(random_init)}"
            f"_s{seed}_ss{short_side}")


def protocol_dir(out, short_side, crop):
    """Folder for the outputs of one preprocessing protocol, e.g. sam_out/final_ss384_c384."""
    d = Path(out) / f"final_ss{short_side}_c{crop}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_features(out, tag, crop, short_side, jpeg_align=True, random_init=False, seed=42,
                  noise="clean", n=None):
    """Load a cached feature file (the largest one if several sizes exist). Returns (dict, path)."""
    pat = (f"feat_{tag}_{noise}_n{'*' if n is None else n}_c{crop}_j{int(jpeg_align)}"
           f"_r{int(random_init)}_s{seed}_ss{short_side}.npz")
    files = sorted(Path(out).glob(pat), key=lambda p: p.stat().st_size)
    if not files:
        raise FileNotFoundError(f"No {pat} in {out}. Run `python -m src.branch2_sam.run` with the "
                                f"same --short-side/--crop first.")
    return dict(np.load(files[-1])), files[-1]


def extract(tag, ds, idx, args, device, state, noise="clean"):
    """Run SAM 2 over the chosen rows for BOTH inputs (rgb, residual) and cache the pooled features.

    args needs: out, crop, short_side, jpeg_align, random_init, seed, batch, workers.
    Returns {"rgb": (N,48,512) fp16, "residual": (N,48,512) fp16, "y", "g", "wh"}.
    """
    key = cache_name(tag, len(idx), noise, args.crop, args.jpeg_align, args.random_init,
                     args.seed, args.short_side)
    path = Path(args.out) / f"feat_{key}.npz"
    if path.exists():
        print("cached:", path.name)
        return dict(np.load(path, allow_pickle=False))
    if "enc" not in state:
        state["enc"] = load_encoder(device, args.random_init, args.seed)
    feats = {m: [] for m in MODES}
    y, g, wh = [], [], []
    loader = DataLoader(Crops(ds, idx, noise, args.crop, args.short_side, args.jpeg_align, args.seed),
                        batch_size=args.batch, num_workers=args.workers)
    for n, (x, yy, gg, w, h) in enumerate(loader):
        x = x.to(device)
        for m in MODES:
            feats[m].append(pooled(state["enc"], sam_input(x, m), args.crop).half().cpu().numpy())
        y += yy.tolist()
        g += list(gg)
        wh += list(zip(w.tolist(), h.tolist()))
        if n % 20 == 0:
            print(f"  {key}: {len(y)}/{len(idx)}")
    data = {m: np.concatenate(v) for m, v in feats.items()}
    data.update(y=np.array(y), g=np.array(g), wh=np.array(wh))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    np.savez(path, **data)
    return data
