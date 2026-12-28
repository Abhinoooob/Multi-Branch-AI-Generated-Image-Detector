"""Do the three branches fit together? Untrained encoders and noise images: this tests wiring, not accuracy."""
import numpy as np
import pytest
import torch
from PIL import Image

from src.branch2_sam import data as sam_data
from src.fusion import extract, scales, train
from src.fusion.model import PROPOSED, RECOMMENDED, FusionModel
from src.fusion.predict import verdict
from src.fusion.train import VARIANTS


def fake(n, seed=0):
    r = np.random.default_rng(seed)
    y = np.tile([0, 1], n // 2)
    return {"clip": r.normal(size=(n, 768)), "sam": r.normal(size=(n, 96, 512)), "mst": r.normal(size=(n, 3, 1024)),
            "dct": r.normal(size=(n, 512)), "y": y, "g": np.where(y == 0, "0", r.choice(["1", "2"], n)), "idx": np.arange(n)}


@pytest.fixture(scope="module")
def branches():
    torch.manual_seed(0)
    return extract.FrozenBranches(random_init=True)


@pytest.mark.parametrize("name", list(VARIANTS))
def test_every_variant_trains_every_parameter(name):
    f = train.tensors(fake(4))
    model = FusionModel(VARIANTS[name])
    logit, info = model.eval()(f, details=True)  # eval: attention dropout would break the sum-to-one check
    assert logit.shape == (4,)
    for k, w in info.items():
        if k.startswith("attention"):
            assert torch.allclose(w.sum(-1), torch.ones(4), atol=1e-4)
    logit.square().sum().backward()
    dead = [k for k, p in model.named_parameters() if p.grad is None]
    assert not dead, dead


def test_token_counts_match_the_design():
    f = train.tensors(fake(2))
    shapes = {n: {k: tuple(v.shape) for k, v in FusionModel(c).tokens(f).items()}
              for n, c in (("p", PROPOSED), ("r", RECOMMENDED))}
    assert shapes["p"] == {"boundary": (2, 1, 512), "spectral": (2, 1, 512)}
    assert shapes["r"] == {"boundary": (2, 6, 512), "spectral": (2, 4, 512)}


def test_shared_recipe_equals_branch2_recipe():
    """So tokens made here match the ones Branch 2 already cached."""
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 500, 3), dtype=np.uint8))
    a = sam_data.preprocess(img, 384, 384, 80)
    b = sam_data.preprocess(extract.canonical(img, 80), 0, 384, None)
    assert torch.equal(a, b)


def test_images_to_verdict(branches, offline, tmp_path):
    """Dataset rows -> four aligned feature sets -> trained fusion -> checkpoint -> verdict on a PIL image."""
    before = {n: next(m.parameters()).clone() for n, m in (("clip", branches.clip), ("sam", branches.sam),
                                                         ("mst", branches.mst), ("dct", branches.dct))}
    splits = sam_data.make_splits(offline, 6, 3, 3, 42)
    d = {}
    for s, (ds, idx) in splits.items():
        extract.extract_split(branches, ds, idx, tmp_path / f"features_{s}.npz", batch=4)
        d[s] = train.load(tmp_path / f"features_{s}.npz")
        labels = np.array(ds["Label_A"])[idx]
        assert (d[s]["idx"] == idx).all() and (d[s]["y"] == labels).all()
    assert d["train"]["clip"].shape == (12, 768) and d["train"]["mst"].shape == (12, 3, 1024)

    # features of a row do not depend on its batch neighbours, and from_pil reproduces the cache
    ds, idx = splits["test"]
    alone = branches.from_pil([ds[idx[0]]["Image"]], extract.row_quality(idx[0]))
    for k, v in alone.items():
        assert torch.allclose(v[0], torch.from_numpy(d["test"][k][0]).float(), atol=5e-2, rtol=5e-2), k

    model, thr = train.fit(RECOMMENDED, d["train"], d["val"], epochs=2)
    train.save(tmp_path / "fusion.pt", model, thr)
    loaded, thr2 = train.load_model(tmp_path / "fusion.pt")
    f = train.tensors(d["test"])
    assert thr == thr2 and np.allclose(train.predict(model, f), train.predict(loaded, f))
    r = verdict(branches, loaded, thr2, [ds[idx[0]]["Image"]])[0]
    assert r["prediction"] in ("Real", "AI-generated") and set(r["spectral_attention"]) == {"dct", "mst8", "mst16", "mst32"}
    for n, m in (("clip", branches.clip), ("sam", branches.sam), ("mst", branches.mst), ("dct", branches.dct)):
        assert torch.equal(before[n], next(m.parameters())), f"{n} encoder changed"


def test_training_cli_and_scale_check(tmp_path):
    for i, s in enumerate(("train", "val", "test")):
        d = fake(40, i)
        d["clip"][d["y"] == 1, :50] += 1.0
        np.savez(tmp_path / f"features_{s}.npz", **d)
    out = train.main(["--features", str(tmp_path), "--variants", "clip_only", "recommended", "--seeds", "1", "--epochs", "3"])
    assert set(out["recommended"]["unseen"]) == {"1", "2"} and (tmp_path / "fusion_recommended.pt").exists()
    r = scales.main(["--features", str(tmp_path)])
    assert set(r["probe_auroc"]) >= {"mst8", "mst16", "mst32", "mst all"}


def test_misaligned_cache_is_refused(tmp_path):
    d = fake(10)
    d["dct"] = d["dct"][:9]
    np.savez(tmp_path / "x.npz", **d)
    with pytest.raises(ValueError, match="different row counts"):
        train.load(tmp_path / "x.npz")
