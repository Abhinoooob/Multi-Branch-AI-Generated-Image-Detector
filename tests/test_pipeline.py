"""Smoke tests: the whole Branch 2 pipeline on fake data and a randomly initialised SAM 2 (no internet).

They check that every stage runs and that shapes/files match docs/INTERFACE.md, not that scores are good.
Run:  python -m pytest -q
"""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from src.branch2_sam import data, encoder, evaluate, features, figures, indices, run, tokens, visualize
from src.branch2_sam.head import Head

CFG = ["--short-side", "128", "--crop", "128"]


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    return str(tmp_path_factory.mktemp("sam_out"))


@pytest.fixture(scope="module")
def ran(out):
    """One small extraction + training run, shared by the tests below."""
    run.main(["--n-train", "6", "--n-val", "4", "--n-test", "4", "--batch", "4", "--workers", "0",
              "--epochs", "3", "--out", out, "--perturb", "blur"] + CFG)
    return out


# ---- data ----
def test_pick_is_balanced_and_sorted(offline):
    ds = offline["train"]
    idx = data.pick(ds, 5, 42)
    y = np.array(ds["Label_A"])[idx]
    assert idx == sorted(idx) and (y == 0).sum() == 5 and (y == 1).sum() == 5


def test_fixed_crop_never_resizes_and_pads_small_images():
    big = Image.fromarray(np.arange(300 * 400 * 3, dtype=np.uint32).astype(np.uint8).reshape(300, 400, 3))
    assert data.fixed_crop(big, 128).shape == (3, 128, 128)
    small = Image.new("RGB", (60, 50), (255, 0, 0))
    assert data.fixed_crop(small, 128).shape == (3, 128, 128)


def test_preprocess_and_perturb_shapes():
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8))
    assert data.preprocess(img, 128, 128, 85).shape == (3, 128, 128)
    for name in ("jpeg50", "blur", "resize"):
        assert data.perturb(img, name).size == img.size


def test_make_splits_use_official_splits(offline):
    sp = data.make_splits(offline, 4, 3, 3, 42)
    assert set(sp) == {"train", "val", "test"}
    assert sp["train"][0] is offline["train"] and sp["val"][0] is offline["validation"]


# ---- encoder ----
def test_encoder_token_shape():
    enc = encoder.load_encoder(torch.device("cpu"), random_init=True)
    x = torch.rand(1, 3, 128, 128)
    for mode in ("rgb", "residual"):
        assert encoder.sam_input(x, mode).shape == (1, 3, 1024, 1024)
    assert encoder.pooled(enc, encoder.sam_input(x, "rgb"), 128).shape == (1, 48, 512)


# ---- full run ----
def test_run_writes_results_and_cache(ran):
    res = json.loads(next(__import__("pathlib").Path(ran).glob("results_*.json")).read_text())
    for variant in ("rgb", "residual", "both"):
        assert {"acc", "bal_acc", "f1", "auroc"} <= set(res[variant]["clean"])
        assert "blur" in res[variant]
    d, _ = features.find_features(ran, "test", 128, 128)
    assert d["rgb"].shape == (8, 48, 512) and d["residual"].dtype == np.float16
    assert set(d) >= {"y", "g", "wh"}


def test_evaluate_writes_tokens_and_checkpoint(ran):
    evaluate.main(["--out", ran, "--seeds", "1"] + CFG)
    d = features.protocol_dir(ran, 128, 128)
    tok = np.load(d / "branch2_tokens.npz")
    assert tok["test_tokens"].shape == (8, 96, 512) and tok["test_tokens"].dtype == np.float16
    assert (d / "final_tables.md").read_text().startswith("### Main result")
    assert torch.load(d / "branch2_token_projection.pt")["n_tokens"] == 96


def test_indices_match_tokens(ran):
    evaluate.main(["--out", ran, "--seeds", "1"] + CFG)
    indices.main(["--out", ran, "--n-train", "6", "--n-val", "4", "--n-test", "4"] + CFG)
    d = features.protocol_dir(ran, 128, 128)
    idx, tok = np.load(d / "branch2_indices.npz"), np.load(d / "branch2_tokens.npz")
    for s in ("train", "val", "test"):
        assert len(idx[f"{s}_idx"]) == len(tok[f"{s}_tokens"])
        assert (idx[f"{s}_label_a"] == tok[f"{s}_y"]).all()


def test_token_generator_from_checkpoint(ran, offline):
    evaluate.main(["--out", ran, "--seeds", "1"] + CFG)
    ck = features.protocol_dir(ran, 128, 128) / "branch2_token_projection.pt"
    gen = tokens.BoundaryTokenGenerator.from_checkpoint(ck, "cpu", random_init=True)
    assert gen(torch.rand(2, 3, 128, 128)).shape == (2, 96, 512)
    assert gen.from_pil([offline["test"][0]["Image"]]).shape == (1, 96, 512)
    assert isinstance(gen.head, Head)


def test_figures_and_visualize_run(ran):
    figures.main(["--out", ran] + CFG)
    visualize.main(["--out", ran, "--points", "3", "--random-init"] + CFG)
    figs = __import__("pathlib").Path(ran) / "figures" / "ss128_c128"
    for name in ("roc", "confusion", "by_source", "examples", "segmentation", "feature_pca"):
        assert (figs / f"{name}.png").exists(), name
    assert (features.protocol_dir(ran, 128, 128) / "branch2_vectors.npz").exists()
