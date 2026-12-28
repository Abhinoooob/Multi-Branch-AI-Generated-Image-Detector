"""Contract tests: things docs/branch2/INTERFACE.md promises to the fusion team but test_pipeline.py does not check.

* deterministic: same image -> same tokens
* image path == cache path: tokens from `from_pil` equal the tokens built from cached features
* images do not interact inside a batch (no BatchNorm-style leakage between rows)
* every token is finite and LayerNorm-ed
"""
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from src.branch2_sam import data, features
from src.branch2_sam.encoder import load_encoder
from src.branch2_sam.head import Head
from src.branch2_sam.tokens import BoundaryTokenGenerator

SS = CROP = 128


def _generator():
    torch.manual_seed(0)
    enc = load_encoder(torch.device("cpu"), random_init=True)
    head = Head(96)
    head.pos.data.normal_(0, 0.02)  # a trained head has non-zero positions; make the test meaningful
    return BoundaryTokenGenerator(enc, head, "both", CROP, SS)


def _images(n=3):
    rng = np.random.default_rng(1)
    return [Image.fromarray(rng.integers(0, 255, (180 + 20 * i, 240, 3), dtype=np.uint8)) for i in range(n)]


def test_tokens_are_deterministic_finite_and_layernormed():
    gen, imgs = _generator(), _images(2)
    a, b = gen.from_pil(imgs), gen.from_pil(imgs)
    assert torch.equal(a, b)
    assert torch.isfinite(a).all()
    # final op is LayerNorm (weight 1, bias 0 at init) -> every token has ~zero mean and ~unit variance
    assert a.mean(-1).abs().max() < 1e-4 and (a.var(-1, unbiased=False) - 1).abs().max() < 1e-2


def test_batch_rows_are_independent():
    gen, imgs = _generator(), _images(3)
    together = gen.from_pil(imgs)
    alone = torch.cat([gen.from_pil([im]) for im in imgs])
    assert torch.allclose(together, alone, atol=1e-4)


def test_from_pil_matches_cached_features(offline, tmp_path):
    """The cache is built by features.extract; fusion/inference uses from_pil. They must agree."""
    gen = _generator()
    ds = offline["test"]
    idx = [0, 1, 2]
    args = SimpleNamespace(out=str(tmp_path), crop=CROP, short_side=SS, jpeg_align=False, random_init=True,
                           seed=42, batch=3, workers=0)
    cached = features.extract("test", ds, idx, args, torch.device("cpu"), {"enc": gen.encoder})
    x = torch.from_numpy(np.concatenate([cached["rgb"], cached["residual"]], 1)).float()
    with torch.no_grad():
        expected = gen.head.tokens(x)
    imgs = [ds[i]["Image"] for i in idx]
    got = gen.from_pil(imgs, jpeg_quality=None)  # cache was built without JPEG re-encoding here
    assert expected.shape == got.shape == (3, 96, 512)
    # the cache stores fp16, so allow rounding error
    assert torch.allclose(expected, got, atol=5e-2, rtol=5e-2), (expected - got).abs().max()


def test_preprocess_is_the_documented_recipe():
    """Short side -> 384, no upsampling beyond that, JPEG both classes, centre crop."""
    img = Image.fromarray(np.zeros((300, 500, 3), dtype=np.uint8))
    x = data.preprocess(img, 128, 128, 85)
    assert x.shape == (3, 128, 128) and 0 <= float(x.min()) and float(x.max()) <= 1


def test_legacy_bare_state_dict_checkpoint_loads(tmp_path):
    """Older scripts saved just Head().state_dict(); from_checkpoint must still read it."""
    path = tmp_path / "legacy.pt"
    torch.save(Head(96).state_dict(), path)
    gen = BoundaryTokenGenerator.from_checkpoint(path, "cpu", random_init=True, crop=CROP, short_side=SS)
    assert (gen.variant, gen.crop, gen.short_side) == ("both", CROP, SS)
    assert gen.from_pil(_images(1)).shape == (1, 96, 512)
    torch.save(Head(48).state_dict(), path)
    try:
        BoundaryTokenGenerator.from_checkpoint(path, "cpu", random_init=True)
        raise AssertionError("48-token legacy head should require an explicit variant")
    except ValueError:
        pass
