"""Branch 1 checks that need no internet and no CLIP weights."""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.branch1_clip import clip_branch as cb  # noqa: E402


def test_projection_gives_layernormed_512d_token():
    cfg = cb.CLIPBranchConfig()
    token = cb.build_projection_head_only(cfg).eval()(torch.randn(3, 768))
    assert token.shape == (3, 512)
    assert token.mean(-1).abs().max() < 1e-4


def test_preprocess_shape_for_odd_sizes_and_modes():
    for size, mode in (((270, 270), "RGB"), ((640, 480), "L"), ((100, 300), "RGBA")):
        assert cb.CLIPPreprocess()(Image.new(mode, size)).shape == (3, 224, 224)


def test_cached_dataset_roundtrip(tmp_path):
    p = tmp_path / "clip_train.npz"
    np.savez(p, embeddings=np.random.rand(5, 768), label_a=np.array([0, 1, 1, 1, 0]), label_b=np.array([0, 1, 2, 3, 0]))
    ds = cb.CachedSemanticDataset(p)
    assert len(ds) == 5 and ds[1]["clip_embedding"].shape == (768,) and int(ds[1]["label_a"]) == 1


def test_all_scripts_import():
    from src.branch1_clip import analyze_augmented_pairs, data_pipeline, spectral_preprocessing  # noqa: F401
    from src.branch1_clip import train_from_cache, verify_augmentation  # noqa: F401
    assert data_pipeline.PipelineConfig().project_root == Path(__file__).resolve().parents[1]
