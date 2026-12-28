"""Branch 3 (MST) checks with random weights; no checkpoint needed."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.branch3_mst.gridfix.config import GridFixConfig  # noqa: E402
from src.branch3_mst.gridfix.model import MaskedSpectralTransformer  # noqa: E402
from src.branch3_mst.gridfix.preprocessing import SpectrumPreprocessor  # noqa: E402


@pytest.mark.parametrize("script", ["infer.py", "evaluate_known_class.py", "calibrate_tstar.py"])
def test_scripts_start(script):
    r = subprocess.run([sys.executable, script, "--help"], cwd=ROOT / "src/branch3_mst", capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_spectrum_is_standardised_and_ignores_uniform_brightness():
    g = torch.rand(1, 64, 64)
    img = Image.fromarray((g[0].numpy() * 200 + 20).astype("uint8")).convert("RGB")
    s = SpectrumPreprocessor()(img)
    assert s.shape == (1, 256, 256) and abs(float(s.mean())) < 1e-4 and abs(float(s.std()) - 1) < 1e-3


def test_scores_shape():
    m = MaskedSpectralTransformer(GridFixConfig(encoder_layers=1, decoder_layers=1)).eval()
    srs, per_scale, delta = m.compute_scores(torch.randn(2, 1, 256, 256))
    assert srs.shape == (2,) and per_scale.shape == (2, 3) and delta.shape == (2, 1, 256, 256)
    w = torch.tensor([0.2, 0.3, 0.5])
    assert torch.allclose((per_scale * w).sum(1), srs, atol=1e-5)
