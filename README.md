<<<<<<< HEAD
# Branch 2 — SAM 2 boundary tokens

Branch 2 of the **Multi-Branch AI-Generated Image Detector** (BE project, Khwopa College of Engineering, TU).
It turns an image into a sequence of 512-d tokens built from a **frozen SAM 2 image encoder**, to be used as
Key/Value in the fusion layer (the CLIP semantic token is the Query).

```
image ─► resize short side to 384 ─► JPEG re-encode (q 75–95, both classes) ─► centre crop 384²
      ─► input "rgb"      : ImageNet-normalised pixels ─┐
      ─► input "residual" : Laplacian high-pass, standardised ─┤─► frozen SAM 2 (Hiera-tiny + FPN)
                                                              │      3 FPN levels × 4×4 cells × [mean | std]
                                                              ▼
                              48 features of 512-d per input ─► LayerNorm → Linear(512,512) + position → LayerNorm
                              "both" = rgb ‖ residual            ─► 96 tokens × 512   (Branch 2 output)
```

**What this branch is not:** it is not a standalone detector and it does not produce segmentation masks —
only SAM 2's *image encoder* is used (no prompts, no mask decoder). A small classifier on top exists only so the
branch can be measured on its own. `visualize.py` draws SAM 2 masks purely as a report illustration.

## Results at a glance (Defactify, 2,000 test images, balanced real/AI)

| Protocol | Input | Balanced acc | AUROC |
|---|---|---|---|
| Resized (short side 384), 5 seeds | RGB / residual / both | 0.845 / 0.880 / 0.851 | 0.967 / 0.964 / 0.967 |
| Unseen generator (leave-one-out, mean of 5) | RGB / residual / both | – | 0.898 / 0.895 / **0.905** |
| Untrained SAM 2 control (1 seed) | RGB / residual / both | 0.772 / 0.796 / 0.792 | 0.848 / 0.877 / 0.894 |

Read [`docs/RESULTS.md`](docs/RESULTS.md) before quoting any number. The main caveats:
* Defactify only, one sampled split, 2,000 test images (about ±1 point of noise).
* Image **size alone predicts the label with AUROC 0.994** in Defactify, because each generator saves a fixed
  size. Every result here uses the same-scale protocol, and the native-pixel ablation shows why it is needed
  (two generators fall *below* chance when held out).
* Robustness to blur and down/up-resizing is weak (AUROC ≈ 0.83); JPEG is fine.
* The residual input is **not** shown to be better than plain RGB.

## Quick start

```bash
git clone https://github.com/Abhinoooob/ai-image-detection-SAM.git
cd ai-image-detection-SAM

python -m venv .venv
.venv\Scripts\activate                # Windows   (Linux/macOS: source .venv/bin/activate)

# PyTorch first. GPU (CUDA 12.6) or CPU-only; pick the matching line (or use the selector at pytorch.org):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m pytest -q                   # ~4 min on CPU; no internet or GPU needed (fake data, random SAM 2)
```

Windows: if `import torch` fails with `WinError 126`, install the
[Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart. The first
`import torch` can take several minutes.

The dataset (~6 GB) and the SAM 2 weights (~150 MB) download automatically from Hugging Face on first use
(`C:\Users\<you>\.cache\huggingface`; set `HF_HOME` to move it).

### Reproduce the results

```bash
# 1) main protocol: all images resized to the same short side   (~10 min on an RTX 4060 laptop)
python -m src.branch2_sam.run --short-side 384 --workers 2
# 2) ablation: native pixels, no resizing
python -m src.branch2_sam.run --short-side 0 --crop 256 --workers 2
# 3) control: untrained SAM 2
python -m src.branch2_sam.run --short-side 384 --random-init --workers 2
# 4) robustness: JPEG 50 / blur / halve-and-restore (re-uses cached training features)
python -m src.branch2_sam.run --short-side 384 --perturb jpeg50 blur resize --workers 2
# 5) final tables (5 seeds, leave-one-generator-out) + fusion tokens
python -m src.branch2_sam.evaluate --short-side 384
python -m src.branch2_sam.evaluate --short-side 0 --crop 256
# 6) which rows were used (needed to line up with other branches) + figures
python -m src.branch2_sam.indices  --short-side 384
python -m src.branch2_sam.figures  --short-side 384
python -m src.branch2_sam.visualize --short-side 384
```
`scripts/run_all.ps1` (Windows) and `scripts/run_all.sh` run the same sequence. Quick trial:
`python -m src.branch2_sam.run --short-side 384 --n-train 200 --n-val 100 --n-test 100 --workers 0`.
On **Kaggle**: turn Internet on, `!pip install -q "transformers==5.27.1" datasets`, then run the same commands
from the repo folder.

Outputs (folder `sam_out/`, git-ignored): `results_*.json` per run, `feat_*.npz` feature cache,
`final_ss<short>_c<crop>/` (tables, tokens, indices, checkpoint), `figures/ss<short>_c<crop>/`.
Copy the small JSON/markdown results you want to keep into `results/`.

## Using the tokens

Fusion teammates: read [`docs/INTERFACE.md`](docs/INTERFACE.md) (shapes, order, alignment, open decisions). In code:

```python
import numpy as np
tok = np.load("sam_out/final_ss384_c384/branch2_tokens.npz")
tok["test_tokens"].shape      # (2000, 96, 512) float16, LayerNorm-ed
idx = np.load("sam_out/final_ss384_c384/branch2_indices.npz")["test_idx"]   # row in the official HF split

# or end to end from images:
from PIL import Image
from src.branch2_sam.tokens import BoundaryTokenGenerator
gen = BoundaryTokenGenerator.from_checkpoint("sam_out/final_ss384_c384/branch2_token_projection.pt")
tokens = gen.from_pil([Image.open("photo.jpg")])          # (1, 96, 512)
```

## Repository layout

```
src/branch2_sam/
  config.py     dataset / model ids, input modes          encoder.py   frozen SAM 2, residual input, pooling
  data.py       splits, preprocessing, perturbations      features.py  extraction + on-disk cache
  head.py       projection + temporary classifier, metrics tokens.py    BoundaryTokenGenerator (image → tokens)
  run.py        one experiment (extract → train → test)   evaluate.py  5 seeds, leave-one-generator-out, token export
  indices.py    dataset rows used                         figures.py / visualize.py   report figures, segmentation
tests/          smoke tests on fake data (no internet)
docs/           INTERFACE.md (fusion contract), RESULTS.md (all numbers + caveats)
scripts/        run_all.ps1 / run_all.sh
```

## Design decisions (and why)

| Decision | Reason |
|---|---|
| Resize every image to the same short side (384), never upsample into SAM's 1024 canvas (zero-pad instead) | Defactify generators each save a fixed size; image size alone gives AUROC 0.994. Resizing destroys fine forensic traces, so native pixels are kept as an ablation. |
| Re-encode **both** classes as JPEG (q 75–95) | Avoids learning file format/quality as a shortcut. |
| Sample equal real and AI images from the **official** splits | Defactify is 1 real : 5 AI. Compare AUROC / balanced accuracy, not accuracy, against 1 : 5 results (e.g. Branch 1). |
| Frozen SAM 2, features cached once | Hiera-tiny is the only thing that needs a GPU; training the head takes seconds. |
| Pool FPN features to 4×4 cells with mean **and** std | Fusion needs a *sequence*; a single vector would make cross-attention meaningless. |
| Two inputs: `rgb` and Laplacian `residual` | The report's design is a high-pass residual; RGB is the comparison baseline. |

## Status and what is left

Done: frozen SAM 2 encoder, both inputs, feature cache, standalone evaluation, robustness, untrained control,
unseen-generator test, token + index export, tests.

Not done (the report mentions them): DWT / SRM residuals; LoRA / adapters on SAM 2 (only worth trying if the
frozen results turn out too weak); training-time augmentation (blur / resize / JPEG) to fix the robustness
drop; other datasets (GenImage, Chameleon, RRBench); the cross-attention fusion itself, which needs the same
image rows from all three branches.

## For teammates

* Fork or branch from `feature/sam-boundary-branch`; keep SAM 2 code under `src/branch2_sam/`.
* Run `python -m pytest -q` before every pull request.
* Do not commit `.pt` / `.npz` / `sam_out/` (git-ignored). Small result JSON / markdown go in `results/`.
* Changing preprocessing changes the cache key (`feat_*_c<crop>_..._ss<short>.npz`), so old caches stay valid.
* No licence has been chosen yet; add one before making the repo public.
=======
# ai-image-detection-SAM
>>>>>>> origin/feature/sam-boundary-branch
