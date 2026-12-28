# Multi-branch AI-generated image detector

BE project, Khwopa College of Engineering. Three branches look at the same image and a fusion model gives one verdict.

| Part | Folder | Git branch | Output per image |
|---|---|---|---|
| 1. Semantic (CLIP ViT-L/14, frozen) | `src/branch1_clip` | `branch-1-semantic-clip` | 768-d embedding -> 512-d query |
| 2. Boundary (SAM 2 encoder, frozen) | `src/branch2_sam` | `branch-2-boundary-sam2` | 96 features x 512 |
| 3a. Spectral (Masked Spectral Transformer) | `src/branch3_mst` | `branch-3-spectral-mst` | patch scales 8, 16, 32 -> 3 vectors |
| 3b. Spectral (block DCT) | `src/branch3_dct` | `branch-3-spectral-dct` | 512-d token |
| Fusion | `src/fusion` | `fusion` | real / AI score |

`main` holds everything merged. Each part keeps its author's commit history.

## Install and test

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126    # or .../whl/cpu
pip install -r requirements.txt
python -m pytest -q                                   # no internet, GPU or checkpoints needed
cd src/branch3_dct && python -m unittest test_dct     # the DCT branch's own 43 tests
```

## Run the full system

Two trained checkpoints are needed. They are **not** in the repository: the MST one
(`mst_gridfix_final_frozen_encoder.pth`) and the DCT one (`best.pt` from `src/branch3_dct/train.py`).

```bash
# 1. run every frozen encoder once on the same dataset rows (GPU recommended)
python -m src.fusion.extract --mst-ckpt <mst.pth> --dct-ckpt <dct best.pt>
# 2. do the MST scales carry different information?
python -m src.fusion.scales
# 3. train and compare all fusion variants: 5 seeds + leave-one-generator-out
python -m src.fusion.train
# 4. try it on a photo
python -m src.fusion.predict photo.jpg --fusion fusion_out/fusion_recommended.pt --mst-ckpt <..> --dct-ckpt <..>
```

`clip_only` in step 3 is the bar to beat. If fusion does not beat it on **unseen generators**, the extra branches
are not earning their place.

## Status

Tested here: all parts import together, use the same rows and the same shared preprocessing, train, save, reload and
predict. **Not tested: accuracy.** The encoders in the tests are untrained and the images are noise. No accuracy
number for the fused system exists until steps 1 to 3 are run with the real checkpoints.

See [`docs/FUSION.md`](docs/FUSION.md) for the design and what the merge changed, and
[`docs/RED_FLAGS.md`](docs/RED_FLAGS.md) for what to fix before publishing results.
