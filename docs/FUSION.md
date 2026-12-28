# Fusion design

## One spectral vector, or separate ones?

**Give DCT and each MST scale its own 512-d vector: four spectral tokens.** Keep the single merged vector as an
ablation. Reasons:

* **It costs almost nothing.** The MST encoder already runs once per scale. Four projections instead of one add
  0.79M parameters (2.90M against 2.11M) and about 20 microseconds per image on a CPU. The MST encoder has 37.8M
  parameters and takes about 1 second per image on the same CPU.
* **A merged vector hides weak evidence.** When only the DCT or only one MST scale holds the evidence, the merged
  vector is noisier. See the DCT and MST-32 columns below.
* **It is easier to explain.** Attention then shows how much DCT, MST-8, MST-16 and MST-32 counted for one image.

It only helps in practice if the scales carry **different** information. Check that first with
`python -m src.fusion.scales`. If the similarity between scales is near 1.0, use one MST vector.

The larger saving is elsewhere: patch size 8 takes about 77% of the MST encoder's time (1,024 tokens, against 256 and
64), and it was the weakest scale in the report (Cohen's d 0.65, against 0.74 and 0.76). Test a version without it.

## Can the fusion use each branch?

The features are random noise, and the label is hidden in one branch only. The table shows test AUROC (mean of 3 seeds). 0.50 is
guessing; about 0.99 means the branch is fully used. Full numbers: `results/planted_signal.json`.

| Design (boundary + spectral tokens) | CLIP | SAM 2, spread | SAM 2, local | DCT | MST-32 |
|---|---|---|---|---|---|
| **Proposed** (1 + 1 tokens, no residual) | 0.58 | 0.66 | 0.52 | 0.94 | 0.95 |
| Proposed + residual | 0.99 | 0.52 | 0.52 | 0.94 | 0.95 |
| 96 + 4 tokens, one attention | 0.99 | 0.76 | 0.53 | 0.98 | 0.98 |
| 96 + 1 tokens, attention per branch | 0.98 | 0.59 | 0.50 | 0.95 | 0.95 |
| 96 + 2 tokens, attention per branch | 0.99 | 0.63 | 0.49 | 0.99 | 0.96 |
| 96 + 4 tokens, attention per branch | 0.99 | 0.72 | 0.51 | 0.99 | 0.99 |
| 6 + 1 tokens, attention per branch | 0.98 | 0.92 | 0.53 | 0.95 | 0.95 |
| **Recommended** (6 + 4 tokens, attention per branch) | 0.99 | 0.99 | 0.54 | 0.99 | 0.99 |

1. **The proposed design barely uses CLIP (0.58).** CLIP is only the query. It decides how to weight the other tokens, but its
   own content never reaches the classifier. With one boundary and one spectral token, it can only shift weight between two
   vectors. Adding the CLIP token back after attention fixes this (0.99).
2. **96 SAM 2 tokens are used poorly (0.59 to 0.76).** Averaging them into 6 tokens first, one per input and feature level, gives
   0.99. In a single attention they also crowd out the spectral tokens, which start with only 4% of the attention.
3. **No design finds evidence in just 6 of the 96 regions (about 0.5).** This includes the recommended one. Expect
   the system to miss small edited areas. That needs a different training target, such as a region mask.

This is a wiring test on synthetic data. The recommended design was adjusted after seeing its first version fail the
SAM 2 column. Only the real features can show which design detects better: `python -m src.fusion.train`.

## What the merge changed

| Part | Change |
|---|---|
| CLIP | `requirements.txt` was UTF-16 with a GPU-only torch; now UTF-8. Project root path fixed for the new folder. |
| SAM 2 | `.gitignore` contained PowerShell text; results table encoding fixed; docs moved to `docs/branch2`. |
| MST | Folder `model/` renamed back to `gridfix/`. All three scripts imported `gridfix` and crashed. |
| DCT | Package file only; model code untouched. |
| Versions | CLIP pinned `transformers` 5.14.1 and SAM 2 5.27.1. The merged repository uses 5.27.1. |
| Removed | Nothing. `src/branch1_clip/spectral_preprocessing.py` does not match the trained MST; do not use it with the checkpoint. |

## Preprocessing

`src/fusion/extract.py` sends every image through Branch 2's recipe first: short side 384, JPEG quality 75-95 for both
classes, centre crop. Then each branch applies its own transform. The DCT branch was trained on native pixels, so retrain it on
images prepared this way before trusting its token.
