# Branch 2 → fusion interface

This is what Branch 2 hands to the fusion model. Items marked **OPEN** need a team decision.

## Files (per preprocessing protocol, in `sam_out/final_ss384_c384/`)

| File | Content |
|---|---|
| `branch2_tokens.npz` | `{train,val,test}_tokens` (N, 96, 512) **float16**; `{split}_y` (0 real, 1 AI); `{split}_g` (source, strings "0"–"5") |
| `branch2_indices.npz` | `{split}_idx` row in the **official Hugging Face split**; `{split}_label_a`, `{split}_label_b`, `{split}_caption` |
| `branch2_token_projection.pt` | checkpoint for `BoundaryTokenGenerator.from_checkpoint` (head weights + preprocessing settings) |
| `branch2_vectors.npz` | one 512-d vector per image for `rgb` / `residual` (analysis only, not for fusion) |

Row `i` of `branch2_tokens.npz[split]` is dataset row `branch2_indices.npz[split_idx][i]`. Both are sorted by row index.

## Token layout (96 tokens × 512)

* Tokens 0–47: **RGB** input; tokens 48–95: **residual** input (Laplacian high-pass).
* Inside each half: 3 SAM 2 FPN levels (256², 128², 64² feature maps) × 16 cells (4×4 grid, row-major) → `level*16 + cell`.
* Before projection each token is `[mean | std]` of the 256 FPN channels over that cell (512 numbers).
* The saved tokens are the output of `LayerNorm → Linear(512,512) + learned position → LayerNorm`.

## Labels and splits

* `label_a`: 0 = real, 1 = AI-generated. `label_b`: 0 = real, 1–5 = generator (names not verified here; check the dataset card).
* Rows come from the official Defactify splits (train 42,000 / validation 9,000 / test 45,000); Branch 2 uses a random
  sample (seed 42) of 2,000 + 2,000 train, 500 + 500 validation, 1,000 + 1,000 test, **balanced** real/AI.
  Real images and their AI versions share a caption, so pairs can be rebuilt from `*_caption`.

## Preprocessing contract

Short side resized to 384 (bicubic, **no upsampling into SAM's canvas** – zero padding), JPEG re-encode with quality
drawn from 75–95 for both classes, centre crop 384×384. If fusion trains on other images, use the same steps
(`src.branch2_sam.data.preprocess`) or `BoundaryTokenGenerator.from_pil`.

## Using the tokens in cross-attention

```python
import torch, torch.nn as nn
attn = nn.MultiheadAttention(512, 8, batch_first=True)
clip_q = clip_token.unsqueeze(1)                  # (B, 1, 512) Query from Branch 1
kv = branch2_tokens.float()                       # (B, 96, 512); concatenate with Branch 3 tokens on dim 1
fused, _ = attn(clip_q, kv, kv)
```

## Open decisions

1. **OPEN – token count.** 96 tokens (rgb + residual) or 48 (the better single input)? Results show "both" is best or tied.
2. **OPEN – projection.** The saved projection was trained with a temporary classifier. Either freeze it, or train a
   new one jointly inside the fusion model on the cached `feat_*.npz` features (N, 48, 512 per input; fp16).
3. **OPEN – shared sample.** All three branches must use the same dataset rows, split and resize rule. Branch 1 and 3 need
   to select the rows in `branch2_indices.npz` from their own caches (check that their row order is the HF order).
4. **OPEN – class balance.** Branch 2 samples 1 : 1; Branch 1 reports on the natural 1 : 5. Decide what the fusion test set is.
5. tokens from `from_pil` match the cache up to fp16 rounding and JPEG quality (fixed 85 instead of random 75–95).
