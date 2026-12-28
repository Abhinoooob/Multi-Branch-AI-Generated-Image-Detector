# Branch 1: semantic token (CLIP)

Frozen CLIP ViT-L/14 image encoder, then a trainable 768 -> 1024 -> 512 projection. Run from this folder:

```bash
python clip_branch.py --cache-all                      # writes data/clip_embeddings/clip_{train,validation,test}.npz
python train_from_cache.py --train-cache data/clip_embeddings/clip_train.npz \
    --val-cache data/clip_embeddings/clip_validation.npz --tag balanced_aug
python train_from_cache.py ... --holdout-generator 5   # unseen-generator test
```

`data_pipeline.py` and `spectral_preprocessing.py` are the early COCO/spectrum loaders. **The spectral loader does
not match the trained MST** (it uses log(1+|F|), a centre crop and dataset-level statistics). Use
`src/branch3_mst/gridfix/preprocessing.py` for anything that touches the MST checkpoint.

Known issue: `--cache-all` balances the classes by adding strongly augmented copies of **real** images only
(solarise, equalise, colour jitter...). Use `--no-balance` with `--balance-method sampler` until this is fixed,
otherwise "strongly augmented" predicts "real".
