# Branch 3b: spectral token (block DCT)

256 px native crop -> 8x8 DCT blocks -> lowest and highest 25% by frequency richness -> small CNN -> 512-d token.
Run from this folder:

```bash
python prepare_data.py --root <artifact-dataset> --out data --max-per-group 1500 --holdout-folders stylegan3,glide
python train.py --train-dir data/train --val-dir data/val --output-dir outputs/dct_run --amp
python evaluate.py --checkpoint outputs/dct_run/best.pt --data-dir data/test
python -m unittest test_dct
```
