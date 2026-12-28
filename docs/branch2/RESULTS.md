# Branch 2 results (Defactify)

All numbers come from our runs on Kaggle (T4) and an RTX 4060 laptop; the main run (section 1, seed 42) gave identical
numbers on both. Test set: 1,000 real + 1,000 AI images drawn from the official test split (seed 42). Train: 2,000 + 2,000,
validation: 500 + 500. SAM 2 Hiera-tiny (`facebook/sam2.1-hiera-tiny`), frozen. Generators 1–5 are the dataset's
`Label_B` values; we did not verify which name belongs to which number.

## 1. Main protocol: all images resized to the same short side (384), 5 seeds

| Input | Balanced acc | F1 | AUROC |
|---|---|---|---|
| RGB | 0.845 ± 0.006 | 0.822 ± 0.008 | 0.967 ± 0.003 |
| Residual | 0.880 ± 0.007 | 0.871 ± 0.009 | 0.964 ± 0.002 |
| Both | 0.851 ± 0.017 | 0.831 ± 0.023 | 0.967 ± 0.004 |

AUROC is equal for all inputs, so the accuracy differences come from where the validation-chosen threshold lands.

## 2. Native pixels, 256 crop, no resizing (ablation), 5 seeds

| Input | Balanced acc | F1 | AUROC |
|---|---|---|---|
| RGB | 0.862 ± 0.005 | 0.850 ± 0.008 | 0.952 ± 0.003 |
| Residual | 0.853 ± 0.010 | 0.840 ± 0.015 | 0.952 ± 0.003 |
| Both | 0.881 ± 0.012 | 0.870 ± 0.015 | 0.969 ± 0.001 |

## 3. Unseen generator (train without it, test on it + real test images; AUROC)

| Held out | Resized: RGB / Residual / Both | Native: RGB / Residual / Both |
|---|---|---|
| Generator 1 | 0.947 / 0.919 / 0.951 | 0.872 / 0.873 / 0.923 |
| Generator 2 | 0.975 / 0.946 / 0.965 | 0.943 / 0.955 / 0.975 |
| Generator 3 | 0.870 / 0.856 / 0.888 | 0.896 / 0.906 / 0.934 |
| Generator 4 | 0.812 / 0.806 / 0.813 | **0.600 / 0.264 / 0.434** |
| Generator 5 | 0.885 / 0.947 / 0.909 | **0.601 / 0.236 / 0.466** |
| Mean | 0.898 / 0.895 / 0.905 | 0.782 / 0.647 / 0.746 |

AUROC below 0.5 means the held-out generator's images are rated *more real* than real photos. Generators 4 and 5 save
the smallest images (see below). A plausible explanation (not proven) is that on native pixels the model partly learns
"high-resolution texture = AI". The resized protocol avoids this, so it is the main one.

## 4. Controls (single run, seed 42)

| Run | Input | Accuracy (= balanced) | F1 | AUROC |
|---|---|---|---|---|
| Pretrained SAM 2, resized | RGB / Residual / Both | 0.856 / 0.880 / 0.874 | 0.836 / 0.872 / 0.861 | 0.969 / 0.961 / 0.969 |
| **Untrained SAM 2**, resized | RGB / Residual / Both | 0.772 / 0.796 / 0.792 | 0.761 / 0.802 / 0.764 | 0.848 / 0.877 / 0.894 |
| Pretrained, native pixels | RGB / Residual / Both | 0.866 / 0.857 / 0.876 | 0.854 / 0.846 / 0.865 | 0.956 / 0.955 / 0.968 |

Pretraining adds about 0.07–0.12 AUROC, but an *untrained* network already reaches 0.85–0.89: a large part of the
signal is low-level and easy to find in this dataset.

## 5. Robustness (resized protocol, head trained on clean images only)

| Input | Metric | Clean | JPEG 50 | Blur (σ=1) | Halve + restore |
|---|---|---|---|---|---|
| RGB | AUROC | 0.969 | 0.963 | 0.848 | 0.845 |
| RGB | Accuracy | 0.856 | 0.787 | 0.720 | 0.699 |
| Residual | AUROC | 0.961 | 0.969 | 0.766 | 0.742 |
| Residual | Accuracy | 0.880 | 0.855 | 0.675 | 0.664 |
| Both | AUROC | 0.969 | 0.967 | 0.832 | 0.827 |
| Both | Accuracy | 0.874 | 0.799 | 0.692 | 0.676 |

JPEG compression mostly shifts the threshold (AUROC stays high); blur and resizing really hurt, the residual input most.

## 6. Fraction correct per source (single run, "both", at the validation threshold)

| Source | Real | Gen 1 | Gen 2 | Gen 3 | Gen 4 | Gen 5 |
|---|---|---|---|---|---|---|
| Resized | 0.965 | 0.755 | 0.873 | 0.785 | 0.758 | 0.742 |
| Native | 0.959 | 0.628 | 0.751 | 0.724 | 1.000 | 0.849 |

## 7. The size shortcut in Defactify

A logistic regression on image width/height alone reaches **AUROC 0.994** on our test sample. In a 12-image sample of
the validation split every image was a JPEG and each generator had one fixed size: label 1 → 768 px, labels 2 and 3 →
1024 px, label 4 → 270 px, label 5 → 436 px (real images were not in that sample; COCO photos are typically about 640×480). Our models never
receive the size, but resizing factors, crop coverage and sharpness still differ by source. Treat the resized-protocol
numbers as an upper bound on "generation traces" and use the unseen-generator table as the main evidence.

## Limitations

* One dataset, one sampled split, 2,000 test images (≈ ±1 point). Robustness and control rows are single runs.
* Not tested on GenImage, Chameleon, RRBench or any social-media-processed data.
* Branch 2 alone (≈ 0.97 AUROC) is far below Branch 1 (≈ 99.5 % accuracy reported); its value can only be shown by the fusion experiment.
* The residual input gives no consistent benefit over RGB, so the "boundary / edge" motivation in the report is **not**
  demonstrated by these results.
