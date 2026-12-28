# MST GridFix v2 — Local PC Inference

This package is a modular `.py` conversion of the project notebook for **inference on your own images**.

It preserves the trained GridFix v2 architecture and inference rule:

- Spectrum size: `256 x 256`
- Patch scales: `8, 16, 32`
- SRS weights: `0.2, 0.3, 0.5`
- Score direction: **lower SRS = more AI-like**
- Decision: **AI-generated if `SRS <= T*`; Real if `SRS > T*`**

## 1. Files

```text
gridfix_local_inference/
├── gridfix/
│   ├── config.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── checkpoint.py
│   ├── predictor.py
│   └── io_utils.py
├── infer.py
├── evaluate_known_class.py
├── calibrate_tstar.py
├── requirements.txt
├── scripts/
│   ├── setup.sh
│   ├── run_single.sh
│   ├── run_folder.sh
│   ├── test_real_100.sh
│   ├── test_ai_100.sh
│   └── calibrate_tstar.sh
├── checkpoints/
├── thresholds/
├── input_images/
└── outputs/
```

## 2. Put your checkpoint in the project

Copy:

```text
mst_gridfix_final_frozen_encoder.pth
```

to:

```text
checkpoints/mst_gridfix_final_frozen_encoder.pth
```

## 3. Put your calibrated T* in the project

After proper calibration, copy:

```text
gridfix_tstar_calibration.json
```

to:

```text
thresholds/gridfix_tstar_calibration.json
```

Do **not** use the included `example_tstar.json` as your final project threshold. It contains the older `0.407331` value only as a format example.

You may also pass a numeric T* directly:

```bash
python infer.py \
  --input my_image.jpg \
  --checkpoint checkpoints/mst_gridfix_final_frozen_encoder.pth \
  --threshold 0.407331
```

## 4. Install

Python 3.10+ is recommended.

### Linux / WSL / macOS / Windows Git Bash

```bash
bash scripts/setup.sh
```

Activate:

```bash
source .venv/bin/activate
```

On Windows Git Bash:

```bash
source .venv/Scripts/activate
```

If you already have a PyTorch environment, you can instead run:

```bash
pip install -r requirements.txt
```

For an NVIDIA GPU, install the PyTorch build appropriate for your CUDA setup if your existing `torch` installation is CPU-only.

## 5. Inference on ONE of your own images

```bash
python infer.py \
  --input "my_images/test.jpg" \
  --checkpoint "checkpoints/mst_gridfix_final_frozen_encoder.pth" \
  --threshold-json "thresholds/gridfix_tstar_calibration.json" \
  --device auto
```

or:

```bash
bash scripts/run_single.sh "my_images/test.jpg"
```

Windows Command Prompt:

```bat
run_single.bat "my_images\test.jpg"
```

Example terminal result:

```text
test.jpg | SRS=0.401234 | T*=0.407100 | AI-generated | margin=-0.005866
```

The `margin` is **not a probability**. It is simply:

```text
SRS - T*
```

Negative = AI side of the threshold.
Positive = Real side of the threshold.

## 6. Inference on a folder of your own images

```bash
python infer.py \
  --input "my_images" \
  --checkpoint "checkpoints/mst_gridfix_final_frozen_encoder.pth" \
  --threshold-json "thresholds/gridfix_tstar_calibration.json" \
  --device auto \
  --batch-size 1 \
  --recursive \
  --output-dir outputs/my_images
```

or:

```bash
bash scripts/run_folder.sh "my_images"
```

Results are saved as:

```text
outputs/my_images/gridfix_predictions.csv
outputs/my_images/gridfix_predictions.json
```

## 7. Test exactly 100 known Real images separately

Put your known Real images in a folder and run:

```bash
python evaluate_known_class.py \
  --input "my_real_images" \
  --true-class real \
  --checkpoint checkpoints/mst_gridfix_final_frozen_encoder.pth \
  --threshold-json thresholds/gridfix_tstar_calibration.json \
  --limit 100
```

or:

```bash
bash scripts/test_real_100.sh "my_real_images"
```

This reports:

- correctly predicted Real
- incorrectly predicted AI
- Real-only accuracy / specificity
- false-positive rate

## 8. Test exactly 100 known AI images separately

```bash
python evaluate_known_class.py \
  --input "my_ai_images" \
  --true-class ai \
  --checkpoint checkpoints/mst_gridfix_final_frozen_encoder.pth \
  --threshold-json thresholds/gridfix_tstar_calibration.json \
  --limit 100
```

or:

```bash
bash scripts/test_ai_100.sh "my_ai_images"
```

This reports:

- correctly predicted AI
- incorrectly predicted Real
- AI-only accuracy / sensitivity
- false-negative rate

## 9. Optional: calibrate a new T* locally

Use **separate calibration folders** that you will not later count as test images:

```text
calibration/
├── real/
└── ai/
```

Then:

```bash
python calibrate_tstar.py \
  --real-dir calibration/real \
  --ai-dir calibration/ai \
  --checkpoint checkpoints/mst_gridfix_final_frozen_encoder.pth \
  --device auto \
  --output thresholds/gridfix_tstar_calibration.json
```

or:

```bash
bash scripts/calibrate_tstar.sh calibration/real calibration/ai
```

The threshold is selected by maximum balanced accuracy / Youden J.

**Both Real and AI calibration images are required to determine T*.**
After calibration, freeze T* and use different images for evaluation/inference.

## 10. Run without T*

You can still calculate GridFix SRS on your own image without assigning a class:

```bash
python infer.py \
  --input my_image.jpg \
  --checkpoint checkpoints/mst_gridfix_final_frozen_encoder.pth
```

The program will output the SRS score and leave `prediction` empty.

## CPU vs GPU

The model is a relatively large Transformer and reconstructs three scales for every image.

- NVIDIA CUDA GPU: strongly preferred.
- CPU: supported, but inference can be slow.
- Start with `--batch-size 1`.
- Increase batch size only if you have enough GPU memory.

## Important interpretation

The current GridFix scalar detector is an experimental spectral detector. Its output should be reported as the GridFix model's classification under the calibrated threshold, not as an absolute guarantee that an image is AI-generated or real.
