#!/usr/bin/env bash
# Full Branch 2 experiment sequence. Run from the repo root (venv active, or on Kaggle after pip install).
set -e
python -m src.branch2_sam.run --short-side 384 --workers 2
python -m src.branch2_sam.run --short-side 0 --crop 256 --workers 2
python -m src.branch2_sam.run --short-side 384 --random-init --workers 2
python -m src.branch2_sam.run --short-side 384 --perturb jpeg50 blur resize --workers 2
python -m src.branch2_sam.evaluate --short-side 384
python -m src.branch2_sam.evaluate --short-side 0 --crop 256
python -m src.branch2_sam.indices --short-side 384
python -m src.branch2_sam.figures --short-side 384
python -m src.branch2_sam.visualize --short-side 384
