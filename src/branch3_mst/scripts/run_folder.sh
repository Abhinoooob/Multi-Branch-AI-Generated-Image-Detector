#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

CHECKPOINT="${CHECKPOINT:-checkpoints/mst_gridfix_final_frozen_encoder.pth}"
TSTAR_JSON="${TSTAR_JSON:-thresholds/gridfix_tstar_calibration.json}"
IMAGE_DIR="${1:-input_images}"

python infer.py \
  --input "$IMAGE_DIR" \
  --checkpoint "$CHECKPOINT" \
  --threshold-json "$TSTAR_JSON" \
  --device auto \
  --batch-size "${BATCH_SIZE:-1}" \
  --recursive \
  --output-dir outputs/folder
