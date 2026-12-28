#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

CHECKPOINT="${CHECKPOINT:-checkpoints/mst_gridfix_final_frozen_encoder.pth}"
TSTAR_JSON="${TSTAR_JSON:-thresholds/gridfix_tstar_calibration.json}"
IMAGE="${1:-input_images/example.jpg}"

python infer.py \
  --input "$IMAGE" \
  --checkpoint "$CHECKPOINT" \
  --threshold-json "$TSTAR_JSON" \
  --device auto \
  --batch-size 1 \
  --output-dir outputs/single
