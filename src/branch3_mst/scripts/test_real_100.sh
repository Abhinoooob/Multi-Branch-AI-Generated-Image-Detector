#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

CHECKPOINT="${CHECKPOINT:-checkpoints/mst_gridfix_final_frozen_encoder.pth}"
TSTAR_JSON="${TSTAR_JSON:-thresholds/gridfix_tstar_calibration.json}"
REAL_DIR="${1:-input_images/real}"

python evaluate_known_class.py \
  --input "$REAL_DIR" \
  --true-class real \
  --checkpoint "$CHECKPOINT" \
  --threshold-json "$TSTAR_JSON" \
  --device auto \
  --batch-size "${BATCH_SIZE:-1}" \
  --limit 100 \
  --output-dir outputs/real_100
