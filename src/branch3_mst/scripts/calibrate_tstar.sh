#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

CHECKPOINT="${CHECKPOINT:-checkpoints/mst_gridfix_final_frozen_encoder.pth}"
REAL_CAL_DIR="${1:-calibration/real}"
AI_CAL_DIR="${2:-calibration/ai}"

python calibrate_tstar.py \
  --real-dir "$REAL_CAL_DIR" \
  --ai-dir "$AI_CAL_DIR" \
  --checkpoint "$CHECKPOINT" \
  --device auto \
  --batch-size "${BATCH_SIZE:-1}" \
  --recursive \
  --output thresholds/gridfix_tstar_calibration.json
