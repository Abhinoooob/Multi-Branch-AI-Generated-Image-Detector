#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

CHECKPOINT="${CHECKPOINT:-checkpoints/mst_gridfix_final_frozen_encoder.pth}"
TSTAR_JSON="${TSTAR_JSON:-thresholds/gridfix_tstar_calibration.json}"
AI_DIR="${1:-input_images/ai}"

python evaluate_known_class.py \
  --input "$AI_DIR" \
  --true-class ai \
  --checkpoint "$CHECKPOINT" \
  --threshold-json "$TSTAR_JSON" \
  --device auto \
  --batch-size "${BATCH_SIZE:-1}" \
  --limit 100 \
  --output-dir outputs/ai_100
