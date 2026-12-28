#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "[SETUP] Project: $PROJECT_DIR"
echo "[SETUP] Python:  $PYTHON_BIN"

"$PYTHON_BIN" -m venv .venv

if [[ -f ".venv/Scripts/activate" ]]; then
  # Git Bash on Windows
  source ".venv/Scripts/activate"
else
  # Linux / WSL / macOS
  source ".venv/bin/activate"
fi

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo
echo "[DONE] Environment created."
echo "Activate it before inference:"
echo "  Linux/WSL/macOS: source .venv/bin/activate"
echo "  Windows Git Bash: source .venv/Scripts/activate"
