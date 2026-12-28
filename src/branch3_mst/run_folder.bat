@echo off
set CHECKPOINT=checkpoints\mst_gridfix_final_frozen_encoder.pth
set TSTAR=thresholds\gridfix_tstar_calibration.json

if "%~1"=="" (
  echo Usage: run_folder.bat path\to\image_folder
  exit /b 1
)

python infer.py --input "%~1" --checkpoint "%CHECKPOINT%" --threshold-json "%TSTAR%" --device auto --batch-size 1 --recursive --output-dir outputs\folder
