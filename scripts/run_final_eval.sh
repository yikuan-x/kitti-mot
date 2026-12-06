#!/usr/bin/env bash
# ONE-SHOT final evaluation on val with the frozen configs/final_eval.yaml (see outputs/final/FREEZE.txt).
# Run inside the dev container from the repo root:  bash scripts/dc.sh bash scripts/run_final_eval.sh
# Refuses to run twice (outputs/final_val must not exist). A re-run after a crash has to be disclosed in the report.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -e outputs/final_val ]] && { echo "outputs/final_val exists: the final eval was already run; refusing to overwrite"; exit 2; }
python3 tools/verify_freeze.py || { echo "frozen inputs changed; preserve the historical record and disclose any new evaluation"; exit 3; }
./build/mot_run --config configs/final_eval.yaml
python3 scripts/prepare_trackeval.py --tracker final_val --results outputs/final_val --split val
python3 scripts/run_trackeval_api.py --split val --tracker final_val --output outputs/final_val_eval
python3 tools/eval_detection.py --dets outputs/final_val/detections --split val --json outputs/final_val_eval/detection_ap.json
