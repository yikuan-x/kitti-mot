#!/usr/bin/env bash
# ONE-SHOT evaluation of the pre-specified untuned baseline on val (configs/baseline_eval.yaml), run after the frozen final eval.
# Run inside the dev container from the repo root:  bash scripts/dc.sh bash scripts/run_baseline_eval.sh
# Refuses to run twice (outputs/baseline_val must not exist). A re-run after a crash has to be disclosed in the report.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -e outputs/baseline_val ]] && { echo "outputs/baseline_val exists: the baseline eval was already run; refusing to overwrite"; exit 2; }
./build/mot_run --config configs/baseline_eval.yaml
python3 scripts/prepare_trackeval.py --tracker baseline_val --results outputs/baseline_val --split val
python3 scripts/run_trackeval_api.py --split val --tracker baseline_val --output outputs/baseline_val_eval
python3 tools/eval_detection.py --dets outputs/baseline_val/detections --split val --json outputs/baseline_val_eval/detection_ap.json
