#!/usr/bin/env bash
# Runs the full acceptance command list of the homework prompt (section 8.1) INSIDE the dev container and records
# every command's exit code + log under outputs/acceptance/<run-id>/.  Never overwrites earlier outputs: the GT run
# and its TrackEval tracker use run-id suffixed names.
#   bash scripts/dc.sh bash scripts/run_acceptance.sh [run-id]
set -uo pipefail
cd "$(dirname "$0")/.."
RID="${1:-acc_$(date +%Y%m%d_%H%M%S)}"
[[ "$RID" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "invalid run id: use letters, digits, '_' or '-'"; exit 2; }
BUILD_DIR="${MOT_BUILD_DIR:-build}"
BIN="${MOT_RUN_BIN:-./$BUILD_DIR/mot_run}"
OUT="outputs/acceptance/$RID"
[[ -e "$OUT" ]] && { echo "$OUT exists"; exit 2; }
mkdir -p "$OUT"
TABLE="$OUT/exit_codes.tsv"; printf 'step\texit\tseconds\tcommand\n' > "$TABLE"
n=0
step() {  # step <name> <command...>
  local name="$1"; shift; n=$((n+1)); local s=$SECONDS
  printf '%02d_%s' "$n" "$name" > "$OUT/.cur"
  "$@" > "$OUT/$(printf '%02d_%s' "$n" "$name").log" 2>&1
  local rc=$?
  printf '%s\t%s\t%s\t%s\n' "$(printf '%02d_%s' "$n" "$name")" "$rc" "$((SECONDS - s))" "$*" | tee -a "$TABLE"
  if [[ "$rc" -ne 0 ]]; then
    echo "Acceptance failed at $name (exit $rc); see $OUT" >&2
    exit "$rc"
  fi
}
{ date -Iseconds; nvidia-smi --query-gpu=name,driver_version,clocks.sm --format=csv; trtexec --help 2>&1 | head -1; cmake --version | head -1; g++ --version | head -1; } > "$OUT/environment.txt" 2>&1
step cmake_configure   cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
step cmake_build       cmake --build "$BUILD_DIR" -j 16
step ctest_all         ctest --test-dir "$BUILD_DIR" --output-on-failure --output-junit "$PWD/$OUT/ctest_all.xml"
step ctest_core        ctest --test-dir "$BUILD_DIR" -R 'IoU|Nms|Letterbox|Postprocess|Trt' --output-on-failure
step ctest_tracking    ctest --test-dir "$BUILD_DIR" -R 'Kalman|Hungarian|SortTracker' --output-on-failure
step consistency_py_cpp  python3 tools/check_consistency.py python-vs-cpp --run outputs/consistency_fp32 --json "$OUT/consistency_python_vs_cpp.json" --reference-dir "$OUT/python_reference"
step consistency_fp32_fp16 python3 tools/check_consistency.py fp32-vs-fp16 --fp32 outputs/consistency_fp32 --fp16 outputs/consistency_fp16 --json "$OUT/consistency_fp32_vs_fp16.json"
step gt_upper_bound    "$BIN" --config configs/gt_upper_bound.yaml --set output_dir=outputs/acceptance/$RID/gt_kf --set run_id=gt_kf_$RID
step gt_prepare        python3 scripts/prepare_trackeval.py --tracker gt_kf_$RID --results outputs/acceptance/$RID/gt_kf
step gt_trackeval      bash scripts/run_trackeval.sh training_minus_val gt_kf_$RID outputs/acceptance/$RID/eval_gt_kf
step demo_0017         env MOT_RUN_BIN="$BIN" bash scripts/demo.sh 0017 models/yolox_s_fp16.engine "$OUT/demo_0017"
step verify_baseline   python3 scripts/verify_baseline.py
step pytest            python3 -m pytest -q tests/python
echo "---- $TABLE"; cat "$TABLE"
