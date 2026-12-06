#!/usr/bin/env bash
# Local demo videos for one KITTI sequence (run INSIDE the dev/runtime container, after building ./build/mot_run).
#   bash scripts/demo.sh 0017 [engine] [new_output_dir]      refuses to overwrite existing output
# Produces two videos that never overwrite each other:
#   outputs/demo_<seq>/<seq>.mp4          detection mode : boxes + class + score (frozen Soft-NMS)
#   outputs/demo_<seq>/<seq>_track.mp4    tracker mode   : boxes + class + stable-colour track id
# Videos use the mp4v codec (OpenCV); they stay local (git ignores *.mp4).
set -euo pipefail
cd "$(dirname "$0")/.."
SEQ="${1:?usage: bash scripts/demo.sh <sequence, e.g. 0017> [engine]}"
ENGINE="${2:-models/yolox_s_fp16.engine}"
BIN="${MOT_RUN_BIN:-./build/mot_run}"
[[ "$SEQ" =~ ^[0-9]{4}$ ]] || { echo "sequence must contain four digits"; exit 2; }
[[ -x "$BIN" ]] || { echo "mot_run missing: cmake -S . -B build && cmake --build build -j"; exit 1; }
[[ -f "$ENGINE" ]] || { echo "engine not found: $ENGINE"; exit 1; }
OUT="${3:-outputs/demo_${SEQ}}"
[[ -e "$OUT" ]] && { echo "$OUT exists; choose a new output directory"; exit 2; }
mkdir -p "$OUT"

make_cfg() {  # $1 = mode (detections|tracks), $2 = output file
  local tracker=false
  [[ "$1" == tracks ]] && tracker=true
  cat > "$2" <<YAML
run_id: demo_${SEQ}_$1
output_dir: ${OUT}/run_$1
overwrite: false
data:
  seqmap: data/trackeval/gt/kitti/kitti_2d_box_train/evaluate_tracking.seqmap.training
  sequences: ["${SEQ}"]
detector:
  source: trt
  engine: ${ENGINE}
  score_thr: 0.3
  nms_thr: 0.45
  nms_method: soft          # the frozen final settings (configs/final_eval.yaml)
  soft_sigma: 0.3
  soft_score_thr: 0.3
tracker:
  enabled: ${tracker}
  min_hits: 3
  max_age: 15
  match_iou_threshold: 0.2
  process_noise_scale: 3.0
  measurement_noise_scale: 0.1
output:
  save_detections: true
video:
  enabled: true
  mode: $1
  sequences: ["${SEQ}"]
  dir: ${OUT}
  fps: 10
YAML
}
make_cfg detections "$OUT/config_detections.yaml"
make_cfg tracks "$OUT/config_tracks.yaml"
"$BIN" --config "$OUT/config_detections.yaml"
"$BIN" --config "$OUT/config_tracks.yaml"
ls -la "$OUT"/*.mp4
