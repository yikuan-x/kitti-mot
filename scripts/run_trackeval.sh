#!/usr/bin/env bash
# Usage: bash scripts/run_trackeval.sh <training_minus_val|val|training> <tracker_name> [output_dir]
#   training_minus_val = dev, val = eval. Run scripts/prepare_trackeval.py first for your own tracker.
#   Optional output_dir (relative to the repo root unless absolute): TrackEval writes its summaries/details there
#   instead of next to the tracker data, e.g.  bash scripts/run_trackeval.sh training_minus_val gt_kf outputs/eval_gt_kf
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SPLIT="${1:?split}"; TRACKER="${2:?tracker name}"; OUT="${3:-}"
TE="$ROOT/data/trackeval"

if [[ -n "$OUT" ]]; then
  # explicit output folder: use the API wrapper (TrackEval's CLI mangles --OUTPUT_FOLDER into a list)
  exec python3 "$ROOT/scripts/run_trackeval_api.py" --split "$SPLIT" --tracker "$TRACKER" --output "$OUT"
fi

python3 "$ROOT/third_party/TrackEval/scripts/run_kitti.py" \
  --GT_FOLDER "$TE/gt/kitti/kitti_2d_box_train" \
  --TRACKERS_FOLDER "$TE/trackers/kitti/kitti_2d_box_train" \
  --SPLIT_TO_EVAL "$SPLIT" \
  --CLASSES_TO_EVAL car pedestrian \
  --TRACKERS_TO_EVAL "$TRACKER" \
  --METRICS HOTA CLEAR Identity \
  --USE_PARALLEL False \
  --PLOT_CURVES False
# Summaries: <output_dir or data/trackeval/trackers/kitti/kitti_2d_box_train>/<tracker>/{car,pedestrian}_summary.txt
