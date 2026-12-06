#!/usr/bin/env bash
# Dev-only (training_minus_val) single-variable experiments, replayed from the saved FP16 candidate cache.
# Run inside the dev container from the repo root, after:  ./build/mot_run --config configs/dev_candidates_fp16.yaml
# Results (one JSON line per experiment): outputs/exp/results.jsonl ; per-experiment folders: outputs/exp/<name>/
#   bash scripts/run_dev_experiments.sh nms        # IoU / GIoU / DIoU / CIoU thresholds, greedy vs Gaussian Soft-NMS
#   bash scripts/run_dev_experiments.sh tracker    # KF vs EKF, Q/R, max_age, match_iou_threshold, min_hits, score threshold, two-stage
set -euo pipefail
cd "$(dirname "$0")/.."
# an experiment whose folder already exists is skipped (never overwritten, never silently re-run)
X() { local n="$2"; if [[ -d "outputs/exp/$n" ]]; then echo "skip $n (exists)"; else python3 tools/run_experiment.py "$@"; fi; }
group="${1:?nms|tracker}"

if [[ "$group" == nms ]]; then
  for t in 0.3 0.4 0.45 0.5 0.6 0.7; do X --name "nms_iou_$t" --set detector.nms_thr=$t; done
  for type in giou diou ciou; do
    # variant thresholds are tuned independently: do NOT assume the IoU optimum carries over
    for t in 0.3 0.4 0.45 0.5 0.6 0.7; do X --name "nms_${type}_$t" --set detector.nms_iou_type=$type --set detector.nms_thr=$t; done
  done
  for sigma in 0.3 0.5 1.0; do
    for st in 0.1 0.3; do X --name "soft_iou_s${sigma}_t$st" --set detector.nms_method=soft --set detector.soft_sigma=$sigma --set detector.soft_score_thr=$st; done
  done
fi

if [[ "$group" == tracker ]]; then
  X --name base
  X --name ekf_fromkf --set tracker.filter=ekf
  X --name ekf_pixel2 --set tracker.filter=ekf --set tracker.ekf_noise=pixel --set tracker.ekf_pixel_sigma=2.0
  X --name ekf_pixel8 --set tracker.filter=ekf --set tracker.ekf_noise=pixel --set tracker.ekf_pixel_sigma=8.0
  for q in 0.1 0.3 3.0 10.0; do X --name "q_$q" --set tracker.process_noise_scale=$q; done
  for r in 0.1 0.3 3.0 10.0; do X --name "r_$r" --set tracker.measurement_noise_scale=$r; done
  for a in 1 5 10 30 60; do X --name "maxage_$a" --set tracker.max_age=$a; done
  for m in 0.1 0.2 0.4 0.5; do X --name "iouthr_$m" --set tracker.match_iou_threshold=$m; done
  for h in 1 2 5; do X --name "minhits_$h" --set tracker.min_hits=$h; done
  for s in 0.2 0.4 0.5 0.6; do X --name "score_$s" --set detector.score_thr=$s; done
  X --name twostage --set detector.score_thr=0.1 --set tracker.second_stage.enabled=true
  X --name twostage_ekf --set detector.score_thr=0.1 --set tracker.second_stage.enabled=true --set tracker.filter=ekf
fi

if [[ "$group" == combo ]]; then
  # (a) two more single-variable sweeps motivated by the first round: velocity process-noise scale and initial velocity variance
  for v in 0.1 1.0; do X --name "qvel_$v" --set tracker.q_vel_scale=$v; done
  for v in 10 100; do X --name "pvel_$v" --set tracker.p_vel_scale=$v; done
  # (b) a small joint grid over the parameters that helped on their own (dev only; this is NOT a single-variable study)
  for q in 3.0 10.0; do for r in 0.1 0.3; do for m in 0.2 0.3; do
    X --name "combo_q${q}_r${r}_i${m}_std" --set tracker.process_noise_scale=$q --set tracker.measurement_noise_scale=$r --set tracker.match_iou_threshold=$m
    X --name "combo_q${q}_r${r}_i${m}_2s" --set tracker.process_noise_scale=$q --set tracker.measurement_noise_scale=$r --set tracker.match_iou_threshold=$m \
      --set detector.score_thr=0.1 --set tracker.second_stage.enabled=true
  done; done; done
fi

if [[ "$group" == final ]]; then
  # last dev round before freezing: the best tracker settings of the combo grid x the two promising NMS settings
  T="--set tracker.process_noise_scale=3.0 --set tracker.measurement_noise_scale=0.1 --set tracker.match_iou_threshold=0.2"
  for t in 0.3 0.4; do
    X --name "final_nms$t"_std $T --set detector.nms_thr=$t
    X --name "final_nms$t"_2s $T --set detector.nms_thr=$t --set detector.score_thr=0.1 --set tracker.second_stage.enabled=true
  done
  X --name final_soft_std $T --set detector.nms_method=soft --set detector.soft_sigma=0.3 --set detector.soft_score_thr=0.3
  X --name final_soft_2s $T --set detector.nms_method=soft --set detector.soft_sigma=0.3 --set detector.soft_score_thr=0.1 --set detector.score_thr=0.1 --set tracker.second_stage.enabled=true
fi
