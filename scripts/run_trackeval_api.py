#!/usr/bin/env python3
"""TrackEval through its Python API with an explicit output folder (the CLI cannot take --OUTPUT_FOLDER because the
upstream argument parser turns that option into a list). Same settings as scripts/run_trackeval.sh:
HOTA + CLEAR + Identity, car and pedestrian, KITTI 2D box, no parallelism, no plots. TrackEval itself is not modified.

  python scripts/run_trackeval_api.py --split training_minus_val --tracker gt_kf --output outputs/eval_gt_kf
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/TrackEval"))
import trackeval  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["training_minus_val", "val", "training"])
    ap.add_argument("--tracker", required=True)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    out = args.output if args.output.is_absolute() else ROOT / args.output
    if (out / args.tracker).exists():
        sys.exit(f"{out / args.tracker} already exists: choose a new output directory (results are never overwritten)")
    ev = trackeval.Evaluator.get_default_eval_config()
    ev.update(USE_PARALLEL=False, PLOT_CURVES=False, BREAK_ON_ERROR=True, RETURN_ON_ERROR=False, PRINT_ONLY_COMBINED=True)
    ds = trackeval.datasets.Kitti2DBox.get_default_dataset_config()
    ds.update(GT_FOLDER=str(ROOT / "data/trackeval/gt/kitti/kitti_2d_box_train"),
              TRACKERS_FOLDER=str(ROOT / "data/trackeval/trackers/kitti/kitti_2d_box_train"),
              OUTPUT_FOLDER=str(out), SPLIT_TO_EVAL=args.split, CLASSES_TO_EVAL=["car", "pedestrian"],
              TRACKERS_TO_EVAL=[args.tracker])
    dataset = trackeval.datasets.Kitti2DBox(ds)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    _, messages = trackeval.Evaluator(ev).evaluate([dataset], metrics)
    status = messages[dataset.get_name()][args.tracker]
    if status != "Success":
        sys.exit(f"TrackEval failed: {status}")
    print(f"TrackEval OK -> {out / args.tracker}")


if __name__ == "__main__":
    main()
