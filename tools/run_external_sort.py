#!/usr/bin/env python3
"""Run the ORIGINAL SORT (abewley/sort, GPL-3.0) as an EXTERNAL baseline on the same detections as our tracker.

The SORT checkout lives in the git-ignored third_party/sort (pinned commit, see docs/third-party.md); none of its code is copied
into this repository. Run it with the checkout and its two small dependencies on PYTHONPATH, e.g.

    git clone https://github.com/abewley/sort third_party/sort && git -C third_party/sort checkout <pinned commit>
    pip install --no-deps --target third_party/pydeps filterpy==1.4.5 lap==0.5.12
    PYTHONPATH=third_party/sort:third_party/pydeps python tools/run_external_sort.py \
        --dets outputs/dev_candidates_fp16/detections --split training_minus_val --score-thr 0.3 \
        --out outputs/sort_ext_dev --max-age 15 --min-hits 3 --iou-thr 0.3

Adaptation (documented differences from our tracker):
  * SORT has no notion of classes: one Sort() instance per class (Car / Pedestrian), exactly like our MultiClassTracker. Ids are made
    unique across the two instances by an offset (Pedestrian + 100000). Ids are NOT renumbered, only unique.
  * input = the same post-NMS detection files and the same score threshold as our tracker; SORT does not use the score for association.
  * the original output rule is kept: a track is reported when it was updated in this frame AND (hit_streak >= min_hits OR the sequence
    is still in its first min_hits frames). Our tracker uses the course rule (cumulative hits, no warm-up exception).
  * SORT writes no score; 1.0 is written (TrackEval's HOTA/CLEAR/Identity do not use it).
  * defaults of the original are max_age=1, min_hits=3, iou_threshold=0.3; --max-age lets you align the lifetime with ours.
"""
import argparse
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TYPES = {0: "Pedestrian", 2: "Car"}


def import_sort():
    # sort.py imports plotting / image libraries at module level that only its __main__ demo uses: stub them out.
    for name in ("matplotlib", "matplotlib.pyplot", "matplotlib.patches", "skimage", "skimage.io"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["matplotlib"].use = lambda *a, **k: None
    sys.modules["skimage"].io = sys.modules["skimage.io"]
    try:
        import sort  # noqa: E402
    except ImportError as e:
        sys.exit(f"cannot import the external SORT ({e}). See the docstring: clone it into third_party/sort and install filterpy/lap into "
                 f"third_party/pydeps, then set PYTHONPATH.")
    return sort


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets", required=True, type=Path)
    ap.add_argument("--split", default="training_minus_val")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--score-thr", type=float, default=0.3)
    ap.add_argument("--max-age", type=int, default=1)
    ap.add_argument("--min-hits", type=int, default=3)
    ap.add_argument("--iou-thr", type=float, default=0.3)
    args = ap.parse_args()
    sort = import_sort()
    gt_dir = ROOT / "data/trackeval/gt/kitti/kitti_2d_box_train"
    seqs = {l.split()[0]: int(l.split()[3]) - int(l.split()[2]) for l in (gt_dir / f"evaluate_tracking.seqmap.{args.split}").read_text().splitlines() if l.strip()}
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty: choose a new output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    for seq, n in seqs.items():
        frames = {}
        for line in (args.dets / f"{seq}.txt").read_text().splitlines():
            if line and not line.startswith("#"):
                f = line.split()
                if float(f[2]) >= args.score_thr and int(f[1]) in TYPES:
                    frames.setdefault((int(f[0]), int(f[1])), []).append([float(x) for x in f[3:7]] + [float(f[2])])
        trackers = {c: sort.Sort(max_age=args.max_age, min_hits=args.min_hits, iou_threshold=args.iou_thr) for c in TYPES}
        sort.KalmanBoxTracker.count = 0  # ids restart per sequence (the class counter is global in the original)
        lines = []
        for fr in range(n):
            for c, trk in trackers.items():
                d = np.array(frames.get((fr, c), []), dtype=float).reshape(-1, 5)
                for x1, y1, x2, y2, tid in trk.update(d):
                    if x2 > x1 and y2 > y1:
                        lines.append(f"{fr} {int(tid) + (100000 if c == 0 else 0)} {TYPES[c]} -1 -1 -10 {x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f} -1 -1 -1 -1000 -1000 -1000 -10 1.000000")
        (args.out / f"{seq}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"{seq}: {len(lines)} rows")


if __name__ == "__main__":
    main()
