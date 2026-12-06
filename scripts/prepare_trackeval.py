#!/usr/bin/env python3
"""Validate mot_run result files and install them as a TrackEval tracker.

  python scripts/prepare_trackeval.py --tracker gt_kf --results outputs/gt_kf [--split training_minus_val]

Copies  <results>/NNNN.txt  ->  data/trackeval/trackers/kitti/kitti_2d_box_train/<tracker>/data/NNNN.txt
after checking every line (18 columns, Car/Pedestrian, finite non-degenerate boxes, frame in range, unique
(frame, id)) and that every sequence of the requested split has a file (an empty file is fine).
Refuses to overwrite an existing tracker directory (CIWT and any earlier result stay untouched).
"""
import argparse
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GT = ROOT / "data/trackeval/gt/kitti/kitti_2d_box_train"
TRACKERS = ROOT / "data/trackeval/trackers/kitti/kitti_2d_box_train"


def read_seqmap(split):
    path = GT / f"evaluate_tracking.seqmap.{split}"
    if not path.is_file():
        sys.exit(f"seqmap not found: {path}")
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            f = line.split()
            out[f[0]] = int(f[3]) - int(f[2])
    return out


def validate_file(path, n_frames):
    seen, rows = set(), 0
    for ln, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        f = line.split()
        where = f"{path.name}:{ln}"
        if len(f) != 18:
            raise ValueError(f"{where}: {len(f)} columns, expected 18")
        frame, tid = int(f[0]), int(f[1])
        if not 0 <= frame < n_frames:
            raise ValueError(f"{where}: frame {frame} outside [0,{n_frames})")
        if tid < 0:
            raise ValueError(f"{where}: negative id")
        if f[2] not in ("Car", "Pedestrian"):
            raise ValueError(f"{where}: type {f[2]!r} is not Car/Pedestrian")
        nums = [float(x) for x in f[3:]]
        if not all(math.isfinite(x) for x in nums):
            raise ValueError(f"{where}: non-finite number")
        x1, y1, x2, y2 = nums[3:7]
        if not (x2 > x1 and y2 > y1):
            raise ValueError(f"{where}: degenerate box")
        if (frame, tid) in seen:
            raise ValueError(f"{where}: duplicate (frame={frame}, id={tid})")
        seen.add((frame, tid))
        rows += 1
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracker", required=True)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--split", default="training_minus_val", choices=["training_minus_val", "val", "training"])
    args = ap.parse_args()

    if not args.tracker.replace("_", "").replace("-", "").isalnum():
        sys.exit("tracker name may only contain letters, digits, '-' and '_'")
    dest = TRACKERS / args.tracker
    if dest.exists():
        sys.exit(f"refusing to overwrite existing tracker '{args.tracker}' ({dest}); choose a new name")
    seqs = read_seqmap(args.split)
    results = args.results if args.results.is_absolute() else ROOT / args.results
    missing = [s for s in seqs if not (results / f"{s}.txt").is_file()]
    if missing:
        sys.exit(f"missing result files for sequences {missing} of split {args.split} in {results}")
    total = 0
    available = sorted(p for p in results.glob("[0-9][0-9][0-9][0-9].txt"))
    all_seqs = {**read_seqmap("training")}
    for p in available:
        if p.stem not in all_seqs:
            sys.exit(f"{p.name}: not a KITTI training sequence")
        try:
            total += validate_file(p, all_seqs[p.stem])
        except ValueError as e:
            sys.exit(f"INVALID: {e}")
    (dest / "data").mkdir(parents=True)
    for p in available:
        shutil.copyfile(p, dest / "data" / p.name)
    print(f"installed tracker '{args.tracker}': {len(available)} sequence files, {total} rows -> {dest}")


if __name__ == "__main__":
    main()
