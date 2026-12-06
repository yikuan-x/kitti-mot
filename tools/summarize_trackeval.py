#!/usr/bin/env python3
"""Read TrackEval summaries (car / pedestrian) of one tracker and print or append a compact table row.

  python tools/summarize_trackeval.py outputs/eval_gt_kf/gt_kf [--label NAME] [--json out.json]
"""
import argparse
import json
import sys
from pathlib import Path

KEYS = ["HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDSW"]


def read_summary(path):
    rows = Path(path).read_text().splitlines()
    return dict(zip(rows[0].split(), rows[1].split()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracker_dir", type=Path)
    ap.add_argument("--label")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    out = {}
    for cls in ("car", "pedestrian"):
        p = args.tracker_dir / f"{cls}_summary.txt"
        if not p.is_file():
            sys.exit(f"missing {p}")
        s = read_summary(p)
        out[cls] = {k: (int(float(s[k])) if k == "IDSW" else float(s[k])) for k in KEYS}
    label = args.label or args.tracker_dir.name
    print(f"{'run':28s} {'class':11s} " + " ".join(f"{k:>7s}" for k in KEYS))
    for cls in out:
        print(f"{label:28s} {cls:11s} " + " ".join(f"{out[cls][k]:7.3f}" if k != "IDSW" else f"{out[cls][k]:7d}" for k in KEYS))
    if args.json:
        args.json.write_text(json.dumps({"label": label, **out}, indent=2))


if __name__ == "__main__":
    main()
