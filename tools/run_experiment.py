#!/usr/bin/env python3
"""One experiment = mot_run (replay or live) -> prepare_trackeval -> TrackEval -> detection AP, appended to a results file.

  python tools/run_experiment.py --name nms_ciou_0.5 --set detector.nms_iou_type=ciou --set detector.nms_thr=0.5 \
         [--base configs/experiments/replay_dev.yaml] [--split training_minus_val] [--no-track-eval] [--results outputs/exp/results.jsonl]

Run it inside the dev container from the repo root (needs ./build/mot_run, scipy, pycocotools, TrackEval).
Every experiment gets its own directory outputs/exp/<name>/ (never overwritten) and its own TrackEval tracker name exp_<name>.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, log):
    t = time.time()
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode != 0:
        sys.exit(f"command failed ({p.returncode}): {' '.join(map(str, cmd))}\nsee {log}")
    return time.time() - t


def read_summary(path):
    rows = Path(path).read_text().splitlines()
    return dict(zip(rows[0].split(), rows[1].split()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", default="configs/experiments/replay_dev.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--split", default="training_minus_val", choices=["training_minus_val", "val"])
    ap.add_argument("--results", default="outputs/exp/results.jsonl")
    ap.add_argument("--no-track-eval", action="store_true", help="detector-only experiment (AP only)")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name):
        sys.exit("experiment name: letters, digits, '.', '_', '-' only")
    out = ROOT / "outputs/exp" / args.name
    if out.exists():
        sys.exit(f"{out} exists: experiments are never overwritten, pick a new --name")
    out.mkdir(parents=True)
    tracker_name = "exp_" + args.name.replace(".", "_")

    sets = [f"run_id={args.name}", f"output_dir=outputs/exp/{args.name}/run", "output.save_detections=true"] + args.set
    if args.no_track_eval:
        sets.append("tracker.enabled=false")
    cmd = [str(ROOT / "build/mot_run"), "--config", args.base]
    for s in sets:
        cmd += ["--set", s]
    t_run = run(cmd, out / "mot_run.log")

    row = dict(name=args.name, split=args.split, base=args.base, overrides=args.set, note=args.note, mot_run_seconds=round(t_run, 2))
    manifest = json.loads((out / "run/run_manifest.json").read_text())
    row["frames"] = manifest["frames"]
    if not args.no_track_eval:
        run([sys.executable, "scripts/prepare_trackeval.py", "--tracker", tracker_name, "--results", f"outputs/exp/{args.name}/run", "--split", args.split],
            out / "prepare.log")
        run([sys.executable, "scripts/run_trackeval_api.py", "--split", args.split, "--tracker", tracker_name, "--output", f"outputs/exp/{args.name}/eval"],
            out / "trackeval.log")
        for cls in ("car", "pedestrian"):
            s = read_summary(out / "eval" / tracker_name / f"{cls}_summary.txt")
            row[cls] = {k: float(s[k]) for k in ("HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1")}
            row[cls]["IDSW"] = int(float(s["IDSW"]))
    run([sys.executable, "tools/eval_detection.py", "--dets", f"outputs/exp/{args.name}/run/detections", "--split", args.split, "--json",
         str(out / "detection_ap.json")], out / "ap.log")
    ap_json = json.loads((out / "detection_ap.json").read_text())
    row["AP50_trackeval_rules"] = {c: round(v["AP50"] * 100, 3) for c, v in ap_json["trackeval_rules"].items()}
    row["AP50_coco_recipe"] = {c: round(v["AP50"] * 100, 3) for c, v in ap_json["coco_recipe"].items()}
    row["detections_per_frame"] = round(sum(v["detections_scored"] + v["detections_ignored"] for v in ap_json["trackeval_rules"].values()) / manifest["frames"], 3)
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    with open(args.results, "a") as f:
        f.write(json.dumps(row) + "\n")
    brief = f"{args.name}: " + (f"Car HOTA {row['car']['HOTA']:.3f} IDSW {row['car']['IDSW']} | Ped HOTA {row['pedestrian']['HOTA']:.3f} IDSW {row['pedestrian']['IDSW']} | " if "car" in row else "") + \
        f"AP50 Car {row['AP50_trackeval_rules']['Car']:.2f} Ped {row['AP50_trackeval_rules']['Pedestrian']:.2f}"
    print(brief)


if __name__ == "__main__":
    main()
