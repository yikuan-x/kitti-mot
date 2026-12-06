#!/usr/bin/env python3
"""Mine typical failure cases from a finished mot_run (tracks) and render local clips / PNG strips.

  python tools/find_failures.py --run outputs/final_val --split val --out outputs/failure_cases [--per-kind 2]

Kinds (all computed against the KITTI GT of the SAME sequences, Car + Pedestrian only):
  miss  - a "clear" GT object (occluded<=1, truncated<0.15, height>=40 px) that no output track overlaps (IoU>=0.5) for
          >= 8 consecutive frames;
  fp    - an output track row that overlaps NO GT row of any class (incl. Van/Cyclist/Person_sitting/DontCare, IoU>0.1) for
          >= 5 consecutive frames (id-wise);
  idsw  - a GT object whose matched track id changes between two consecutive frames in which it is matched (IoU>=0.5).
Output: <out>/<kind>_<n>_<seq>_f<frame>.mp4 (+ .png strip of 4 frames) and <out>/failure_cases.json with the numbers.
White = GT, coloured = tracker output (id shown). The explanation of every case is written by hand in docs/failure-cases.md after
looking at the clips; this tool only finds and renders candidates. Images/videos stay local (git ignores them).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LABEL = ROOT / "data/trackeval/gt/kitti/kitti_2d_box_train/label_02"
IMAGES = ROOT / "data/kitti_tracking/training/image_02"
SEQMAP = ROOT / "data/trackeval/gt/kitti/kitti_2d_box_train"


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def read_gt(seq):
    gt = defaultdict(list)  # frame -> [(id, type, trunc, occ, box)]
    for line in open(LABEL / f"{seq}.txt"):
        p = line.split()
        gt[int(p[0])].append((int(p[1]), p[2], float(p[3]), int(float(p[4])), tuple(float(v) for v in p[6:10])))
    return gt


def read_tracks(path):
    tr = defaultdict(list)  # frame -> [(id, type, box, score)]
    for line in open(path):
        p = line.split()
        tr[int(p[0])].append((int(p[1]), p[2], tuple(float(v) for v in p[6:10]), float(p[-1])))
    return tr


def runs(frames, minlen):
    frames = sorted(frames)
    out, start, prev = [], None, None
    for f in frames:
        if start is None:
            start = prev = f
        elif f == prev + 1:
            prev = f
        else:
            if prev - start + 1 >= minlen:
                out.append((start, prev))
            start = prev = f
    if start is not None and prev - start + 1 >= minlen:
        out.append((start, prev))
    return out


def mine(seq, gt, tr):
    cases = []
    # ---- misses
    miss = defaultdict(list)
    for f, rows in gt.items():
        for oid, typ, trunc, occ, box in rows:
            if typ not in ("Car", "Pedestrian") or occ > 1 or trunc >= 0.15 or box[3] - box[1] < 40:
                continue
            if not any(iou(box, t[2]) >= 0.5 and t[1] == typ for t in tr.get(f, [])):
                miss[(oid, typ)].append(f)
    for (oid, typ), fr in miss.items():
        for a, b in runs(fr, 8):
            f = (a + b) // 2
            box = next(r[4] for r in gt[f] if r[0] == oid)
            cases.append(dict(kind="miss", seq=seq, gt_id=oid, type=typ, first=a, last=b, length=b - a + 1, score=(b - a + 1) * (box[3] - box[1]), focus=box))
    # ---- false positives (track rows with no GT of any kind nearby)
    fp = defaultdict(list)
    for f, rows in tr.items():
        for tid, typ, box, sc in rows:
            if not any(iou(box, g[4]) > 0.1 for g in gt.get(f, [])):
                fp[(tid, typ)].append(f)
    for (tid, typ), fr in fp.items():
        for a, b in runs(fr, 5):
            f = (a + b) // 2
            box = next(r[2] for r in tr[f] if r[0] == tid)
            cases.append(dict(kind="fp", seq=seq, track_id=tid, type=typ, first=a, last=b, length=b - a + 1, score=(b - a + 1) * (box[3] - box[1]), focus=box))
    # ---- id switches
    last = {}
    for f in sorted(gt):
        for oid, typ, trunc, occ, box in gt[f]:
            if typ not in ("Car", "Pedestrian"):
                continue
            best = max(((iou(box, t[2]), t[0]) for t in tr.get(f, []) if t[1] == typ), default=(0, None))
            if best[0] < 0.5:
                continue
            prev = last.get(oid)
            if prev is not None and prev[1] != best[1] and f - prev[0] <= 3:
                cases.append(dict(kind="idsw", seq=seq, gt_id=oid, type=typ, first=f - 1, last=f, length=1, from_track=prev[1], to_track=best[1],
                                  score=box[3] - box[1], focus=box))
            last[oid] = (f, best[1])
    return cases


def render(case, gt, tr, out, n):
    seq = case["seq"]
    pad = 12
    f0 = max(0, case["first"] - pad)
    f1 = case["last"] + pad
    name = f"{case['kind']}_{n}_{seq}_f{case['first']:04d}"
    first_img = cv2.imread(str(IMAGES / seq / f"{f0:06d}.png"))
    h, w = first_img.shape[:2]
    vw = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (w, h))
    snaps = {}
    marks = np.linspace(case["first"], case["last"], 4).round().astype(int).tolist() if case["last"] > case["first"] else [case["first"] - 2, case["first"] - 1, case["first"], case["first"] + 1]
    for f in range(f0, f1 + 1):
        p = IMAGES / seq / f"{f:06d}.png"
        if not p.exists():
            break
        im = cv2.imread(str(p))
        for oid, typ, trunc, occ, b in gt.get(f, []):
            if typ in ("Car", "Pedestrian"):
                cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), 1)
        for tid, typ, b, sc in tr.get(f, []):
            col = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[(tid * 47) % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
            cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
            cv2.putText(im, f"{typ[0]}{tid} {sc:.2f}", (int(b[0]), max(14, int(b[1]) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        fx = case["focus"]
        cv2.circle(im, (int((fx[0] + fx[2]) / 2), int(fx[1]) - 18), 8, (0, 0, 255), -1) if case["first"] <= f <= case["last"] else None
        cv2.putText(im, f"{seq} f{f}  [{case['kind']}]", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        vw.write(im)
        if f in marks:
            snaps[f] = im
    vw.release()
    if snaps:
        tiles = [cv2.resize(snaps[f], (w // 2, h // 2)) for f in sorted(snaps)][:4]
        while len(tiles) < 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / f"{name}.png"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    return name


def zoom(case, gt, tr, out):
    """4 enlarged crops around the focus box (white = GT, orange = tracker with id) used to write the explanations by eye."""
    seq = case["seq"]
    a, b = case["first"], case["last"]
    frames = np.linspace(a, b, 4).round().astype(int).tolist() if b > a else [a - 1, a, b, b + 1]
    tiles = []
    for f in frames:
        im = cv2.imread(str(IMAGES / seq / f"{f:06d}.png"))
        for _, typ, _, _, g in gt.get(f, []):
            if typ in ("Car", "Pedestrian"):
                cv2.rectangle(im, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (255, 255, 255), 1)
        for tid, _, t, _ in tr.get(f, []):
            cv2.rectangle(im, (int(t[0]), int(t[1])), (int(t[2]), int(t[3])), (0, 200, 255), 1)
            cv2.putText(im, str(tid), (int(t[0]), int(t[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        x1, y1, x2, y2 = case["focus"]
        w, h = max(x2 - x1, 60), max(y2 - y1, 60)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        crop = im[int(max(0, cy - h * 1.2)):int(min(im.shape[0], cy + h * 1.2)), int(max(0, cx - w * 1.2)):int(min(im.shape[1], cx + w * 1.2))]
        t = cv2.resize(crop, (300, 300))
        cv2.putText(t, f"f{f}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)
    cv2.imwrite(str(out / f"{case['clip']}_zoom.png"), np.hstack(tiles))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, type=Path, help="mot_run output dir with <seq>.txt track files")
    ap.add_argument("--split", default="val", choices=["val", "training_minus_val"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-kind", type=int, default=2)
    args = ap.parse_args()
    seqs = [l.split()[0] for l in open(SEQMAP / f"evaluate_tracking.seqmap.{args.split}") if l.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    data, allc = {}, []
    for s in seqs:
        gt, tr = read_gt(s), read_tracks(args.run / f"{s}.txt")
        data[s] = (gt, tr)
        allc += mine(s, gt, tr)
    summary = {"split": args.split, "run": str(args.run), "candidates": {k: sum(c["kind"] == k for c in allc) for k in ("miss", "fp", "idsw")}, "rendered": []}
    for kind in ("miss", "fp", "idsw"):
        picked, used = [], set()
        for c in sorted((c for c in allc if c["kind"] == kind), key=lambda c: -c["score"]):
            if c["seq"] in used:
                continue  # different sequences for variety
            used.add(c["seq"])
            picked.append(c)
            if len(picked) == args.per_kind:
                break
        for n, c in enumerate(picked, 1):
            gt, tr = data[c["seq"]]
            c["clip"] = render(c, gt, tr, args.out, n)
            zoom(c, gt, tr, args.out)
            c["focus"] = [round(v, 1) for v in c["focus"]]
            summary["rendered"].append(c)
            print(c["kind"], c["seq"], c["first"], c["last"], c["clip"])
    (args.out / "failure_cases.json").write_text(json.dumps(summary, indent=1, default=int))
    print(json.dumps(summary["candidates"]))


if __name__ == "__main__":
    main()
