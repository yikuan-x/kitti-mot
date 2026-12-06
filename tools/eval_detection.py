#!/usr/bin/env python3
"""Detection AP@0.5 on KITTI tracking sequences (NOT the official KITTI object-detection AP).

  python tools/eval_detection.py --dets outputs/dev_candidates_fp16/detections --split training_minus_val [--json out.json]

Two protocols are computed from the same detection files (mot_run "detections/<seq>.txt", score >= the run's threshold):

 1. "trackeval" (primary)  -- the ignore rules of TrackEval's KITTI 2D box preprocessing, so detection AP and the tracking
    metrics talk about the same objects:
      * per class: Car (distractor class Van) / Pedestrian (distractor class Person_sitting)
      * detections are matched (Hungarian on IoU, pairs with IoU < 0.5 dropped) to the class + distractor GT; detections matched to a
        distractor-class GT, or to a GT with occlusion level > 2 or truncation level > 0, are REMOVED
      * unmatched detections with height <= 25 px or with more than 50 % of their area inside a DontCare box are REMOVED
      * GT with occlusion > 2, truncation > 0 or a distractor class is not required to be found
      * AP = COCO-style 101-point interpolated average precision at IoU 0.5, greedy score-ordered matching, pooled over all frames
 2. "coco" -- the course recipe with pycocotools: KITTI boxes -> COCO xywh, model indices mapped back to COCO json ids
    (0 -> person id 1, 2 -> car id 3); Van, Person_sitting and DontCare boxes become iscrowd=1 (ignored) regions for
    both classes; NO occlusion / truncation / minimum-height handling. iscrowd matching uses intersection / detection area,
    which differs from TrackEval's "Hungarian match then drop" rule, so the two numbers are close but not equal.
Both differ from the official KITTI benchmark (which uses 40 recall points, per-difficulty filters and 0.7/0.5 IoU).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
GT_DIR = ROOT / "data/trackeval/gt/kitti/kitti_2d_box_train"
CLASSES = {  # name: (model index, COCO json id, GT type, distractor GT type)
    "Car": (2, 3, "Car", "Van"),
    "Pedestrian": (0, 1, "Pedestrian", "Person_sitting"),
}
MIN_HEIGHT, MAX_OCC, MAX_TRUNC = 25.0, 2, 0


# ------------------------------------------------------------------ io
def read_seqmap(split):
    p = GT_DIR / f"evaluate_tracking.seqmap.{split}"
    return [l.split()[0] for l in p.read_text().splitlines() if l.strip()]


def read_gt(path):
    """-> {frame: list of dict(type, trunc, occ, box)} (all rows)."""
    out = {}
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) < 10:
            continue
        out.setdefault(int(f[0]), []).append(dict(type=f[2], trunc=int(float(f[3])), occ=int(float(f[4])), box=[float(x) for x in f[6:10]]))
    return out


def read_dets(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split()
        out.setdefault(int(f[0]), []).append((int(f[1]), float(f[2]), [float(x) for x in f[3:7]]))
    return out


def iou_mat(a, b):
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = aa[:, None] + bb[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0), inter, aa, bb


# ------------------------------------------------------------------ AP core (101-point, COCO style)
def average_precision(scores, is_tp, n_gt):
    """scores/is_tp over all kept detections of one class; n_gt = number of required GT objects."""
    if n_gt == 0:
        return float("nan")
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(is_tp, float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / (ctp + cfp)
    for i in range(len(prec) - 1, 0, -1):  # monotone envelope
        prec[i - 1] = max(prec[i - 1], prec[i])
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, grid, side="left")
    q = np.array([prec[i] if i < len(prec) else 0.0 for i in idx])
    return float(q.mean())


def greedy_match(det_boxes, det_scores, gt_boxes, thr=0.5):
    """COCOeval-style: detections in score order each take the best still-free GT with IoU >= thr. -> bool array per detection."""
    tp = np.zeros(len(det_boxes), bool)
    if len(det_boxes) == 0 or len(gt_boxes) == 0:
        return tp
    m = iou_mat(det_boxes, gt_boxes)[0]
    used = np.zeros(len(gt_boxes), bool)
    for d in np.argsort(-np.asarray(det_scores), kind="stable"):
        cand = np.where(~used & (m[d] >= thr))[0]
        if cand.size:
            j = cand[np.argmax(m[d][cand])]
            used[j] = True
            tp[d] = True
    return tp


# ------------------------------------------------------------------ protocol 1: TrackEval-style ignore rules
def frame_trackeval(dets, gts, cname):
    """dets: list of (score, box) of this class; gts: all GT rows of the frame. -> (kept_scores, kept_boxes, required_gt_boxes)."""
    _, _, gtype, dtype_ = CLASSES[cname]
    rel = [g for g in gts if g["type"] in (gtype, dtype_)]
    ignore_regions = [g["box"] for g in gts if g["type"] == "DontCare"]
    n = len(dets)
    remove = np.zeros(n, bool)
    matched = np.zeros(n, bool)
    if rel and n:
        sim = iou_mat([g["box"] for g in rel], [d[1] for d in dets])[0]
        sim = np.where(sim < 0.5 - 1e-12, 0.0, sim)
        r, c = linear_sum_assignment(-sim)
        for i, j in zip(r, c):
            if sim[i, j] > 1e-12:
                matched[j] = True
                g = rel[i]
                if g["type"] == dtype_ or g["occ"] > MAX_OCC or g["trunc"] > MAX_TRUNC:
                    remove[j] = True
    for j in range(n):
        if matched[j]:
            continue
        b = dets[j][1]
        if b[3] - b[1] <= MIN_HEIGHT + 1e-12:
            remove[j] = True
        elif ignore_regions:
            _, inter, _, area_d = iou_mat(ignore_regions, [b])
            if np.any(inter[:, 0] / max(area_d[0], 1e-12) > 0.5 + 1e-12):
                remove[j] = True
    keep = [j for j in range(n) if not remove[j]]
    required = [g["box"] for g in rel if g["type"] == gtype and g["occ"] <= MAX_OCC and g["trunc"] <= MAX_TRUNC]
    return [dets[j][0] for j in keep], [dets[j][1] for j in keep], required


def eval_trackeval(det_dir, seqs):
    acc = {c: dict(scores=[], tp=[], n_gt=0, n_det_raw=0, n_det_removed=0) for c in CLASSES}
    for seq in seqs:
        gt = read_gt(GT_DIR / "label_02" / f"{seq}.txt")
        dets = read_dets(Path(det_dir) / f"{seq}.txt")
        n_frames = max(max(gt, default=-1), max(dets, default=-1)) + 1
        for fr in range(n_frames):
            for cname, (midx, *_rest) in CLASSES.items():
                d = [(s, b) for c, s, b in dets.get(fr, []) if c == midx]
                sc, bx, req = frame_trackeval(d, gt.get(fr, []), cname)
                tp = greedy_match(bx, sc, req)
                a = acc[cname]
                a["scores"] += sc
                a["tp"] += list(tp)
                a["n_gt"] += len(req)
                a["n_det_raw"] += len(d)
                a["n_det_removed"] += len(d) - len(sc)
    return {c: dict(AP50=average_precision(a["scores"], a["tp"], a["n_gt"]), gt_required=a["n_gt"], detections_scored=len(a["scores"]),
                    detections_ignored=a["n_det_removed"], true_positives=int(np.sum(a["tp"])) if a["tp"] else 0) for c, a in acc.items()}


# ------------------------------------------------------------------ protocol 2: pycocotools recipe from the course
def build_coco(det_dir, seqs):
    images, anns, dets_json = [], [], []
    ann_id = 1
    img_id = 0
    for seq in seqs:
        gt = read_gt(GT_DIR / "label_02" / f"{seq}.txt")
        dets = read_dets(Path(det_dir) / f"{seq}.txt")
        n_frames = max(max(gt, default=-1), max(dets, default=-1)) + 1
        for fr in range(n_frames):
            img_id += 1
            images.append(dict(id=img_id, file_name=f"{seq}/{fr:06d}.png", width=1242, height=375))
            for g in gt.get(fr, []):
                cat = {"Car": 3, "Pedestrian": 1}.get(g["type"])
                x1, y1, x2, y2 = g["box"]
                w, h = x2 - x1, y2 - y1
                if cat is not None:
                    anns.append(dict(id=ann_id, image_id=img_id, category_id=cat, bbox=[x1, y1, w, h], area=w * h, iscrowd=0))
                    ann_id += 1
                elif g["type"] in ("Van", "Person_sitting", "DontCare"):  # ignore regions for BOTH categories
                    for cat in (1, 3):
                        anns.append(dict(id=ann_id, image_id=img_id, category_id=cat, bbox=[x1, y1, w, h], area=w * h, iscrowd=1))
                        ann_id += 1
            for c, s, b in dets.get(fr, []):
                cat = {0: 1, 2: 3}[c]  # model index -> COCO json id
                dets_json.append(dict(image_id=img_id, category_id=cat, bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], score=s))
    cats = [dict(id=1, name="person"), dict(id=3, name="car")]
    return dict(images=images, annotations=anns, categories=cats), dets_json


def eval_coco(det_dir, seqs):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib
    import io
    gt, dt = build_coco(det_dir, seqs)
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = gt
        coco.createIndex()
        if not dt:
            return {c: dict(AP50=0.0) for c in CLASSES}
        res = coco.loadRes(dt)
        ev = COCOeval(coco, res, "bbox")
        ev.params.iouThrs = np.array([0.5])
        ev.params.maxDets = [100, 100, 300]
        ev.params.areaRng = [[0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
        ev.accumulate()
    out = {}
    for cname, (_, cid, *_r) in CLASSES.items():
        k = ev.params.catIds.index(cid)
        p = ev.eval["precision"][0, :, k, 0, 2]  # [iou=0.5, recall 101, cat, area all, maxDet idx 2]
        out[cname] = dict(AP50=float(np.mean(p[p > -1])) if (p > -1).any() else float("nan"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dets", required=True, type=Path, help="directory with <seq>.txt detection files (mot_run 'detections/')")
    ap.add_argument("--split", default="training_minus_val", choices=["training_minus_val", "val", "training"])
    ap.add_argument("--sequences", nargs="*")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--skip-coco", action="store_true")
    args = ap.parse_args()
    seqs = args.sequences or read_seqmap(args.split)
    missing = [s for s in seqs if not (args.dets / f"{s}.txt").is_file()]
    if missing:
        sys.exit(f"missing detection files for {missing} in {args.dets}")
    res = dict(split=args.split, sequences=seqs, iou=0.5, trackeval_rules=eval_trackeval(args.dets, seqs))
    if not args.skip_coco:
        res["coco_recipe"] = eval_coco(args.dets, seqs)
    print(f"{'class':11s} {'AP50 (TrackEval ignore rules)':>30s} {'AP50 (pycocotools recipe)':>27s}   GT / scored dets / ignored dets")
    for c in CLASSES:
        t = res["trackeval_rules"][c]
        co = res.get("coco_recipe", {}).get(c, {}).get("AP50", float("nan"))
        print(f"{c:11s} {t['AP50']*100:30.2f} {co*100:27.2f}   {t['gt_required']} / {t['detections_scored']} / {t['detections_ignored']}")
    if args.json:
        args.json.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
