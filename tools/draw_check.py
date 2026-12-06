#!/usr/bin/env python3
"""Visual sanity check for the detection pipeline: draw one frame's C++ detections on the ORIGINAL image and, scaled by r,
on the LETTERBOX canvas (boxes must hug the same objects in both). Also saves one frame of each demo video.

  python tools/draw_check.py --run outputs/demo_0017/run_detections --seq 0017 --frame 40 --out outputs/demo_0017/check
"""
import argparse
from pathlib import Path

import cv2

import ref_pipeline as rp
from check_consistency import read_dets

COL = {0: (60, 200, 60), 2: (255, 160, 40)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--frame", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--image-root", default="data/kitti_tracking/training/image_02")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(f"{args.image_root}/{args.seq}/{args.frame:06d}.png")
    dets, _ = read_dets(Path(args.run) / "detections" / f"{args.seq}.txt")
    x, r = rp.letterbox(img)
    canvas = x[0].transpose(1, 2, 0).astype("uint8").copy()
    orig = img.copy()
    for cls, sc, x1, y1, x2, y2 in dets.get(args.frame, []):
        cv2.rectangle(orig, (int(x1), int(y1)), (int(x2), int(y2)), COL[cls], 2)
        cv2.putText(orig, f"{'Car' if cls == 2 else 'Ped'} {sc:.2f}", (int(x1), max(12, int(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[cls], 1)
        cv2.rectangle(canvas, (int(x1 * r), int(y1 * r)), (int(x2 * r), int(y2 * r)), COL[cls], 1)
    cv2.imwrite(str(out / f"{args.seq}_{args.frame:06d}_original.png"), orig)
    cv2.imwrite(str(out / f"{args.seq}_{args.frame:06d}_letterbox.png"), canvas)
    print(f"r={r:.6f}; detections in frame: {len(dets.get(args.frame, []))}; wrote {out}")


if __name__ == "__main__":
    main()
