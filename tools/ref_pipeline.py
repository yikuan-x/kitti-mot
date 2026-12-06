#!/usr/bin/env python3
"""Independent Python/ONNX Runtime reference of the YOLOX detection pipeline (no C++ output is ever read).

It re-implements, with plain numpy / OpenCV / onnxruntime, exactly the contract documented in
include/mot/postprocess.h so that the C++ pipeline can be checked against an independent implementation:

  letterbox : BGR, 0-255 float32, r = min(H/h, W/w) (float64), resize INTER_LINEAR to (int(h*r), int(w*r)),
              pasted top-left on a 114 canvas, NCHW
  decode    : strides 8,16,32, grid row-major (y outer, x inner); xy=(raw+grid)*stride, wh=exp(raw)*stride
  score     : obj * cls (both already probabilities), label policy all80 | target_only, classes {0,2}
  restore   : divide by r, clip to the original image, drop degenerate boxes, class-aware NMS, top max_det

Sub-commands
  dump-tensor  write input.f32 / onnx_output.f32 for one image (used by the Trt ctest, step 2a)
  detect       run a list of sequences and write detection files in the mot_run format
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TARGET = (0, 2)  # model indices: 0 = person -> Pedestrian, 2 = car -> Car


# --------------------------------------------------------------------------- pre-processing
def letterbox(img_bgr, size=(640, 640)):
    h, w = img_bgr.shape[:2]
    r = min(size[0] / h, size[1] / w)  # python float == float64
    nh, nw = int(h * r), int(w * r)
    nh, nw = max(1, min(size[0], nh)), max(1, min(size[1], nw))
    canvas = np.full((size[0], size[1], 3), 114, dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    chw = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)  # BGR kept, 0-255, no /255
    return chw[None], r


# --------------------------------------------------------------------------- decode + NMS
def grids(h, w):
    out = []
    for s in (8, 16, 32):
        gy, gx = np.meshgrid(np.arange(h // s), np.arange(w // s), indexing="ij")
        out.append((np.stack([gx, gy], -1).reshape(-1, 2).astype(np.float32), np.full((len(gx.ravel()), 1), s, np.float32)))
    return np.concatenate([g for g, _ in out]), np.concatenate([s for _, s in out])


def iou_one_to_many(b, others):
    iw = np.clip(np.minimum(b[2], others[:, 2]) - np.maximum(b[0], others[:, 0]), 0, None)
    ih = np.clip(np.minimum(b[3], others[:, 3]) - np.maximum(b[1], others[:, 1]), 0, None)
    inter = iw * ih
    ua = (b[2] - b[0]) * (b[3] - b[1]) + (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1]) - inter
    return np.where(ua > 0, inter / np.where(ua > 0, ua, 1), 0.0)


def nms_greedy(boxes, scores, thr):
    order = np.argsort(-scores, kind="stable")  # score desc, ties keep input order
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        order = rest[iou_one_to_many(boxes[i].astype(np.float64), boxes[rest].astype(np.float64)) <= thr]  # only > thr is suppressed
    return keep


def postprocess(raw, ratio, orig_hw, size=(640, 640), score_thr=0.3, nms_thr=0.45, label_policy="all80", max_det=300):
    """raw: (N, 85) for one image. Returns list of (cls, score, x1, y1, x2, y2)."""
    g, s = grids(*size)
    if raw.shape[0] != g.shape[0]:
        raise ValueError(f"anchors {raw.shape[0]} != {g.shape[0]} for input {size}")
    xy = (raw[:, 0:2] + g) * s
    wh = np.exp(raw[:, 2:4]) * s
    obj, cls = raw[:, 4], raw[:, 5:]
    if label_policy == "all80":
        label = cls.argmax(1)
        valid = np.isin(label, TARGET)
    else:
        label = np.where(cls[:, 2] > cls[:, 0], 2, 0)
        valid = np.ones(len(label), bool)
    score = obj * cls[np.arange(len(label)), label]
    sel = valid & (score >= score_thr)
    xy, wh, score, label = xy[sel], wh[sel], score[sel], label[sel]
    boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1) * np.float32(1.0 / ratio)  # same as C++: multiply by float(1/r)
    H, W = orig_hw
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, W)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, H)
    ok = np.isfinite(boxes).all(1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    boxes, score, label = boxes[ok], score[ok], label[ok]
    dets = []
    for c in TARGET:
        idx = np.where(label == c)[0]
        for k in nms_greedy(boxes[idx], score[idx], nms_thr):
            j = idx[k]
            dets.append((int(c), float(score[j]), *map(float, boxes[j])))
    dets.sort(key=lambda d: -d[1])  # stable: python sort keeps class order for equal scores
    return dets[:max_det]


# --------------------------------------------------------------------------- session helpers
def make_session(onnx_path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    return ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])


def run_session(sess, x):
    return sess.run(None, {sess.get_inputs()[0].name: x})[0]


def detect_frame(sess, img, size=(640, 640), **kw):
    x, r = letterbox(img, size)
    out = run_session(sess, x)[0]
    return postprocess(out, r, img.shape[:2], size=size, **kw)


# --------------------------------------------------------------------------- CLI
def cmd_dump(args):
    img = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"cannot read {args.image}")
    sess = make_session(args.onnx)
    x, r = letterbox(img, (640, 640))
    out = run_session(sess, x)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    x.astype("<f4").tofile(out_dir / "input.f32")
    out.astype("<f4").tofile(out_dir / "onnx_output.f32")
    (out_dir / "meta.json").write_text(json.dumps({
        "onnx": str(args.onnx), "image": str(args.image), "input_shape": list(x.shape), "output_shape": list(out.shape),
        "ratio": r, "note": "input.f32 = letterboxed BGR 0-255 float32 NCHW; onnx_output.f32 = ONNX Runtime CPU output"}, indent=2))
    print(f"wrote {out_dir}: input {x.shape} output {out.shape}")


def read_seqmap(path):
    rows = [l.split() for l in Path(path).read_text().splitlines() if l.strip()]
    return {r[0]: int(r[3]) - int(r[2]) for r in rows}


def cmd_detect(args):
    sess = make_session(args.onnx)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    kw = dict(score_thr=args.score_thr, nms_thr=args.nms_thr, label_policy=args.label_policy, max_det=args.max_det)
    for seq in args.sequences:
        files = sorted((Path(args.image_root) / seq).glob("*.png"))
        lines = [f"# mot-det-cache v1 score_thr={args.score_thr}"]
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            for cls, sc, x1, y1, x2, y2 in detect_frame(sess, img, **kw):
                lines.append(f"{int(f.stem)} {cls} {sc:.7g} {x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f}")
        (out_dir / f"{seq}.txt").write_text("\n".join(lines) + "\n")
        print(f"{seq}: {len(files)} frames")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump-tensor")
    d.add_argument("--onnx", required=True)
    d.add_argument("--image", required=True)
    d.add_argument("--out", required=True)
    d.set_defaults(fn=cmd_dump)
    t = sub.add_parser("detect")
    t.add_argument("--onnx", required=True)
    t.add_argument("--image-root", default="data/kitti_tracking/training/image_02")
    t.add_argument("--sequences", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--score-thr", type=float, default=0.3)
    t.add_argument("--nms-thr", type=float, default=0.45)
    t.add_argument("--label-policy", choices=["all80", "target_only"], default="all80")
    t.add_argument("--max-det", type=int, default=300)
    t.set_defaults(fn=cmd_detect)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
