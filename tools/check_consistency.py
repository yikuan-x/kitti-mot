#!/usr/bin/env python3
"""Layered consistency checks for the detection pipeline (step 2b and 3 of lesson 3).

  python-vs-cpp  --run RUN_DIR [--onnx models/yolox_s.onnx]
      Runs the INDEPENDENT Python/ONNX Runtime reference (tools/ref_pipeline.py) on the same frames and
      parameters recorded in RUN_DIR/run_manifest.json and compares it with the C++ detections in
      RUN_DIR/detections/*.txt.   This tool never runs C++; the C++ run must exist already.
  fp32-vs-fp16   --fp32 DIR --fp16 DIR
      Compares the detection files of two C++ runs (same frames / parameters, different engines).

Matching: per frame and per class a one-to-one assignment maximising IoU (Hungarian); a pair counts as matched
when IoU > --iou-thr (default 0.99). Reported: matched, both denominators, unmatched on either side, rates,
score differences and the worst failures. Exit code 1 if there are no samples at all, if inputs are inconsistent,
or if a match rate is below --min-match-rate.  Empty frames on both sides count as agreement, but a run with zero
boxes in total is a failure (no samples can never be "100% consistent").
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))

CLASS_NAMES = {0: "Pedestrian", 2: "Car"}


def read_dets(path):
    """-> {frame: [(cls, score, x1, y1, x2, y2), ...]} ; also returns the header score_thr."""
    out, thr = {}, None
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            if "score_thr=" in line:
                thr = float(line.split("score_thr=")[1].split()[0])
            continue
        f = line.split()
        out.setdefault(int(f[0]), []).append((int(f[1]), float(f[2]), *map(float, f[3:7])))
    return out, thr


def iou_matrix(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)


def compare(ref, test, frames_by_seq, iou_thr, label_ref, label_test, max_failures=15):
    """ref/test: {seq: {frame: [dets]}}. Returns a summary dict."""
    stats = {c: dict(ref=0, test=0, matched=0, score_diffs=[], ious=[]) for c in CLASS_NAMES}
    failures = []
    frames_compared = 0
    for seq, frames in frames_by_seq.items():
        for fr in frames:
            frames_compared += 1
            for c in CLASS_NAMES:
                r = [d for d in ref.get(seq, {}).get(fr, []) if d[0] == c]
                t = [d for d in test.get(seq, {}).get(fr, []) if d[0] == c]
                st = stats[c]
                st["ref"] += len(r)
                st["test"] += len(t)
                if not r and not t:
                    continue
                matched_r, matched_t = set(), set()
                if r and t:
                    m = iou_matrix([d[2:] for d in r], [d[2:] for d in t])
                    ri, ti = linear_sum_assignment(-m)
                    for i, j in zip(ri, ti):
                        if m[i, j] > iou_thr:
                            matched_r.add(i)
                            matched_t.add(j)
                            st["matched"] += 1
                            st["score_diffs"].append(abs(r[i][1] - t[j][1]))
                            st["ious"].append(m[i, j])
                for i, d in enumerate(r):
                    if i not in matched_r:
                        best = float(iou_matrix([d[2:]], [x[2:] for x in t]).max()) if t else 0.0
                        failures.append(dict(side=f"only in {label_ref}", seq=seq, frame=fr, cls=CLASS_NAMES[c], score=d[1], best_iou=best,
                                             box=[round(v, 2) for v in d[2:]]))
                for j, d in enumerate(t):
                    if j not in matched_t:
                        best = float(iou_matrix([d[2:]], [x[2:] for x in r]).max()) if r else 0.0
                        failures.append(dict(side=f"only in {label_test}", seq=seq, frame=fr, cls=CLASS_NAMES[c], score=d[1], best_iou=best,
                                             box=[round(v, 2) for v in d[2:]]))

    def rate(num, den):
        return num / den if den else None

    def block(s):
        sd = np.array(s["score_diffs"]) if s["score_diffs"] else np.zeros(0)
        return dict(
            ref_total=s["ref"], test_total=s["test"], matched=s["matched"],
            ref_unmatched=s["ref"] - s["matched"], test_unmatched=s["test"] - s["matched"],
            match_rate_vs_ref=rate(s["matched"], s["ref"]), match_rate_vs_test=rate(s["matched"], s["test"]),
            score_diff_max=float(sd.max()) if sd.size else None, score_diff_mean=float(sd.mean()) if sd.size else None,
            matched_iou_min=float(min(s["ious"])) if s["ious"] else None)

    per_class = {CLASS_NAMES[c]: block(stats[c]) for c in CLASS_NAMES}
    tot = dict(ref=sum(s["ref"] for s in stats.values()), test=sum(s["test"] for s in stats.values()), matched=sum(s["matched"] for s in stats.values()),
               score_diffs=[x for s in stats.values() for x in s["score_diffs"]], ious=[x for s in stats.values() for x in s["ious"]])
    failures.sort(key=lambda f: -f["score"])
    return dict(frames_compared=frames_compared, overall=block(tot), per_class=per_class, labels=dict(ref=label_ref, test=label_test),
                iou_threshold=iou_thr, n_failures=len(failures), failures=failures[:max_failures])


def load_run(run_dir):
    run_dir = Path(run_dir)
    man = run_dir / "run_manifest.json"
    if not man.is_file():
        sys.exit(f"{man} not found: run ./build/mot_run first (this tool never runs C++)")
    manifest = json.loads(man.read_text())
    dets, frames = {}, {}
    for seq in manifest["sequences"]:
        p = run_dir / "detections" / f"{seq}.txt"
        if not p.is_file():
            sys.exit(f"missing {p}: the run must be configured with output.save_detections: true")
        dets[seq], _ = read_dets(p)
    return manifest, dets


def frame_lists(manifest, repo_root):
    out = {}
    for seq in manifest["sequences"]:
        files = sorted((repo_root / manifest["image_root"] / seq).glob("*.png"))
        if manifest.get("max_frames", 0) > 0:
            files = files[: manifest["max_frames"]]
        if not files:
            sys.exit(f"no images for sequence {seq} under {manifest['image_root']}")
        out[seq] = [int(f.stem) for f in files]
    return out


def print_report(title, res):
    o = res["overall"]
    print(f"== {title}")
    print(f"frames compared: {res['frames_compared']}   match rule: one-to-one per class, IoU > {res['iou_threshold']}")
    for name, b in list(res["per_class"].items()) + [("ALL", o)]:
        mr, mt = b["match_rate_vs_ref"], b["match_rate_vs_test"]
        sd = b["score_diff_max"]
        print(f"  {name:10s} {res['labels']['ref']}={b['ref_total']:6d} {res['labels']['test']}={b['test_total']:6d} matched={b['matched']:6d} "
              f"unmatched(ref/test)={b['ref_unmatched']}/{b['test_unmatched']} "
              f"rate/ref={'n/a' if mr is None else f'{mr:.4f}'} rate/test={'n/a' if mt is None else f'{mt:.4f}'} "
              f"score|diff| max={'n/a' if sd is None else f'{sd:.2e}'} mean={'n/a' if b['score_diff_mean'] is None else f'{b['score_diff_mean']:.2e}'}")
    if res["failures"]:
        print(f"  first {len(res['failures'])} of {res['n_failures']} unmatched boxes (highest score first):")
        for f in res["failures"]:
            print(f"    {f['side']:18s} seq {f['seq']} frame {f['frame']:4d} {f['cls']:10s} score {f['score']:.3f} best IoU with other side {f['best_iou']:.3f} box {f['box']}")


def verdict(res, min_rate):
    o = res["overall"]
    if o["ref_total"] + o["test_total"] == 0:
        return False, "no boxes on either side: nothing was compared (a run without samples is not a pass)"
    for side in ("match_rate_vs_ref", "match_rate_vs_test"):
        r = o[side]
        if r is None or r < min_rate:
            return False, f"{side} = {r} is below the required {min_rate}"
    return True, "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("python-vs-cpp")
    a.add_argument("--run", required=True, help="mot_run output directory (FP32 engine)")
    a.add_argument("--onnx", default="models/yolox_s.onnx")
    a.add_argument("--iou-thr", type=float, default=0.99)
    a.add_argument("--min-match-rate", type=float, default=0.995)
    a.add_argument("--json", help="summary path (default RUN/consistency_python_vs_cpp.json)")
    a.add_argument("--reuse-reference", action="store_true", help="reuse RUN/python_reference/*.txt when present")
    a.add_argument("--reference-dir", type=Path, help="independent reference output directory (default RUN/python_reference)")
    b = sub.add_parser("fp32-vs-fp16")
    b.add_argument("--fp32", required=True)
    b.add_argument("--fp16", required=True)
    b.add_argument("--iou-thr", type=float, default=0.99)
    b.add_argument("--min-match-rate", type=float, default=0.95)
    b.add_argument("--json", help="summary path (default FP16_DIR/consistency_fp32_vs_fp16.json)")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]

    if args.cmd == "python-vs-cpp":
        manifest, cpp = load_run(args.run)
        if manifest["source"] != "trt":
            sys.exit("the run was not produced by a TensorRT engine")
        if manifest["nms_method"] != "greedy" or manifest["nms_iou_type"] != "iou":
            sys.exit("the Python reference implements greedy IoU NMS only; use a run with nms_method greedy / nms_iou_type iou")
        frames = frame_lists(manifest, root)
        ref_dir = args.reference_dir or Path(args.run) / "python_reference"
        ref_dir.mkdir(parents=True, exist_ok=True)
        import cv2
        import ref_pipeline as rp
        sess = None
        ref = {}
        for seq, frs in frames.items():
            cache = ref_dir / f"{seq}.txt"
            if args.reuse_reference and cache.is_file():
                ref[seq], _ = read_dets(cache)
                continue
            if sess is None:
                sess = rp.make_session(root / args.onnx)
            lines = [f"# mot-det-cache v1 score_thr={manifest['score_thr']}"]
            ref[seq] = {}
            for fr in frs:
                img = cv2.imread(str(root / manifest["image_root"] / seq / f"{fr:06d}.png"), cv2.IMREAD_COLOR)
                if img is None:
                    sys.exit(f"cannot read frame {fr} of {seq}")
                dets = rp.detect_frame(sess, img, score_thr=manifest["score_thr"], nms_thr=manifest["nms_thr"],
                                       label_policy=manifest["label_policy"], max_det=manifest["max_det"])
                ref[seq][fr] = dets
                lines += [f"{fr} {c} {s:.7g} {x1:.4f} {y1:.4f} {x2:.4f} {y2:.4f}" for c, s, x1, y1, x2, y2 in dets]
            cache.write_text("\n".join(lines) + "\n")
            print(f"python reference: {seq} {len(frs)} frames", flush=True)
        res = compare(ref, cpp, frames, args.iou_thr, "python-onnxruntime", "cpp-tensorrt")
        res["engine"] = manifest["engine"]
        res["onnx"] = args.onnx
        print_report("Python ONNX Runtime full pipeline vs C++ TensorRT full pipeline", res)
        out = Path(args.json) if args.json else Path(args.run) / "consistency_python_vs_cpp.json"
        ok, why = verdict(res, args.min_match_rate)
    else:
        m32, d32 = load_run(args.fp32)
        m16, d16 = load_run(args.fp16)
        for k in ("source", "image_root", "frames", "sequences", "max_frames", "score_thr", "nms_thr", "nms_iou_type", "nms_method", "soft_sigma", "soft_score_thr", "label_policy", "max_det"):
            if m32[k] != m16[k]:
                sys.exit(f"the two runs differ in '{k}' ({m32[k]!r} vs {m16[k]!r}): not comparable")
        if m32["engine"] == m16["engine"]:
            sys.exit("both runs used the same engine file")
        frames = frame_lists(m32, root)
        res = compare(d32, d16, frames, args.iou_thr, "fp32", "fp16")
        res["engines"] = dict(fp32=m32["engine"], fp16=m16["engine"])
        print_report("C++ TensorRT FP32 vs C++ TensorRT FP16", res)
        out = Path(args.json) if args.json else Path(args.fp16) / "consistency_fp32_vs_fp16.json"
        ok, why = verdict(res, args.min_match_rate)
    res["min_match_rate_required"] = args.min_match_rate
    res["pass"] = ok
    res["verdict_reason"] = why
    out.write_text(json.dumps(res, indent=2))
    print(("PASS" if ok else "FAIL") + f": {why}   (summary: {out})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
