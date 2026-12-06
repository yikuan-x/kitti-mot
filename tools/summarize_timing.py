#!/usr/bin/env python3
"""Stage latency table for one or more mot_run directories (reads timing_frames.csv + timing_summary.json).

  python tools/summarize_timing.py outputs/final_val outputs/consistency_fp16 [--md out.md]

Definitions (also written to timing_summary.json by mot_run):
  * image_load, preprocess, postprocess, tracking, write_and_visualize: monotonic CPU clock, per frame;
  * h2d / enqueue(+GPU execution) / d2h: CUDA events on the engine's stream (one warm-up of N frames is not recorded);
  * frame_total: wall clock of the whole per-frame loop body;
  * end-to-end FPS = frames / wall seconds of the whole frame loop (engine load and warm-up excluded);
  * 1000/p50 and 1000/p95 are latency reciprocals of frame_total -- a different statistic from the end-to-end FPS;
  * "excluding image load" subtracts the PNG read + decode time of each frame (it depends on the storage behind the bind mount).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

COLS = [("image_load", "load_ms"), ("preprocess", "preprocess_ms"), ("h2d (GPU event)", "h2d_ms"), ("enqueue+GPU exec (event)", "infer_ms"),
        ("d2h (GPU event)", "d2h_ms"), ("decode+NMS", "postprocess_ms"), ("tracking", "tracking_ms"), ("write/visualise", "write_ms"), ("frame total", "total_ms")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    out = []
    for run in args.runs:
        meta = json.loads((run / "timing_summary.json").read_text())
        rows = list(csv.DictReader(open(run / "timing_frames.csv")))
        data = {k: np.array([float(r[k]) for r in rows]) for _, k in COLS}
        n = len(rows)
        out.append(f"### {run.name}  ({n} frames, {meta.get('gpu', 'no GPU')}, TensorRT {meta.get('tensorrt', '-')}, engine {Path(meta.get('engine', '-')).name}, video {'on' if meta['video_enabled'] else 'off'})")
        out.append("")
        out.append("| stage | mean ms | p50 ms | p95 ms |")
        out.append("|---|---:|---:|---:|")
        for name, k in COLS:
            v = data[k]
            out.append(f"| {name} | {v.mean():.3f} | {np.percentile(v, 50):.3f} | {np.percentile(v, 95):.3f} |")
        tot = data["total_ms"]
        noload = tot - data["load_ms"]
        out.append("")
        out.append(f"* end-to-end FPS (frames / loop wall time): **{meta['end_to_end_fps']:.2f}** ({meta['wall_seconds']:.1f} s)")
        out.append(f"* 1000/p50(frame total) = {1000 / np.percentile(tot, 50):.2f}, 1000/p95 = {1000 / np.percentile(tot, 95):.2f} (latency reciprocals, not throughput)")
        out.append(f"* excluding image load: FPS {n / (noload.sum() / 1000):.2f}, 1000/p50 = {1000 / np.percentile(noload, 50):.2f}, 1000/p95 = {1000 / np.percentile(noload, 95):.2f}")
        out.append("")
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
