#!/usr/bin/env python3
"""Markdown tables from outputs/exp/results.jsonl (one row per experiment).

  python tools/make_results_table.py outputs/exp/results.jsonl [--prefix nms_] [--md out.md]
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.results.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r["name"].startswith(args.prefix)]
    hdr = "| experiment | overrides | Car AP50 | Ped AP50 | Car HOTA | Car AssA | Car IDSW | Car IDF1 | Ped HOTA | Ped AssA | Ped IDSW | Ped IDF1 | dets/frame |"
    out = [hdr, "|" + "---|" * 13]
    for r in rows:
        c, p = r.get("car"), r.get("pedestrian")
        f = lambda d, k, fmt="{:.2f}": fmt.format(d[k]) if d else "-"
        out.append(f"| {r['name']} | {' '.join(o for o in r['overrides'] if not o.startswith('run_id')) or '(base)'} | {r['AP50_trackeval_rules']['Car']:.2f} | "
                   f"{r['AP50_trackeval_rules']['Pedestrian']:.2f} | {f(c, 'HOTA')} | {f(c, 'AssA')} | {f(c, 'IDSW', '{}')} | {f(c, 'IDF1')} | "
                   f"{f(p, 'HOTA')} | {f(p, 'AssA')} | {f(p, 'IDSW', '{}')} | {f(p, 'IDF1')} | {r['detections_per_frame']:.2f} |")
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
