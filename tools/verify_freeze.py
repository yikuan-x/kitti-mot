#!/usr/bin/env python3
"""Verify every SHA-256 entry in a historical freeze record before a final evaluation.

The record is an integrity manifest, not a signature or proof of when selection happened.
"""
import argparse
import hashlib
import re
from pathlib import Path


def verify(record, root):
    entries = re.findall(r"^([0-9a-f]{64}) [ *](.+)$", record.read_text(), re.MULTILINE)
    if not entries:
        raise ValueError("freeze record has no SHA-256 entries")
    required = {"configs/final_eval.yaml", "models/yolox_s.onnx", "models/yolox_s_fp16.engine", "build/mot_run"}
    paths = [path for _, path in entries]
    if len(set(paths)) != len(paths) or not required.issubset(paths):
        raise ValueError("freeze record has duplicate paths or is missing required config/model/executable entries")
    mismatches = []
    for expected, relative in entries:
        path = root / relative
        if not path.is_file():
            mismatches.append(relative + " (missing)")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            mismatches.append(relative)
    if mismatches:
        raise ValueError("files changed after freeze: " + ", ".join(mismatches))
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, default=Path("outputs/final/FREEZE.txt"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        print(f"Freeze verified: {verify(args.record, args.root)} files")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Freeze verification failed: {error}\n")


if __name__ == "__main__":
    main()
