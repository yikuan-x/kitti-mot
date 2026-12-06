#!/usr/bin/env python3
"""Randomised cross-check of the C++ Hungarian implementation against scipy.optimize.linear_sum_assignment.

The C++ side is the `hungarian_cli` binary (reads matrices on stdin). The comparison is on the TOTAL COST,
pair count and one-to-one validity -- equal-cost optima are not unique, so indices are not compared.
Exit code 0 only if every case agrees within --tol and at least one case was actually compared.
"""
import argparse
import subprocess
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment


def make_cases(n_random, seed):
    rng = np.random.default_rng(seed)
    cases = [("course anti-greedy example", np.array([[0.20, 0.35], [0.25, 0.75]]), 0.60)]
    cases += [
        ("1xN", rng.random((1, 9)), None), ("Nx1", rng.random((9, 1)), None), ("1x1", rng.random((1, 1)), None),
        ("zeros 6x6", np.zeros((6, 6)), None), ("zeros 3x7", np.zeros((3, 7)), None), ("zeros 7x3", np.zeros((7, 3)), None),
        ("constant 5x5", np.full((5, 5), 0.5), None), ("extreme ratio 2x80", rng.random((2, 80)), None),
        ("extreme ratio 80x2", rng.random((80, 2)), None), ("extreme ratio 1x200", rng.random((1, 200)), None),
        ("negative costs", rng.random((6, 8)) - 0.5, None),
    ]
    for i in range(n_random):
        r, c = int(rng.integers(1, 41)), int(rng.integers(1, 41))
        kind = i % 4
        if kind == 0:
            m = rng.random((r, c))
        elif kind == 1:
            m = rng.integers(0, 4, (r, c)) * 0.25            # many duplicate costs
        elif kind == 2:
            m = 1.0 - rng.random((r, c)) ** 3                  # IoU-like: many costs near 1
        else:
            m = np.where(rng.random((r, c)) < 0.7, 1.0, rng.random((r, c)))  # sparse overlaps: lots of 1.0 ties
        cases.append((f"random {i} {r}x{c} kind{kind}", m, None))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--cases", type=int, default=400)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--tol", type=float, default=1e-9)
    args = ap.parse_args()

    cases = make_cases(args.cases, args.seed)
    stdin = [str(len(cases))]
    for _, m, _ in cases:
        stdin.append(f"{m.shape[0]} {m.shape[1]}")
        stdin.append(" ".join(repr(float(x)) for x in m.ravel()))
    proc = subprocess.run([args.cli], input="\n".join(stdin) + "\n", capture_output=True, text=True)
    if proc.returncode != 0:
        print("hungarian_cli failed:", proc.stderr, file=sys.stderr)
        return 1
    lines = proc.stdout.strip().splitlines()
    if len(lines) != len(cases):
        print(f"expected {len(cases)} result lines, got {len(lines)}", file=sys.stderr)
        return 1
    bad = 0
    for (name, m, expected), line in zip(cases, lines):
        parts = line.split()
        total, npairs = float(parts[0]), int(parts[1])
        pairs = [tuple(map(int, p.split(":"))) for p in parts[2:]]
        r, c = linear_sum_assignment(m)
        ref = float(m[r, c].sum())
        ok = abs(total - ref) <= args.tol and npairs == len(r) == min(m.shape) and len(pairs) == npairs
        ok = ok and len({p[0] for p in pairs}) == npairs and len({p[1] for p in pairs}) == npairs
        ok = ok and abs(sum(m[a, b] for a, b in pairs) - total) <= args.tol          # reported cost is the cost of the pairs
        ok = ok and all(0 <= a < m.shape[0] and 0 <= b < m.shape[1] for a, b in pairs)
        if expected is not None:
            ok = ok and abs(total - expected) <= 1e-12
        if not ok:
            bad += 1
            print(f"MISMATCH {name}: cpp={total!r} scipy={ref!r} pairs={npairs}/{len(r)}")
    print(f"compared {len(cases)} cases (seed {args.seed}), mismatches: {bad}")
    return 0 if bad == 0 and len(cases) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
