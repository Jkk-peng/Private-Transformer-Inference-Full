#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

import numpy as np


def load_vec(path: Path) -> np.ndarray:
    vals = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals.append(float(line))
    return np.asarray(vals, dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--t", type=int, required=True)
    ap.add_argument("--slots", type=int, nargs="+", required=True)
    args = ap.parse_args()

    stage = args.root / "block4_stage"
    pat = re.compile(rf"block4_step4_prod_ci(\d+)_t{args.t}\.txt$")
    items = []
    for path in stage.glob(f"block4_step4_prod_ci*_t{args.t}.txt"):
        m = pat.match(path.name)
        if m:
            items.append((int(m.group(1)), path))
    items.sort()
    if not items:
        raise SystemExit(f"no prod_ci dumps for t={args.t} under {stage}")

    print(f"root={args.root}")
    print(f"t={args.t} prod_ci_count={len(items)}")
    for slot in args.slots:
        rows = []
        total = 0.0
        for ci, path in items:
            v = load_vec(path)
            val = float(v[slot])
            total += val
            rows.append((abs(val), ci, val))
        rows.sort(reverse=True)
        print(f"slot={slot} sum_ci={total:.9f}")
        for _, ci, val in rows[:12]:
            print(f"  ci={ci:02d} val={val:.9f}")


if __name__ == "__main__":
    main()
