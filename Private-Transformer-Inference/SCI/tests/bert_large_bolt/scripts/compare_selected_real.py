#!/usr/bin/env python3
from __future__ import annotations

import math
import pathlib
import sys

import numpy as np


DEFAULT_SIGNALS = [
    "L0_step4_OUT_x_flat_avg.txt",
    "L0_step4_OUT_sigma_flat.txt",
    "L0_step5_OUT_x_flat_avg.txt",
    "L0_step5_OUT_sigma_flat.txt",
    "L0_step6_OUT_x_array.txt",
    "L0_step7_OUT_post_gelu.txt",
    "L0_step8_OUT_ffn2.txt",
    "L0_step8_OUT_x_flat_avg.txt",
    "L0_step8_OUT_sigma_flat.txt",
]


def read_vec(path: pathlib.Path) -> np.ndarray:
    vals = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        vals.append(float(line.split()[0]))
    return np.asarray(vals, dtype=np.float64)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("usage: compare_selected_real.py SECURE_DIR REF_DIR [signals...]")
    secure_dir = pathlib.Path(sys.argv[1]).resolve()
    ref_dir = pathlib.Path(sys.argv[2]).resolve()
    signals = sys.argv[3:] or DEFAULT_SIGNALS
    print("| signal | n | secure_abs | ref_abs | max_abs | rmse | mean_abs | corr |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name in signals:
        sp = secure_dir / name
        rp = ref_dir / name
        if not sp.exists() or not rp.exists():
            print(f"| {name} | missing | | | | | | |")
            continue
        s = read_vec(sp)
        r = read_vec(rp)
        n = min(s.size, r.size)
        s = s[:n]
        r = r[:n]
        d = s - r
        print(
            f"| {name} | {n} | {np.max(np.abs(s)):.6g} | "
            f"{np.max(np.abs(r)):.6g} | {np.max(np.abs(d)):.6g} | "
            f"{math.sqrt(float(np.mean(d * d))):.6g} | "
            f"{np.mean(np.abs(d)):.6g} | {corr(s, r):.6g} |"
        )


if __name__ == "__main__":
    main()
