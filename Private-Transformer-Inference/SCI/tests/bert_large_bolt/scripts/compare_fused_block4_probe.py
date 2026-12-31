#!/usr/bin/env python3
import argparse
import math
import os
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


def stat(name: str, a: np.ndarray, b: np.ndarray) -> None:
    n = min(a.size, b.size)
    d = a[:n] - b[:n]
    ad = np.abs(d)
    rmse = math.sqrt(float(np.mean(d * d))) if n else float("nan")
    print(
        f"{name}\tcount={n}\trmse={rmse:.6f}\t"
        f"mean_abs={float(np.mean(ad)):.6f}\tp95={float(np.percentile(ad, 95)):.6f}\t"
        f"p99={float(np.percentile(ad, 99)):.6f}\tmax={float(np.max(ad)):.6f}\t"
        f"cnt_gt_0.3={int(np.sum(ad > 0.3))}"
    )
    if n:
        idx = np.argsort(-ad)[:8]
        for i in idx:
            print(
                f"  idx={int(i)} a={a[i]:.9f} b={b[i]:.9f} diff={d[i]:.9f}"
            )


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError("none of these files exist: " + ", ".join(map(str, paths)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--baseline-root", type=Path, default=None)
    args = ap.parse_args()

    root = args.root
    plain_dir = (root / "plain_secure_poly").resolve()
    plain = first_existing(
        [
            plain_dir / "L0_step4_INTERNAL_attention_res_diag_pre_Wo_scaled.txt",
            plain_dir / "L0_step4_INTERNAL_attention_res_diag_pre_Wo.txt",
            plain_dir / "L0_step4_attention_res_diag_pre_Wo_scaled.txt",
        ]
    )
    result = root / "block4_result" / "block4_step4_result_0.txt"
    print(f"root={root}")
    print(f"plain={plain}")
    stat("result_vs_plain", load_vec(result), load_vec(plain))

    if args.baseline_root:
        base_result = args.baseline_root / "block4_result" / "block4_step4_result_0.txt"
        if base_result.exists():
            stat("result_vs_baseline_result", load_vec(result), load_vec(base_result))
        for t in (1, 2, 5):
            for tag in (
                f"block4_step4_prod_acc_t{t}_before_reduce.txt",
                f"block4_step4_head_acc_t{t}.txt",
            ):
                a = root / "block4_stage" / tag
                b = args.baseline_root / "block4_stage" / tag
                if a.exists() and b.exists():
                    stat(f"{tag}_vs_baseline", load_vec(a), load_vec(b))


if __name__ == "__main__":
    main()
