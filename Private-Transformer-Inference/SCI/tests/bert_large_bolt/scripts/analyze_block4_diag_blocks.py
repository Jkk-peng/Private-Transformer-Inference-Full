#!/usr/bin/env python3
import csv
import math
import pathlib
import sys

import numpy as np

SEQ_LEN = 128
HEADS = 12
HEAD_DIM = 64
SLOT = 16384


def load_values(path: pathlib.Path) -> np.ndarray:
    vals = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals.append(float(line))
    return np.asarray(vals, dtype=np.float64)


def row_major_from_feature_slots(slots: np.ndarray) -> np.ndarray:
    blocks_per_ct = SLOT // SEQ_LEN
    out = np.zeros((SEQ_LEN, HEADS * HEAD_DIM), dtype=np.float64)
    for col in range(HEADS * HEAD_DIM):
        ct = col // blocks_per_ct
        block = col % blocks_per_ct
        base = ct * SLOT + block * SEQ_LEN
        out[:, col] = slots[base:base + SEQ_LEN]
    return out


def stats(a: np.ndarray, b: np.ndarray):
    n = min(a.size, b.size)
    a = a[:n]
    b = b[:n]
    da = a - a.mean()
    db = b - b.mean()
    denom = math.sqrt(float(np.dot(da, da) * np.dot(db, db)))
    corr = float(np.dot(da, db) / denom) if denom > 0 else float("nan")
    diff = a - b
    return {
        "corr": corr,
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "max_abs": float(np.max(np.abs(diff))),
        "secure_abs_max": float(np.max(np.abs(a))),
        "plain_abs_max": float(np.max(np.abs(b))),
        "secure_mean": float(np.mean(a)),
        "plain_mean": float(np.mean(b)),
        "n": n,
    }


def infer_prewo_ratio(root: pathlib.Path, attention: np.ndarray) -> float:
    diag_scaled = load_values(root / "plain_deg4" / "L0_step4_INTERNAL_attention_res_diag_pre_Wo_scaled.txt")
    blocks_per_ct = SLOT // SEQ_LEN
    raw_first = []
    for global_block in range(blocks_per_ct):
        t = global_block // HEADS
        head = global_block % HEADS
        for row in range(SEQ_LEN):
            col = (row + t) % SEQ_LEN
            if col < HEAD_DIM:
                raw_first.append(attention[row, head * HEAD_DIM + col])
            else:
                raw_first.append(0.0)
    raw_first = np.asarray(raw_first, dtype=np.float64)
    nz = np.abs(raw_first) > 1e-12
    if np.any(nz):
        return float(np.median(diag_scaled[:raw_first.size][nz] / raw_first[nz]))
    return 1.0


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: analyze_block4_diag_blocks.py RUN_ROOT VARIANT")
    root = pathlib.Path(sys.argv[1])
    variant = sys.argv[2]
    attention = row_major_from_feature_slots(
        load_values(root / "plain_deg4" / "L0_step4_INTERNAL_attention_res.txt"))
    ratio = infer_prewo_ratio(root, attention)
    attention_scaled = attention * ratio
    secure = load_values(root / variant / "block4_result" / "block4_step4_result_0.txt")
    blocks_per_ct = SLOT // SEQ_LEN
    rows = []
    for global_block in range(blocks_per_ct):
        t = global_block // HEADS
        head = global_block % HEADS
        if t >= SEQ_LEN:
            continue
        base = global_block * SEQ_LEN
        sec = secure[base:base + SEQ_LEN]
        ref = np.zeros(SEQ_LEN, dtype=np.float64)
        for row in range(SEQ_LEN):
            col = (row + t) % SEQ_LEN
            if col < HEAD_DIM:
                ref[row] = attention_scaled[row, head * HEAD_DIM + col]
        row_stats = stats(sec, ref)
        row_stats.update({"global_block": global_block, "t": t, "head": head})
        rows.append(row_stats)
    out = root / f"block4_diag_block_stats_{variant}.csv"
    with out.open("w", newline="") as f:
        fieldnames = ["global_block", "t", "head", "corr", "rmse", "max_abs",
                      "secure_abs_max", "plain_abs_max", "secure_mean",
                      "plain_mean", "n"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(out)
    for row in sorted(rows, key=lambda r: (r["corr"], -r["rmse"]))[:12]:
        print(row)


if __name__ == "__main__":
    main()
