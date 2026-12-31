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


def corr_rmse(a: np.ndarray, b: np.ndarray):
    n = min(a.size, b.size)
    a = a[:n]
    b = b[:n]
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    da = a - a.mean()
    db = b - b.mean()
    denom = math.sqrt(float(np.dot(da, da) * np.dot(db, db)))
    corr = float(np.dot(da, db) / denom) if denom > 0 else float("nan")
    diff = a - b
    return corr, float(np.sqrt(np.mean(diff * diff))), float(np.max(np.abs(diff))), n


def pack_diag(attention_res: np.ndarray, sign: int, offset: int) -> np.ndarray:
    blocks_per_ct = SLOT // SEQ_LEN
    total_blocks = HEADS * SEQ_LEN
    out = np.zeros(((total_blocks + blocks_per_ct - 1) // blocks_per_ct) * SLOT,
                   dtype=np.float64)
    for t in range(SEQ_LEN):
        for head in range(HEADS):
            global_block = t * HEADS + head
            ct = global_block // blocks_per_ct
            block = global_block % blocks_per_ct
            base = ct * SLOT + block * SEQ_LEN
            for row in range(SEQ_LEN):
                col = (row + sign * t + offset) % SEQ_LEN
                if col < HEAD_DIM:
                    out[base + row] = attention_res[row, head * HEAD_DIM + col]
    return out


def row_major_from_feature_slots(slots: np.ndarray) -> np.ndarray:
    blocks_per_ct = SLOT // SEQ_LEN
    out = np.zeros((SEQ_LEN, HEADS * HEAD_DIM), dtype=np.float64)
    for col in range(HEADS * HEAD_DIM):
        ct = col // blocks_per_ct
        block = col % blocks_per_ct
        base = ct * SLOT + block * SEQ_LEN
        out[:, col] = slots[base:base + SEQ_LEN]
    return out


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: scan_block4_diag_layout.py RUN_ROOT VARIANT plain_scaled|plain_raw")
    root = pathlib.Path(sys.argv[1])
    variant = sys.argv[2]
    mode = sys.argv[3]
    if mode == "plain_scaled":
        plain_path = root / "plain_deg4" / "L0_step4_INTERNAL_attention_res.txt"
        scale_path = root / "plain_deg4" / "L0_step4_INTERNAL_attention_res_diag_pre_Wo_scaled.txt"
        # Use the already scaled diagonal file only for baseline; the scan
        # needs row-major attention_res to test alternative diagonal formulas.
        plain_matrix = row_major_from_feature_slots(load_values(plain_path))
        # The pre-Wo scale is constant for this sample/layer. Infer it from
        # the ratio of the two existing references to avoid duplicating
        # quantization metadata parsing here.
        raw_diag = pack_diag(plain_matrix, +1, 0)
        scaled_diag = load_values(scale_path)
        nz = np.abs(raw_diag[:scaled_diag.size]) > 1e-12
        ratio = 1.0
        if np.any(nz):
            ratio = float(np.median(scaled_diag[nz] / raw_diag[:scaled_diag.size][nz]))
        plain_matrix = plain_matrix * ratio
    elif mode == "plain_raw":
        plain_path = root / "plain_deg4" / "L0_step4_INTERNAL_attention_res.txt"
        plain_matrix = row_major_from_feature_slots(load_values(plain_path))
    else:
        raise SystemExit("mode must be plain_scaled or plain_raw")

    secure = load_values(root / variant / "block4_result" / "block4_step4_result_0.txt")
    rows = []
    for sign in (+1, -1):
        for offset in range(SEQ_LEN):
            ref = pack_diag(plain_matrix, sign, offset)
            corr, rmse, max_abs, n = corr_rmse(secure, ref)
            rows.append({
                "sign": sign,
                "offset": offset,
                "corr": corr,
                "rmse": rmse,
                "max_abs": max_abs,
                "n": n,
            })
    rows.sort(key=lambda r: (-(r["corr"] if math.isfinite(r["corr"]) else -1e9), r["rmse"]))
    out = root / f"block4_diag_layout_scan_{variant}_{mode}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sign", "offset", "corr", "rmse", "max_abs", "n"])
        w.writeheader()
        w.writerows(rows)
    print(out)
    for row in rows[:10]:
        print(row)


if __name__ == "__main__":
    main()
