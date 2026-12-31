#!/usr/bin/env python3
import csv
import math
import pathlib
import sys

import numpy as np

SEQ_LEN = 128
HEADS = 12
VIRTUAL_HEADS = 16
HEAD_DIM = 64
D_PAD = 128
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


def concat_prefix(dir_path: pathlib.Path, prefix: str, count: int) -> np.ndarray:
    parts = []
    for i in range(count):
        parts.append(load_values(dir_path / f"{prefix}_{i}.txt"))
    return np.concatenate(parts)


def corr_rmse(a: np.ndarray, b: np.ndarray):
    n = min(a.size, b.size)
    a = a[:n]
    b = b[:n]
    if n == 0:
        return {
            "n": 0,
            "corr": float("nan"),
            "rmse": float("nan"),
            "max_abs": float("nan"),
            "mean_abs": float("nan"),
            "a_abs_max": float("nan"),
            "b_abs_max": float("nan"),
        }
    da = a - a.mean()
    db = b - b.mean()
    denom = math.sqrt(float(np.dot(da, da) * np.dot(db, db)))
    diff = a - b
    return {
        "n": n,
        "corr": float(np.dot(da, db) / denom) if denom > 0 else float("nan"),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "max_abs": float(np.max(np.abs(diff))),
        "mean_abs": float(np.mean(np.abs(diff))),
        "a_abs_max": float(np.max(np.abs(a))),
        "b_abs_max": float(np.max(np.abs(b))),
    }


def unpack_mhp_inputs(slots: np.ndarray, for_v: bool) -> np.ndarray:
    blocks_per_ct = SLOT // SEQ_LEN
    cts = slots.size // SLOT
    if for_v:
        out = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    else:
        out = np.zeros((HEADS, SEQ_LEN, SEQ_LEN), dtype=np.float64)
    for ct in range(cts):
        ct_base = ct * SLOT
        for block in range(blocks_per_ct):
            global_block = ct * blocks_per_ct + block
            k = global_block // VIRTUAL_HEADS
            head = global_block % VIRTUAL_HEADS
            if head >= HEADS or k >= SEQ_LEN:
                continue
            base = ct_base + block * SEQ_LEN
            lane = slots[base:base + SEQ_LEN]
            if for_v:
                out[head, k, :] = lane[:HEAD_DIM]
            else:
                out[head, :, k] = lane[:SEQ_LEN]
    return out


def pack_diag(att: np.ndarray) -> np.ndarray:
    blocks_per_ct = SLOT // SEQ_LEN
    total_blocks = SEQ_LEN * HEADS
    out = np.zeros(((total_blocks + blocks_per_ct - 1) // blocks_per_ct) * SLOT,
                   dtype=np.float64)
    for t in range(SEQ_LEN):
        for head in range(HEADS):
            global_block = t * HEADS + head
            ct = global_block // blocks_per_ct
            block = global_block % blocks_per_ct
            base = ct * SLOT + block * SEQ_LEN
            for row in range(SEQ_LEN):
                col = (row + t) % SEQ_LEN
                if col < HEAD_DIM:
                    out[base + row] = att[head, row, col]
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


def infer_prewo_ratio(root: pathlib.Path, plain_att: np.ndarray) -> float:
    scaled = load_values(
        root / "plain_deg4" / "L0_step4_INTERNAL_attention_res_diag_pre_Wo_scaled.txt")
    att_h = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    for h in range(HEADS):
        att_h[h] = plain_att[:, h * HEAD_DIM:(h + 1) * HEAD_DIM]
    raw = pack_diag(att_h)[:scaled.size]
    nz = np.abs(raw) > 1e-12
    if not np.any(nz):
        return 1.0
    return float(np.median(scaled[nz] / raw[nz]))


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: simulate_block4_from_secure_inputs.py RUN_ROOT VARIANT")
    root = pathlib.Path(sys.argv[1])
    variant = sys.argv[2]
    vroot = root / variant

    input_dir = vroot / "block4_inputs"
    secure_s_slots = concat_prefix(input_dir, "block4_mpc2ckks_softmax_input", 16)
    secure_v_slots = concat_prefix(input_dir, "block4_mpc2ckks_v_input", 16)
    secure_s = unpack_mhp_inputs(secure_s_slots, for_v=False)
    secure_v = unpack_mhp_inputs(secure_v_slots, for_v=True)
    secure_att = np.einsum("hrk,hkd->hrd", secure_s, secure_v, optimize=True)
    secure_diag = pack_diag(secure_att)

    he_diag = load_values(vroot / "block4_result" / "block4_step4_result_0.txt")
    plain_att_slots = load_values(root / "plain_deg4" / "L0_step4_INTERNAL_attention_res.txt")
    plain_att_row = row_major_from_feature_slots(plain_att_slots)
    ratio = infer_prewo_ratio(root, plain_att_row)
    plain_att = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    for h in range(HEADS):
        plain_att[h] = plain_att_row[:, h * HEAD_DIM:(h + 1) * HEAD_DIM] * ratio
    plain_diag = pack_diag(plain_att)

    rows = [
        {
            "comparison": "he_diag_vs_secure_input_sim",
            **corr_rmse(he_diag, secure_diag[:he_diag.size]),
        },
        {
            "comparison": "secure_input_sim_vs_plain_scaled",
            **corr_rmse(secure_diag[:he_diag.size], plain_diag[:he_diag.size]),
        },
        {
            "comparison": "he_diag_vs_plain_scaled",
            **corr_rmse(he_diag, plain_diag[:he_diag.size]),
        },
    ]
    out = root / f"block4_secure_input_sim_{variant}.csv"
    with out.open("w", newline="") as f:
        fieldnames = ["comparison", "n", "corr", "rmse", "max_abs",
                      "mean_abs", "a_abs_max", "b_abs_max"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(out)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
