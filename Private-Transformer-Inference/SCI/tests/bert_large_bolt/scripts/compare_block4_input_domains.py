#!/usr/bin/env python3
import math
import pathlib
import sys

import numpy as np

SEQ_LEN = 128
HEADS = 12
VIRTUAL_HEADS = 16
HEAD_DIM = 64
SLOT = 16384


def load_values(path: pathlib.Path) -> np.ndarray:
    vals = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                vals.append(float(line))
    return np.asarray(vals, dtype=np.float64)


def concat_prefix(dir_path: pathlib.Path, prefix: str, count: int = 16) -> np.ndarray:
    return np.concatenate(
        [load_values(dir_path / f"{prefix}_{i}.txt") for i in range(count)]
    )


def unpack_mhp(slots: np.ndarray, for_v: bool) -> np.ndarray:
    blocks_per_ct = SLOT // SEQ_LEN
    cts = slots.size // SLOT
    width = HEAD_DIM if for_v else SEQ_LEN
    out = np.zeros((HEADS, SEQ_LEN, width), dtype=np.float64)
    for ct in range(cts):
        ct_base = ct * SLOT
        for block in range(blocks_per_ct):
            global_block = ct * blocks_per_ct + block
            k = global_block // VIRTUAL_HEADS
            head = global_block % VIRTUAL_HEADS
            if head >= HEADS or k >= SEQ_LEN:
                continue
            lane = slots[ct_base + block * SEQ_LEN:ct_base + (block + 1) * SEQ_LEN]
            if for_v:
                out[head, k, :] = lane[:HEAD_DIM]
            else:
                out[head, :, k] = lane[:SEQ_LEN]
    return out


def feature_slots_to_mat(slots: np.ndarray, cols: int = HEADS * HEAD_DIM) -> np.ndarray:
    blocks_per_ct = SLOT // SEQ_LEN
    out = np.zeros((SEQ_LEN, cols), dtype=np.float64)
    for col in range(cols):
        ct = col // blocks_per_ct
        block = col % blocks_per_ct
        base = ct * SLOT + block * SEQ_LEN
        out[:, col] = slots[base:base + SEQ_LEN]
    return out


def pack_diag(att: np.ndarray) -> np.ndarray:
    blocks_per_ct = SLOT // SEQ_LEN
    total_blocks = SEQ_LEN * HEADS
    out = np.zeros(
        ((total_blocks + blocks_per_ct - 1) // blocks_per_ct) * SLOT,
        dtype=np.float64,
    )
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


def stats(name: str, a: np.ndarray, b: np.ndarray):
    a = a.reshape(-1)
    b = b.reshape(-1)
    n = min(a.size, b.size)
    a = a[:n]
    b = b[:n]
    diff = a - b
    da = a - a.mean()
    db = b - b.mean()
    denom = math.sqrt(float(np.dot(da, da) * np.dot(db, db)))
    nz = np.abs(b) > 1e-12
    return {
        "name": name,
        "n": n,
        "corr": float(np.dot(da, db) / denom) if denom > 0 else float("nan"),
        "rmse": float(np.sqrt(np.mean(diff * diff))),
        "max_abs": float(np.max(np.abs(diff))),
        "mean_abs": float(np.mean(np.abs(diff))),
        "a_abs_max": float(np.max(np.abs(a))),
        "b_abs_max": float(np.max(np.abs(b))),
        "median_ratio_a_over_b": float(np.median(a[nz] / b[nz])) if np.any(nz) else float("nan"),
    }


def print_stats(row):
    print(
        f"{row['name']}: corr={row['corr']:.9f} rmse={row['rmse']:.9g} "
        f"max_abs={row['max_abs']:.9g} mean_abs={row['mean_abs']:.9g} "
        f"a_abs_max={row['a_abs_max']:.9g} b_abs_max={row['b_abs_max']:.9g} "
        f"median_ratio={row['median_ratio_a_over_b']:.9g}"
    )


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_block4_input_domains.py RUN_ROOT VARIANT")
    root = pathlib.Path(sys.argv[1])
    variant = sys.argv[2]
    vroot = root / variant
    plain = root / "plain_deg4"

    sec_s = unpack_mhp(
        concat_prefix(vroot / "block4_inputs", "block4_mpc2ckks_softmax_input"),
        for_v=False,
    )
    sec_v = unpack_mhp(
        concat_prefix(vroot / "block4_inputs", "block4_mpc2ckks_v_input"),
        for_v=True,
    )

    plain_s = load_values(plain / "L0_step3_OUT_softmax_qk_.txt").reshape(
        HEADS, SEQ_LEN, SEQ_LEN
    )
    plain_v_slots = load_values(plain / "L0_step2_OUT_packed_V.txt")
    plain_v_mat = feature_slots_to_mat(plain_v_slots)
    plain_v = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    for head in range(HEADS):
        plain_v[head] = plain_v_mat[:, head * HEAD_DIM:(head + 1) * HEAD_DIM]

    sec_att = np.einsum("hrk,hkd->hrd", sec_s, sec_v, optimize=True)
    plain_att_raw = np.einsum("hrk,hkd->hrd", plain_s, plain_v, optimize=True)

    pre_slots = load_values(plain / "L0_step4_INTERNAL_attention_res_colhead_pre_Wo_scaled.txt")
    pre_mat = feature_slots_to_mat(pre_slots)
    plain_pre = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    for head in range(HEADS):
        plain_pre[head] = pre_mat[:, head * HEAD_DIM:(head + 1) * HEAD_DIM]

    he_diag = load_values(vroot / "block4_result" / "block4_step4_result_0.txt")
    rows = [
        stats("softmax secure_input vs plain", sec_s, plain_s),
        stats("V secure_input vs plain", sec_v, plain_v),
        stats("attention secure_input_sim vs plain raw", sec_att, plain_att_raw),
        stats("attention secure_input_sim vs plain pre_Wo_scaled", sec_att, plain_pre),
        stats("HE diag result vs secure_input_sim diag", he_diag, pack_diag(sec_att)),
        stats("HE diag result vs plain pre_Wo_scaled diag", he_diag, pack_diag(plain_pre)),
    ]
    for row in rows:
        print_stats(row)


if __name__ == "__main__":
    main()
