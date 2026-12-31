"""bsgs_test_variants.py
============================

Test different BSGS encoding pre-rotation variants to figure out what
the *correct* pre-rotation should be for the column-first input
packing.  Hypotheses tried:

  v0: ``(l % n1) * image_size``          (current C++ behaviour)
  v1: ``0`` (no pre-rotation)
  v2: ``(l // n1) * n1 * image_size``    (giant-step amount)
  v3: ``(l) * image_size``               (full rotation per diag)

For each variant we sweep delta W[h=0, r, c] with carefully chosen
values to see which deltas match expected V at every slot.
"""

import numpy as np
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsgs_simulator import (
    rot_left, pack_input_column_first, expected_v_slot_layout,
    bsgs as base_bsgs,
)


def encode_weight_pack_variant(W, packing_ind, slot_count, image_size, n1,
                                swap_pair, prerotate_fn):
    """Like ``encode_weight_pack`` but the per-half-block rotation amount is
    given by ``prerotate_fn(l, n1)`` instead of fixed ``(l%n1)*image_size``.
    """
    half_slot = slot_count // 2
    num_diag = slot_count // image_size // 2
    weight_height = W.shape[1]
    filter_w = W.shape[2]
    num_matrix_per_row = weight_height // num_diag
    num_matrix_per_col = filter_w // num_diag
    num_pt_per_l = num_matrix_per_row * num_diag * image_size // slot_count

    out = []
    h_low = 2 * packing_ind
    h_high = 2 * packing_ind + 1

    for col_ind in range(num_matrix_per_col):
        for l in range(num_diag):
            temp2 = []
            mats_for_this_l = [None] * num_pt_per_l
            mat_diag_index = 0
            matrix_flag = 0
            rot_units = prerotate_fn(l, n1)  # in image_size units
            rot_amount = rot_units * image_size
            for i in range(num_matrix_per_row):
                for j in range(num_diag):
                    if not swap_pair:
                        sel_low_head, sel_high_head = h_low, h_high
                    else:
                        sel_low_head, sel_high_head = h_high, h_low
                    if matrix_flag == 0:
                        h_use = sel_low_head
                    else:
                        h_use = sel_high_head
                    val = W[h_use, i * num_diag + j,
                            (j + l) % num_diag + col_ind * num_diag]
                    temp2.extend([val] * image_size)
                    if len(temp2) % half_slot == 0:
                        # std::rotate the half-block
                        end = len(temp2)
                        start = end - half_slot
                        sub = temp2[start:end]
                        if rot_amount > 0:
                            new_first_local = len(sub) - rot_amount
                            sub = sub[new_first_local:] + sub[:new_first_local]
                        temp2[start:end] = sub
                        matrix_flag = (matrix_flag + 1) % 2
                        if len(temp2) == slot_count:
                            slot_vec = np.array(temp2, dtype=np.float64)
                            if swap_pair:
                                slot_vec = np.concatenate(
                                    [slot_vec[half_slot:],
                                     slot_vec[:half_slot]])
                            mats_for_this_l[mat_diag_index] = slot_vec
                            mat_diag_index += 1
                            temp2 = []
            out.append(mats_for_this_l)
    return out


def run_variant(X, W, packing_idx, prerotate_fn, slot_count, image_size, n1,
                tag):
    L, D = X.shape
    num_heads, hidden, head_dim = W.shape
    num_diag = slot_count // image_size // 2
    n2 = num_diag // n1

    h_low = 2 * packing_idx
    h_high = 2 * packing_idx + 1
    V_full = np.zeros((num_heads, L, head_dim))
    for h in (h_low, h_high):
        V_full[h] = X @ W[h]
    expected = expected_v_slot_layout(V_full, (h_low, h_high), slot_count,
                                       image_size)

    w1 = encode_weight_pack_variant(W, packing_idx, slot_count, image_size, n1,
                                      False, prerotate_fn)
    w2 = encode_weight_pack_variant(W, packing_idx, slot_count, image_size, n1,
                                      True, prerotate_fn)
    cts = pack_input_column_first(X, slot_count, image_size)
    out = base_bsgs(cts, w1, w2, slot_count, image_size, n1, n2)
    diff = out - expected
    return {
        "tag": tag,
        "abs_max_expected": float(np.abs(expected).max()),
        "abs_max_out": float(np.abs(out).max()),
        "abs_max_diff": float(np.abs(diff).max()),
        "match": bool(np.allclose(out, expected, atol=1e-9)),
    }


def main():
    np.random.seed(0)
    L = 128
    D = 768
    num_heads = 12
    head_dim = 64
    slot_count = 16384
    image_size = L
    X = np.random.randn(L, D)

    variants = {
        "v0 (l%n1)*L": lambda l, n1: l % n1,
        "v1 zero":     lambda l, n1: 0,
        "v2 (l//n1)*n1*L": lambda l, n1: (l // n1) * n1,
        "v3 l*L":      lambda l, n1: l,
        "v4 -(l//n1)*n1 mod num_diag": lambda l, n1: (-(l // n1) * n1) % 64,
    }

    test_cases = [
        ("delta W[0,0,0]", 0, 0, 0),
        ("delta W[0,0,1]", 0, 0, 1),
        ("delta W[0,0,8]", 0, 0, 8),
        ("delta W[0,1,0]", 0, 1, 0),
        ("delta W[0,1,1]", 0, 1, 1),
        ("delta W[0,8,0]", 0, 8, 0),
        ("delta W[0,8,7]", 0, 8, 7),
        ("delta W[0,64,0]", 0, 64, 0),
        ("delta W[0,64,1]", 0, 64, 1),
        ("delta W[0,64,8]", 0, 64, 8),
    ]

    print(f"{'case':28s} {'variant':32s}  match  abs_max_diff")
    for name, h, r, c in test_cases:
        W = np.zeros((num_heads, D, head_dim))
        W[h, r, c] = 1.0
        for vname, fn in variants.items():
            res = run_variant(X, W, packing_idx=0, prerotate_fn=fn,
                              slot_count=slot_count, image_size=image_size,
                              n1=8, tag=vname)
            print(f"{name:28s} {vname:32s}  {'OK' if res['match'] else 'BAD':5s} "
                  f"{res['abs_max_diff']:.4f}")

    # full random
    W = np.random.randn(num_heads, D, head_dim) * 0.1
    print(f"\n{'full random':28s}")
    for vname, fn in variants.items():
        res = run_variant(X, W, packing_idx=0, prerotate_fn=fn,
                          slot_count=slot_count, image_size=image_size,
                          n1=8, tag=vname)
        print(f"{vname:32s}  {'OK' if res['match'] else 'BAD':5s} "
              f"abs_max_out={res['abs_max_out']:.3f} expected={res['abs_max_expected']:.3f} "
              f"diff={res['abs_max_diff']:.3f}")


if __name__ == "__main__":
    main()
