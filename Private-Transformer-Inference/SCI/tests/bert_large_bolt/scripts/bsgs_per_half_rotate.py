"""bsgs_per_half_rotate.py
================================

Test hypothesis: the CKKS-port BSGS is broken because it uses
``rotate_vector`` (global cyclic 1D shift across all ``slot_count``
slots) where the BFV BOLT reference uses ``rotate_rows``
(rotate-within-each-of-the-two-batch-rows, i.e. independent rotation
of lower and upper halves).

Concretely BFV's ``rotate_rows(ct, k)`` is:
    new[s] = old[s_half_start + (s_local + k) mod half_slot]
where s_half_start = 0 for s in lower half, half_slot for upper half.

CKKS's ``rotate_vector(ct, k)`` is:
    new[s] = old[(s + k) mod slot_count]

These differ when ``k % half_slot != 0``: rotation that crosses the
half boundary "leaks" content between the two heads.

If this hypothesis is correct, swapping the BSGS rotations from
``rotate_vector`` to a per-half implementation should make all delta
tests pass.
"""

import numpy as np
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bsgs_simulator import (
    rot_left, pack_input_column_first, expected_v_slot_layout,
    encode_weight_pack,
)


def rot_per_half(a: np.ndarray, k: int, half_slot: int) -> np.ndarray:
    """Rotate within each half independently (matches BFV ``rotate_rows``)."""
    out = a.copy()
    lo = a[:half_slot]
    hi = a[half_slot:]
    out[:half_slot] = rot_left(lo, k)
    out[half_slot:] = rot_left(hi, k)
    return out


def bsgs_per_half(cts, w1_pack, w2_pack, slot_count, image_size, n1, n2):
    """BSGS using per-half rotation for the input baby-step rotations
    AND for the giant-step rotations.  ``swap-halves`` is still done with
    a global rotate by ``half_slot``."""
    half_slot = slot_count // 2
    num_diag = slot_count // image_size // 2
    cts_size = len(cts)

    rotatedIR = [[None] * (2 * n1) for _ in range(cts_size)]
    for ct_i in range(cts_size):
        for j_inner in range(n1):
            if j_inner == 0:
                base = cts[ct_i].copy()
            else:
                # PER-HALF rotation by (num_diag - j_inner)*image_size
                base = rot_per_half(cts[ct_i],
                                     (num_diag - j_inner) * image_size,
                                     half_slot)
            rotatedIR[ct_i][j_inner] = base
            # swap halves: a global half_slot rotation
            rotatedIR[ct_i][j_inner + n1] = rot_left(base, half_slot)

    temp_result_size = 1
    temp_results_v = [None] * (n2 * cts_size)
    for k in range(n2 * cts_size):
        j = k // cts_size
        ct_i = k % cts_size
        for l_outer in range(temp_result_size):
            acc = np.zeros(slot_count, dtype=np.float64)
            for i_baby in range(n1):
                diag_idx = n1 * j + i_baby + l_outer * num_diag
                pl1 = w1_pack[diag_idx][ct_i]
                pl2 = w2_pack[diag_idx][ct_i]
                ct_l = rotatedIR[ct_i][i_baby] * pl1
                ct_r = rotatedIR[ct_i][i_baby + n1] * pl2
                acc += ct_l + ct_r
            temp_results_v[k] = acc

    temp_results = []
    for j in range(n2):
        s = np.zeros(slot_count, dtype=np.float64)
        for ct_i in range(cts_size):
            s += temp_results_v[j * cts_size + ct_i]
        temp_results.append(s)

    out = temp_results[0].copy()
    for k in range(1, n2):
        # PER-HALF giant-step rotation
        out += rot_per_half(temp_results[k], -n1 * k * image_size, half_slot)
    return out


def run_test(X, W, packing_idx, slot_count, image_size, n1, tag):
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

    w1 = encode_weight_pack(W, packing_idx, slot_count, image_size, n1, False)
    w2 = encode_weight_pack(W, packing_idx, slot_count, image_size, n1, True)
    cts = pack_input_column_first(X, slot_count, image_size)
    out = bsgs_per_half(cts, w1, w2, slot_count, image_size, n1, n2)
    diff = out - expected
    return {
        "tag": tag,
        "match": bool(np.allclose(out, expected, atol=1e-9)),
        "abs_max_expected": float(np.abs(expected).max()),
        "abs_max_out": float(np.abs(out).max()),
        "abs_max_diff": float(np.abs(diff).max()),
        "abs_mean_diff": float(np.abs(diff).mean()),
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

    test_cases = [
        ("delta W[0,0,0]", 0, 0, 0),
        ("delta W[0,0,1]", 0, 0, 1),
        ("delta W[0,0,8]", 0, 0, 8),
        ("delta W[0,1,0]", 0, 1, 0),
        ("delta W[0,1,1]", 0, 1, 1),
        ("delta W[0,8,0]", 0, 8, 0),
        ("delta W[0,8,7]", 0, 8, 7),
        ("delta W[0,63,0]", 0, 63, 0),
        ("delta W[0,63,63]", 0, 63, 63),
        ("delta W[0,64,0]", 0, 64, 0),
        ("delta W[0,64,1]", 0, 64, 1),
        ("delta W[0,64,8]", 0, 64, 8),
        ("delta W[0,128,0]", 0, 128, 0),
        ("delta W[0,256,0]", 0, 256, 0),
        ("delta W[0,512,0]", 0, 512, 0),
        ("delta W[0,767,63]", 0, 767, 63),
        ("delta W[1,0,0]", 1, 0, 0),
        ("delta W[1,64,32]", 1, 64, 32),
    ]

    print(f"{'case':28s}  {'match':5s}  abs_max_diff")
    for name, h, r, c in test_cases:
        W = np.zeros((num_heads, D, head_dim))
        W[h, r, c] = 1.0
        # use head pair containing h
        packing_idx = h // 2
        res = run_test(X, W, packing_idx=packing_idx, slot_count=slot_count,
                       image_size=image_size, n1=8, tag=name)
        mark = "OK" if res["match"] else "BAD"
        print(f"{name:28s}  {mark:5s}  {res['abs_max_diff']:.4f}")

    print("\n--- full random W (head pair 0) ---")
    W = np.random.randn(num_heads, D, head_dim) * 0.1
    res = run_test(X, W, packing_idx=0, slot_count=slot_count,
                   image_size=image_size, n1=8, tag="random_full")
    print(f"  abs_max_expected = {res['abs_max_expected']:.6f}")
    print(f"  abs_max_out      = {res['abs_max_out']:.6f}")
    print(f"  abs_max_diff     = {res['abs_max_diff']:.6f}")
    print(f"  abs_mean_diff    = {res['abs_mean_diff']:.6f}")
    print(f"  match            = {res['match']}")


if __name__ == "__main__":
    main()
