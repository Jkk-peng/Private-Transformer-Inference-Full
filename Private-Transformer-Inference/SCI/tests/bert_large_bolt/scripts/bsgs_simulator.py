"""bsgs_simulator.py
======================

Bit-exact NumPy simulator of BFV/CKKS-port BSGS + cross-packing diagonal
matmul as implemented in :file:`linear_ckks.cpp` (mirroring
:file:`cc/CKKS-MPC-main/SCI/tests/bert_bolt/linear.cpp`).  This lets us
pinpoint **exactly** where the BSGS diverges from the plain
``V = X @ W`` (per head) in Block 2 *without* having to spin up the
SEAL/SCI alice+bob processes.

Conventions
-----------
* ``X``               shape ``(L, D)`` (a.k.a. ``image_size`` × ``hidden``).
                       This is the LN_part2 output, the input to the QKV
                       matmulcp.
* ``W[h]``            shape ``(D, head_dim)`` per-head weight matrix.
* ``slot_count``      number of CKKS slots (16384 in the BLB CKKS port).
* ``image_size``      ``L``.
* ``head_dim``        ``D / num_heads``  (= 64 for BERT-base/large).
* ``num_diag``        ``slot_count / image_size / 2``.
* ``num_cts``         number of input cts produced by
                       ``bert_efficient_preprocess_vec``: ``L * D / slot_count``.
* The C++ "column-first" input packing is:
        ``cts[ct_i].slot[c*L + r] = X[r, ct_i * (slot_count / L) + c]``
  with c in ``[0, slot_count/L)``.

What this script verifies
-------------------------
1. Build the same plaintext ``weightMatrix1`` / ``weightMatrix2`` that
   ``bert_cross_packing_single_matrix`` produces (cross-pack of two
   heads + (l mod n1) half-block rotation + the extra full-half rotate
   on weightMatrix2).
2. Build the column-first input cts (or any alternative packing).
3. Run the same BSGS loop (baby-step rotate input, multiply by encoded
   weight, giant-step rotate result, sum) using only NumPy slot-array
   arithmetic.
4. Compare the resulting V slot vector against ``X @ W`` reshaped into
   the expected output cross-pack layout.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def rot_left(a: np.ndarray, k: int) -> np.ndarray:
    """Cyclic left-rotate a 1D vector by k slots (matches SEAL rotate_vector
    with positive ``k``).  ``new[s] = old[(s + k) mod N]``."""
    n = a.size
    k %= n
    if k == 0:
        return a.copy()
    return np.concatenate([a[k:], a[:k]])


def half_rotate_inplace(temp2: np.ndarray, half_block_offset: int,
                        last_half_start: int) -> None:
    """Mirror the C++ ``std::rotate(temp2.begin() + last_half_start,
    temp2.begin() + temp2.size() - rot_amount, temp2.end())`` operation
    that the encoder performs after each completed half-block.

    last_half_start = (temp2.size()/half_block - 1) * half_block, i.e. the
    starting offset of the half-block that just finished filling.

    half_block_offset = (l % n1) * image_size  -- the rotation amount.

    std::rotate(first, new_first, last) has the effect of taking
    [new_first, last) and putting it at [first, ...).  i.e. the
    sub-range starting at new_first becomes the new beginning.
    """
    if half_block_offset == 0:
        return
    last = temp2.size
    new_first = last - half_block_offset
    # Indices we want to rotate are [last_half_start, last).
    block = temp2[last_half_start:last].copy()
    # python equivalent of std::rotate on this block:
    sub = np.concatenate([block[new_first - last_half_start:], block[:new_first - last_half_start]])
    temp2[last_half_start:last] = sub


# ---------------------------------------------------------------------------
# weight encoding (mirror bert_cross_packing_single_matrix)
# ---------------------------------------------------------------------------

def encode_weight_pack(W: np.ndarray, packing_ind: int, slot_count: int,
                        image_size: int, n1: int, swap_pair: bool) -> list:
    """Return ``weightMatrix1`` (or ``weightMatrix2`` if ``swap_pair=True``)
    as a list of plaintexts, indexed ``[diag_l][ct_i]`` -> slot vector of
    length ``slot_count``.

    Mirrors bert_cross_packing_single_matrix lines 555-637 of
    ``linear_ckks.cpp``.  ``W`` has shape ``(num_heads, hidden, head_dim)``.
    """
    half_slot = slot_count // 2
    num_diag = slot_count // image_size // 2  # diag count per half
    weight_height = W.shape[1]                # hidden = filter_h
    filter_w = W.shape[2]                     # head_dim = filter_w
    num_matrix_per_row = weight_height // num_diag
    num_matrix_per_col = filter_w // num_diag  # = 1 for CKKS port hidden=128/d=64

    # 6 plaintexts per (col_ind, l) for CKKS (12 strips / 2 = 6)
    num_pt_per_l = num_matrix_per_row * num_diag * image_size // slot_count

    # weightMatrix[diag_l][ct_i] -> 1d vector of slot_count
    out = []  # indexed (col_ind*num_diag + l)

    # In real C++, "weights[2*pi]" means head index 2*pi.  For our
    # simulator we just take W[2*pi] / W[2*pi+1] directly.
    h_low = 2 * packing_ind
    h_high = 2 * packing_ind + 1

    for col_ind in range(num_matrix_per_col):
        for l in range(num_diag):
            # Build temp2 incrementally and emit num_pt_per_l plaintexts.
            temp2 = []  # list of values
            mats_for_this_l = [np.zeros(slot_count, dtype=np.float64)
                               for _ in range(num_pt_per_l)]
            mat_diag_index = 0
            matrix_flag = 0
            for i in range(num_matrix_per_row):
                for j in range(num_diag):
                    # which head's weights go in lower vs upper depends on swap
                    if not swap_pair:
                        sel_low_head, sel_high_head = h_low, h_high
                    else:
                        sel_low_head, sel_high_head = h_high, h_low
                    if matrix_flag == 0:
                        # currently filling lower half -> use sel_low_head
                        h_use = sel_low_head
                    else:
                        h_use = sel_high_head
                    val = W[h_use, i * num_diag + j,
                            (j + l) % num_diag + col_ind * num_diag]
                    # broadcast image_size times
                    temp2.extend([val] * image_size)
                    if len(temp2) % half_slot == 0:
                        # one half-block done -> std::rotate by (l%n1)*image_size
                        rot_amount = (l % n1) * image_size
                        # the half-block we just finished is [start, end)
                        end = len(temp2)
                        start = end - half_slot
                        sub = temp2[start:end]
                        # std::rotate(first, new_first, last)
                        # first = start (index into temp2), but we operate on
                        # the local sub list:
                        if rot_amount > 0:
                            new_first_local = len(sub) - rot_amount
                            sub = sub[new_first_local:] + sub[:new_first_local]
                        temp2[start:end] = sub
                        matrix_flag = (matrix_flag + 1) % 2
                        if len(temp2) == slot_count:
                            # finished one full plaintext
                            slot_vec = np.array(temp2, dtype=np.float64)
                            if swap_pair:
                                # weightMatrix2 also rotates whole plaintext by half
                                slot_vec = np.concatenate([slot_vec[half_slot:],
                                                            slot_vec[:half_slot]])
                            mats_for_this_l[mat_diag_index] = slot_vec
                            mat_diag_index += 1
                            temp2 = []
            assert mat_diag_index == num_pt_per_l, (mat_diag_index, num_pt_per_l)
            out.append(mats_for_this_l)
    # out indexing: [col_ind*num_diag + l][ct_i]
    return out


# ---------------------------------------------------------------------------
# input packing
# ---------------------------------------------------------------------------

def pack_input_column_first(X: np.ndarray, slot_count: int,
                             image_size: int) -> list[np.ndarray]:
    """``cts[ct_i].slot[c*L + r] = X[r, ct_i * (slot_count/L) + c]``.

    This is the BFV bert_bolt ``bert_efficient_preprocess_vec`` layout.
    """
    L, D = X.shape
    cols_per_ct = slot_count // L
    num_cts = D // cols_per_ct
    cts = []
    for ct_i in range(num_cts):
        v = np.zeros(slot_count, dtype=np.float64)
        for c in range(cols_per_ct):
            for r in range(L):
                v[c * L + r] = X[r, ct_i * cols_per_ct + c]
        cts.append(v)
    return cts


# ---------------------------------------------------------------------------
# bsgs (mirror bert_cipher_plain_bsgs)
# ---------------------------------------------------------------------------

def bsgs(cts: list[np.ndarray],
         w1_pack: list,           # weightMatrix1 (cross-pack normal)
         w2_pack: list,           # weightMatrix2 (cross-pack flipped + half-swapped)
         slot_count: int, image_size: int,
         n1: int, n2: int) -> np.ndarray:
    """Returns the BSGS-summed output as a single slot vector
    (matches ``result[idx_q]`` for one (packing_index, l_outer)).

    Mirrors lines 1012-1131 of ``linear_ckks.cpp``."""
    half_slot = slot_count // 2
    num_diag = slot_count // image_size // 2
    cts_size = len(cts)

    # Step 1: pre-compute rotatedIR[ct_i][i_baby] for i_baby in 0..n1-1
    # and rotatedIR[ct_i][i_baby+n1] = swap-halves(rotatedIR[ct_i][i_baby]).
    rotatedIR = [[None] * (2 * n1) for _ in range(cts_size)]
    for ct_i in range(cts_size):
        for j_inner in range(n1):
            if j_inner == 0:
                base = cts[ct_i].copy()
            else:
                base = rot_left(cts[ct_i], (num_diag - j_inner) * image_size)
            rotatedIR[ct_i][j_inner] = base
            # swap halves = rotate by half_slot
            rotatedIR[ct_i][j_inner + n1] = rot_left(base, half_slot)

    # Step 2: temp_results_v[k=j_giant*cts_size+ct_i] = sum over i_baby
    # of (rotatedIR * encoded_w).
    temp_result_size = 1  # CKKS port: image_size*filter_w*2/slot_count
                          # = 128*64*2/16384 = 1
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
            temp_results_v[k] = acc  # NB: only one l_outer, so flat index k

    # Step 3: aggregate over ct_i for each j_giant.
    # temp_results[j_giant] = sum over ct_i of temp_results_v[j_giant*cts_size+ct_i]
    temp_results = []
    for j in range(n2):
        s = np.zeros(slot_count, dtype=np.float64)
        for ct_i in range(cts_size):
            s += temp_results_v[j * cts_size + ct_i]
        temp_results.append(s)

    # Step 4: giant-step rotate-and-sum.
    out = temp_results[0].copy()
    for k in range(1, n2):
        out += rot_left(temp_results[k], -n1 * k * image_size)
    return out


# ---------------------------------------------------------------------------
# expected V layout helper
# ---------------------------------------------------------------------------

def expected_v_slot_layout(V: np.ndarray, head_pair: tuple[int, int],
                            slot_count: int, image_size: int) -> np.ndarray:
    """Construct the expected single-ct slot vector for one (head_pair)
    output of linear_1, given the V tensor of shape (num_heads, L, head_dim).

    Cross-pack layout (matches ``plain_cross_packing_postprocess_v``):
      - lower half (slot 0..slot_count/2 - 1):
          slot[j*L + k] = V[h_low][k, j] for j=0..head_dim-1, k=0..L-1
      - upper half (slot slot_count/2 .. slot_count - 1):
          slot[half_slot + j*L + k] = V[h_high][k, j]
    """
    L = image_size
    head_dim = V.shape[2]
    half = slot_count // 2
    out = np.zeros(slot_count, dtype=np.float64)
    h_low, h_high = head_pair
    for j in range(head_dim):
        for k in range(L):
            out[j * L + k] = V[h_low, k, j]
            out[half + j * L + k] = V[h_high, k, j]
    return out


# ---------------------------------------------------------------------------
# top-level test driver
# ---------------------------------------------------------------------------

def run_test(X: np.ndarray, W: np.ndarray, head_pair_idx: int,
              slot_count: int = 16384, image_size: int = 128,
              n1: int = 8, n2: int | None = None,
              tag: str = "") -> dict:
    L, D = X.shape
    num_heads, hidden, head_dim = W.shape
    assert hidden == D
    if n2 is None:
        # CKKS port: n2 = num_diag / n1
        num_diag = slot_count // image_size // 2
        n2 = num_diag // n1

    h_low = 2 * head_pair_idx
    h_high = 2 * head_pair_idx + 1

    # 1) plaintext expected V (only the two heads we care about)
    V_full = np.zeros((num_heads, L, head_dim), dtype=np.float64)
    for h in (h_low, h_high):
        V_full[h] = X @ W[h]

    expected = expected_v_slot_layout(V_full, (h_low, h_high),
                                       slot_count, image_size)

    # 2) encode weights for this packing.
    w1 = encode_weight_pack(W, head_pair_idx, slot_count, image_size, n1,
                            swap_pair=False)
    w2 = encode_weight_pack(W, head_pair_idx, slot_count, image_size, n1,
                            swap_pair=True)

    # 3) pack input.
    cts = pack_input_column_first(X, slot_count, image_size)

    # 4) bsgs.
    out = bsgs(cts, w1, w2, slot_count, image_size, n1, n2)

    # 5) compare.
    diff = out - expected
    res = {
        "tag": tag,
        "n1": n1,
        "n2": n2,
        "abs_max_expected": float(np.abs(expected).max()),
        "abs_max_out": float(np.abs(out).max()),
        "abs_max_diff": float(np.abs(diff).max()),
        "abs_mean_diff": float(np.abs(diff).mean()),
        "match": bool(np.allclose(out, expected, atol=1e-9)),
        "expected": expected,
        "out": out,
        "diff": diff,
    }
    return res


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    np.random.seed(0)
    L = 128
    D = 768
    num_heads = 12
    head_dim = 64
    slot_count = 16384
    image_size = L

    # ----- Test 1: delta on W[h=0, r=0, c=0]
    print("\n--- delta W[0, 0, 0] = 1 ---")
    X = np.random.randn(L, D)
    W = np.zeros((num_heads, D, head_dim))
    W[0, 0, 0] = 1.0
    res = run_test(X, W, head_pair_idx=0, slot_count=slot_count,
                    image_size=image_size, n1=8, tag="delta_0_0_0")
    print(f"  abs_max_expected = {res['abs_max_expected']:.6f}")
    print(f"  abs_max_out      = {res['abs_max_out']:.6f}")
    print(f"  abs_max_diff     = {res['abs_max_diff']:.6f}")
    print(f"  match            = {res['match']}")

    # ----- Test 2: delta on W[h=0, r=0, c=1]
    print("\n--- delta W[0, 0, 1] = 1 ---")
    W = np.zeros((num_heads, D, head_dim))
    W[0, 0, 1] = 1.0
    res = run_test(X, W, head_pair_idx=0, slot_count=slot_count,
                    image_size=image_size, n1=8, tag="delta_0_0_1")
    print(f"  abs_max_expected = {res['abs_max_expected']:.6f}")
    print(f"  abs_max_out      = {res['abs_max_out']:.6f}")
    print(f"  abs_max_diff     = {res['abs_max_diff']:.6f}")
    print(f"  match            = {res['match']}")
    if not res['match']:
        # Show the slot ranges where out and expected differ.
        diff = res['diff']
        nz = np.where(np.abs(diff) > 1e-9)[0]
        if len(nz) <= 32:
            print(f"  diff at slots: {nz.tolist()}")
        # Also print where 'out' has non-zero values
        nz_out = np.where(np.abs(res['out']) > 1e-9)[0]
        nz_exp = np.where(np.abs(res['expected']) > 1e-9)[0]
        print(f"  num non-zero in out:      {len(nz_out)}")
        print(f"  num non-zero in expected: {len(nz_exp)}")
        if len(nz_out) > 0:
            blk_out = sorted(set(int(s) // image_size for s in nz_out))
            print(f"  out non-zero block ids:      {blk_out[:32]}{'...' if len(blk_out)>32 else ''}")
        if len(nz_exp) > 0:
            blk_exp = sorted(set(int(s) // image_size for s in nz_exp))
            print(f"  expected non-zero block ids: {blk_exp[:32]}{'...' if len(blk_exp)>32 else ''}")

    # ----- Test 3: delta on W[h=0, r=1, c=0] (i_strip=0, j=1, l=0..63)
    print("\n--- delta W[0, 1, 0] = 1 ---")
    W = np.zeros((num_heads, D, head_dim))
    W[0, 1, 0] = 1.0
    res = run_test(X, W, head_pair_idx=0, slot_count=slot_count,
                    image_size=image_size, n1=8, tag="delta_0_1_0")
    print(f"  abs_max_expected = {res['abs_max_expected']:.6f}")
    print(f"  abs_max_out      = {res['abs_max_out']:.6f}")
    print(f"  abs_max_diff     = {res['abs_max_diff']:.6f}")
    print(f"  match            = {res['match']}")

    # ----- Test 4: delta on W[h=0, r=64, c=0] (i_strip=1, j=0, l=0)
    print("\n--- delta W[0, 64, 0] = 1 ---")
    W = np.zeros((num_heads, D, head_dim))
    W[0, 64, 0] = 1.0
    res = run_test(X, W, head_pair_idx=0, slot_count=slot_count,
                    image_size=image_size, n1=8, tag="delta_0_64_0")
    print(f"  abs_max_expected = {res['abs_max_expected']:.6f}")
    print(f"  abs_max_out      = {res['abs_max_out']:.6f}")
    print(f"  abs_max_diff     = {res['abs_max_diff']:.6f}")
    print(f"  match            = {res['match']}")

    # ----- Test 5: full random W
    print("\n--- full random W ---")
    W = np.random.randn(num_heads, D, head_dim) * 0.1
    res = run_test(X, W, head_pair_idx=0, slot_count=slot_count,
                    image_size=image_size, n1=8, tag="random_full")
    print(f"  abs_max_expected = {res['abs_max_expected']:.6f}")
    print(f"  abs_max_out      = {res['abs_max_out']:.6f}")
    print(f"  abs_max_diff     = {res['abs_max_diff']:.6f}")
    print(f"  abs_mean_diff    = {res['abs_mean_diff']:.6f}")
    print(f"  match            = {res['match']}")


if __name__ == "__main__":
    main()
