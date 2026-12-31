"""bsgs_matmulcc.py
======================

Bit-exact NumPy simulator for BLB-§5.1 matmulcc (ciphertext-times-ciphertext
MatMul) under Multi-Head Packing (MHP).

Goal: derive a CORRECT step-by-step algorithm for computing C = Q @ K^T
where:
  * Q[h] in R^(L x D_h)   "spatial-first" MHP packed:
        ct_low_half slot[p + k*L] = Q[2*pi,   p, k]
        ct_up_half  slot[p + k*L] = Q[2*pi+1, p, k]
  * K[h] same layout as Q.

Output (also MHP packed): C[h] in R^(L x L) split across `num_cts_per_res`
ciphertexts in "diagonal packing":
  * ct_low_half slot[p + t_local*L] = C[2*pi,   p, (p + t_global) mod L]
  * ct_up_half  slot[p + t_local*L] = C[2*pi+1, p, (p + t_global) mod L]
  with  t_global = c * num_col_per_ct + t_local,
  c = which output-ct within the head pair.

For BERT-base/large attention:  L=128, D_h=64, slot_count=16384,
half_slot=8192, num_cts_per_res=2, num_col_per_ct=64.

The script proves the algorithm on:
  * Delta inputs (Q, K = e_pk*delta), so we know exactly which slots should
    be non-zero in the output, AND
  * Random inputs, comparing against the plaintext  C = Q @ K^T  per head.
"""
import numpy as np


# -----------------------------------------------------------------
# Per-half rotation primitive (CKKS-friendly emulation of BFV's
# rotate_rows). Rotates each half independently by `k` slots.
# -----------------------------------------------------------------
def rot_per_half(a, k, half_slot):
    out = np.empty_like(a)
    for half_off in (0, half_slot):
        sl = a[half_off : half_off + half_slot]
        k_eff = k % half_slot
        out[half_off : half_off + half_slot] = np.concatenate(
            (sl[k_eff:], sl[:k_eff])
        )
    return out


# -----------------------------------------------------------------
# Mock packing helpers
# -----------------------------------------------------------------
def pack_qk_mhp(Q, K, packing_idx, slot_count, image_size):
    """Pack head pair (h=2*pi, h=2*pi+1) of Q and K into one ct each.

    Returns (q_ct, k_ct) where each is a length-`slot_count` numpy vector.
    Layout: ct[p + k*L] (lower half) = Q[2*pi, p, k];
            ct[p + k*L + half_slot] = Q[2*pi+1, p, k].
    """
    h_lo = 2 * packing_idx
    h_hi = 2 * packing_idx + 1
    head_dim = Q.shape[2]
    half_slot = slot_count // 2
    L = image_size

    q_ct = np.zeros(slot_count, dtype=np.float64)
    k_ct = np.zeros(slot_count, dtype=np.float64)
    for h_off, h in enumerate((h_lo, h_hi)):
        base = h_off * half_slot
        for k in range(head_dim):
            for p in range(L):
                q_ct[base + p + k * L] = Q[h, p, k]
                k_ct[base + p + k * L] = K[h, p, k]
    return q_ct, k_ct


def expected_qkT(Q, K, packing_idx, c, num_col_per_ct, slot_count, image_size):
    """Compute the expected output ct slot vector for ct
    `packing_idx * num_cts_per_res + c` under our chosen "diagonal
    packing" output layout:

        slot[p + t_local*L] (lower half)  = C[2*pi,   p, (p+t_global) mod L]
        slot[p + t_local*L] (upper half)  = C[2*pi+1, p, (p+t_global) mod L]
        t_global = c * num_col_per_ct + t_local
        t_local in [0, num_col_per_ct).
        slot indices outside the t_local in [0, num_col_per_ct) range = 0.

    For BERT, num_col_per_ct = 64, so each ct holds 64 diagonals of QK^T.
    """
    L = image_size
    head_dim = Q.shape[2]
    half_slot = slot_count // 2
    h_lo = 2 * packing_idx
    h_hi = 2 * packing_idx + 1

    out = np.zeros(slot_count, dtype=np.float64)
    for h_off, h in enumerate((h_lo, h_hi)):
        base = h_off * half_slot
        QKt = Q[h] @ K[h].T  # (L, L)
        for t_local in range(num_col_per_ct):
            t_global = c * num_col_per_ct + t_local
            for p in range(L):
                q = (p + t_global) % L
                out[base + p + t_local * L] = QKt[p, q]
    return out


# -----------------------------------------------------------------
# Build the plaintext masks needed by the algorithm.
# -----------------------------------------------------------------
def build_inner_rotation_masks(t, slot_count, image_size):
    """For inner-rotation by `t` (rotate-each-row-of-the-K-block by t):
       result[p + k*L] should equal K[(p + t) mod L, k] for all k.

    The masks below are designed to be combined with GLOBAL rotation
    (rot_a = rotate_vector(K, t), rot_b = rotate_vector(K, t-L)). They
    correctly handle both the K-block boundary AND the MHP head
    boundary at slot=half_slot, because:
       (s mod L) + t < L  ==>  source slot (s+t) stays in the same
                                K-block AND same head as s.
       (s mod L) + t >= L ==>  source slot (s+t-L) is in the previous
                                K-block (k-1), which is in the SAME half
                                as s. So no head leakage.
    Result: K_t = mask_a * rot(K, t) + mask_b * rot(K, t-L).
    """
    L = image_size
    mask_a = np.zeros(slot_count, dtype=np.float64)
    mask_b = np.zeros(slot_count, dtype=np.float64)
    for s in range(slot_count):
        s_in_block = s % L
        if s_in_block + t < L:
            mask_a[s] = 1.0
        else:
            mask_b[s] = 1.0
    return mask_a, mask_b


def global_rot(a, k, slot_count):
    """CKKS-style global cyclic rotation: result.slot[s] = source.slot[(s+k) mod slot_count]."""
    k_eff = k % slot_count
    return np.concatenate((a[k_eff:], a[:k_eff]))


def build_first_block_mask(slot_count, image_size, half_slot):
    """1.0 in slot[0..L) and slot[half_slot..half_slot+L), 0 elsewhere."""
    L = image_size
    mask = np.zeros(slot_count, dtype=np.float64)
    mask[:L] = 1.0
    mask[half_slot : half_slot + L] = 1.0
    return mask


def build_step4_block_mask(slot_count, image_size, half_slot, t_local):
    """1.0 in slot[t_local*L .. (t_local+1)*L) of each MHP half, 0 elsewhere.

    Used in the simplified step-4: directly selects the t_local-th L-block
    of prod_{t_global} at its existing slot range, which removes the need
    for any per-half rotation in step 4.
    """
    L = image_size
    mask = np.zeros(slot_count, dtype=np.float64)
    for half_off in (0, half_slot):
        mask[half_off + t_local * L : half_off + (t_local + 1) * L] = 1.0
    return mask


# -----------------------------------------------------------------
# BLB matmulcc protocol (Q @ K^T) under MHP.
# -----------------------------------------------------------------
def blb_matmulcc(q_ct, k_ct, slot_count, image_size, head_dim,
                 num_cts_per_res):
    """Implements BLB §5.1 ct-ct MatMul under MHP.

    Inputs (q_ct, k_ct):   ndarray length=slot_count, MHP-packed.
    Returns:               list of `num_cts_per_res` output ct vectors.
    """
    L = image_size
    half_slot = slot_count // 2
    num_col_per_ct = half_slot // L  # = head_dim for BERT
    assert num_col_per_ct == head_dim, (num_col_per_ct, head_dim)
    log2_dh = int(round(np.log2(head_dim)))
    assert (1 << log2_dh) == head_dim, head_dim

    first_block_mask = build_first_block_mask(slot_count, L, half_slot)

    # Step 1+2+3: for each diagonal t in [0, L), compute
    # prod_t.slot[p + k*L] = QK^T[p, (p+t) mod L]  (replicated across k).
    prod_t_list = []
    for t in range(L):
        if t == 0:
            k_inner = k_ct  # identity
        else:
            # Step 1: inner-rotation of K by t (per-row).
            #
            # Use GLOBAL rotation + composite mask. The mask handles
            # both the K-block boundary (so head 2*pi's row k stays
            # within row k) AND the MHP head boundary at slot=half_slot
            # (so head 2*pi+1's data does not leak into head 2*pi).
            # See `build_inner_rotation_masks` doc-string.
            mask_a, mask_b = build_inner_rotation_masks(t, slot_count, L)
            rot_a = global_rot(k_ct, t, slot_count)
            rot_b = global_rot(k_ct, t - L, slot_count)
            k_inner = mask_a * rot_a + mask_b * rot_b

        # Step 2: ct-ct multiply Q × K_inner.
        prod = q_ct * k_inner

        # Step 3: sum-reduce over the head_dim strides via per-half rotation.
        #         After the loop, prod.slot[p + k*L] is the same for all k.
        for j in range(log2_dh):
            prod = prod + rot_per_half(prod, (1 << j) * L, half_slot)

        prod_t_list.append(prod)

    # Step 4: assemble output cts in "diagonal packing".
    #   output_c.slot[p + t_local*L] = QK^T[p, (p + c*num_col_per_ct + t_local) mod L]
    #
    # Optimization: instead of (mask first block) + (per-half rot by -t_local*L),
    # use a SINGLE combined mask that is 1 at slot[t_local*L .. (t_local+1)*L)
    # of each MHP half. Since prod_{t_global} has the same value across all
    # k strides (after sum-reduce), we can pick the t_local-th block
    # in-place without rotation.
    outputs = []
    for c in range(num_cts_per_res):
        out = np.zeros(slot_count, dtype=np.float64)
        for t_local in range(num_col_per_ct):
            t_global = c * num_col_per_ct + t_local
            mask_t = build_step4_block_mask(slot_count, L, half_slot, t_local)
            out += mask_t * prod_t_list[t_global]
        outputs.append(out)
    return outputs


# -----------------------------------------------------------------
# Verification driver
# -----------------------------------------------------------------
def main():
    np.random.seed(0)
    L = 128
    D = 768
    num_heads = 12
    head_dim = 64
    slot_count = 16384
    image_size = L
    half_slot = slot_count // 2
    num_cts_per_res = 2
    num_col_per_ct = head_dim  # = 64

    Q = np.random.randn(num_heads, L, head_dim) * 0.1
    K = np.random.randn(num_heads, L, head_dim) * 0.1

    print(f"=== BLB matmulcc simulator ===")
    print(f"L={L}, head_dim={head_dim}, slot_count={slot_count}")
    print(f"num_cts_per_res={num_cts_per_res}, num_col_per_ct={num_col_per_ct}")

    for packing_idx in range(num_heads // 2):
        q_ct, k_ct = pack_qk_mhp(Q, K, packing_idx, slot_count, image_size)
        outs = blb_matmulcc(q_ct, k_ct, slot_count, image_size, head_dim,
                             num_cts_per_res)
        for c, out in enumerate(outs):
            exp = expected_qkT(Q, K, packing_idx, c, num_col_per_ct,
                               slot_count, image_size)
            diff = out - exp
            ok = np.allclose(out, exp, atol=1e-12)
            print(f"  pi={packing_idx} c={c} match={ok} "
                  f"abs_max_exp={np.abs(exp).max():.4e} "
                  f"abs_max_out={np.abs(out).max():.4e} "
                  f"abs_max_diff={np.abs(diff).max():.4e}")

    # Delta test 1: Q[0,0,0]=1, K[0,0,0]=1, all else 0
    print("\n=== Delta test 1: Q[0,0,0]=K[0,0,0]=1 ===")
    Q0 = np.zeros((num_heads, L, head_dim))
    K0 = np.zeros((num_heads, L, head_dim))
    Q0[0, 0, 0] = 1.0
    K0[0, 0, 0] = 1.0
    qct, kct = pack_qk_mhp(Q0, K0, 0, slot_count, image_size)
    outs = blb_matmulcc(qct, kct, slot_count, image_size, head_dim,
                         num_cts_per_res)
    for c, out in enumerate(outs):
        exp = np.zeros(slot_count)
        if c == 0:
            exp[0] = 1.0
        diff = out - exp
        non_zero_idx = np.where(np.abs(out) > 1e-9)[0]
        print(f"  ct{c}: abs_max_out={np.abs(out).max():.4f} "
              f"abs_max_diff={np.abs(diff).max():.4e} "
              f"non_zero_slot_count={len(non_zero_idx)} "
              f"non_zero_idx_first10={non_zero_idx[:10].tolist()}")

    # Delta test 2: Q[0,p,0] = X[p,0], K[0,p,0] = X[p,0], all else 0.
    # This is what the BLB_DELTA_WEIGHT=1 C++ run produces (W_Q/K/V[0,0,0]=1
    # and rest 0): Q[0,p,k] = X[p,0]*delta_{k,0}; same for K. So
    #   QK^T[0,p,q] = X[p,0] * X[q,0]
    # and QK^T[h>0] = 0.
    print("\n=== Delta test 2: Q[0,p,0] = K[0,p,0] = X[p,0] (matches C++ delta) ===")
    Xcol0 = np.random.randn(L) * 0.5
    Q0 = np.zeros((num_heads, L, head_dim))
    K0 = np.zeros((num_heads, L, head_dim))
    Q0[0, :, 0] = Xcol0
    K0[0, :, 0] = Xcol0
    qct, kct = pack_qk_mhp(Q0, K0, 0, slot_count, image_size)
    outs = blb_matmulcc(qct, kct, slot_count, image_size, head_dim,
                         num_cts_per_res)
    for c, out in enumerate(outs):
        exp = expected_qkT(Q0, K0, 0, c, num_col_per_ct, slot_count, image_size)
        diff = out - exp
        ok = np.allclose(out, exp, atol=1e-12)
        print(f"  ct{c} match={ok} abs_max_exp={np.abs(exp).max():.4f} "
              f"abs_max_out={np.abs(out).max():.4f} "
              f"abs_max_diff={np.abs(diff).max():.4e}")
        # Show first 16 slots
        print(f"    out[:16] = {out[:16].round(4).tolist()}")
        print(f"    exp[:16] = {exp[:16].round(4).tolist()}")


if __name__ == "__main__":
    main()
