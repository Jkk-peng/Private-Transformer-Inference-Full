"""Pure-Python all-head MHP simulator for BLB block2 QK^T.

Slot block layout for Q/K:
  virtual_heads = 16 for H=12/16
  global_block = d * virtual_heads + h
  ct          = global_block // blocks_per_ct
  block       = global_block % blocks_per_ct
  slot        = block * L + row

For BERT-base (H=12), four virtual head lanes are left empty.  This keeps
the per-chunk dimension count at a power of two, so QK reduction is the
same binary stride reduction used by the 16-head BERT-large case.  The
final step compresses the valid 12 heads back into dense QK output cts.
"""

import random


def global_rot(x, k):
    n = len(x)
    k %= n
    return x[k:] + x[:k]


def zeros3(a, b, c):
    return [[[0.0 for _ in range(c)] for _ in range(b)] for _ in range(a)]


def pack_qk_all(Q, K, slot_count=16384, L=128):
    H = len(Q)
    VH = 16 if H == 12 else H
    D = len(Q[0][0])
    blocks_per_ct = slot_count // L
    n_ct = (VH * D) // blocks_per_ct
    q_cts = [[0.0] * slot_count for _ in range(n_ct)]
    k_cts = [[0.0] * slot_count for _ in range(n_ct)]
    for h in range(H):
        for d in range(D):
            gb = d * VH + h
            ci = gb // blocks_per_ct
            block = gb % blocks_per_ct
            base = block * L
            for row in range(L):
                q_cts[ci][base + row] = Q[h][row][d]
                k_cts[ci][base + row] = K[h][row][d]
    return q_cts, k_cts


def inner_rot_k(ct, t, L):
    if t == 0:
        return ct[:]
    a = global_rot(ct, t)
    b = global_rot(ct, t - L)
    out = [0.0] * len(ct)
    for s in range(len(ct)):
        out[s] = a[s] if (s % L) + t < L else b[s]
    return out


def add_inplace(dst, src):
    for i, v in enumerate(src):
        dst[i] += v


def reduce_chunk_to_head_blocks(prod, H, slot_count, L):
    VH = 16 if H == 12 else H
    blocks_per_ct = slot_count // L
    out = prod[:]
    cols_per_chunk = blocks_per_ct // VH
    step = 1
    while step < cols_per_chunk:
        add_inplace(out, global_rot(out, step * VH * L))
        step *= 2
    return out


def qk_all(Q, K, slot_count=16384, L=128):
    H = len(Q)
    blocks_per_ct = slot_count // L
    q_cts, k_cts = pack_qk_all(Q, K, slot_count, L)
    qk_cts = (H * L) // blocks_per_ct
    outs = [[0.0] * slot_count for _ in range(qk_cts)]

    for t in range(L):
        head_acc = [0.0] * slot_count
        for ci, (q, k) in enumerate(zip(q_cts, k_cts)):
            prod = [a * b for a, b in zip(q, inner_rot_k(k, t, L))]
            reduced = reduce_chunk_to_head_blocks(prod, H, slot_count, L)
            add_inplace(head_acc, reduced)

        base = (t * H) % blocks_per_ct
        rotated = global_rot(head_acc, -base * L)
        for h in range(H):
            gb = t * H + h
            out_idx = gb // blocks_per_ct
            block = gb % blocks_per_ct
            dst = block * L
            # After rotate by -base, base head block h lands at block.
            for row in range(L):
                outs[out_idx][dst + row] += rotated[dst + row]
    return outs


def unpack_qk_all(outs, H, slot_count=16384, L=128):
    blocks_per_ct = slot_count // L
    row_major = [[[0.0 for _ in range(L)] for _ in range(L)]
                 for _ in range(H)]
    for ci, ct in enumerate(outs):
        for block in range(blocks_per_ct):
            gb = ci * blocks_per_ct + block
            if gb >= H * L:
                continue
            t = gb // H
            h = gb % H
            base = block * L
            for row in range(L):
                col = (row + t) % L
                row_major[h][row][col] = ct[base + row]
    return row_major


def expected_qk(Q, K):
    H = len(Q)
    L = len(Q[0])
    D = len(Q[0][0])
    out = zeros3(H, L, L)
    for h in range(H):
        for p in range(L):
            for q in range(L):
                s = 0.0
                for d in range(D):
                    s += Q[h][p][d] * K[h][q][d]
                out[h][p][q] = s
    return out


def max_abs_diff(a, b):
    mx = 0.0
    for h in range(len(a)):
        for i in range(len(a[h])):
            for j in range(len(a[h][i])):
                mx = max(mx, abs(a[h][i][j] - b[h][i][j]))
    return mx


def run_case(H):
    random.seed(H)
    L, D = 128, 64
    Q = zeros3(H, L, D)
    K = zeros3(H, L, D)
    for h in range(H):
        for p in range(L):
            for d in range(D):
                Q[h][p][d] = (random.random() - 0.5) * 0.2
                K[h][p][d] = (random.random() - 0.5) * 0.2
    got = unpack_qk_all(qk_all(Q, K), H)
    exp = expected_qk(Q, K)
    diff = max_abs_diff(got, exp)
    print(f"H={H} random max_abs_diff={diff:.3e}")
    assert diff < 1e-12

    Q = zeros3(H, L, D)
    K = zeros3(H, L, D)
    h, row, col, d = H - 1, 7, 11, 33
    Q[h][row][d] = 2.0
    K[h][col][d] = -3.0
    got = unpack_qk_all(qk_all(Q, K), H)
    nz = []
    for hh in range(H):
        for p in range(L):
            for q in range(L):
                if abs(got[hh][p][q]) > 1e-12:
                    nz.append([hh, p, q, got[hh][p][q]])
    print(f"H={H} delta nonzeros={nz}")
    assert nz == [[h, row, col, -6.0]]


def main():
    run_case(12)
    run_case(16)


if __name__ == "__main__":
    main()
