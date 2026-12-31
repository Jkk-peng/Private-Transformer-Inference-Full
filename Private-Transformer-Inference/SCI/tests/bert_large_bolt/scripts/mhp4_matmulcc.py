"""Pure-Python P=4 Multi-Head Packing simulator for BLB block2 QK^T.

The CKKS implementation uses this layout:
  * Q/K ct: 4 heads per group, 2 head-dim chunks per ciphertext half.
  * QK ct: 4 heads per group, 2 diagonal chunks per ciphertext half.

No third-party dependency is used, so the script can run on minimal servers.
"""

import random


def global_rot(x, k):
    n = len(x)
    k %= n
    return x[k:] + x[:k]


def zeros3(a, b, c):
    return [[[0.0 for _ in range(c)] for _ in range(b)] for _ in range(a)]


def pack_qk_mhp4(Q, K, slot_count=16384, L=128, head_pack=4):
    heads = len(Q)
    head_dim = len(Q[0][0])
    half_slot = slot_count // 2
    R = head_dim // head_pack
    chunk_pairs = head_dim // (2 * R)
    groups = heads // head_pack
    q_cts = []
    k_cts = []
    for gh in range(groups):
        for cp in range(chunk_pairs):
            q = [0.0] * slot_count
            k = [0.0] * slot_count
            for half in (0, 1):
                chunk = 2 * cp + half
                base = half * half_slot
                for h_local in range(head_pack):
                    h = gh * head_pack + h_local
                    for k_local in range(R):
                        d = chunk * R + k_local
                        block = h_local * R + k_local
                        slot_base = base + block * L
                        for row in range(L):
                            q[slot_base + row] = Q[h][row][d]
                            k[slot_base + row] = K[h][row][d]
            q_cts.append(q)
            k_cts.append(k)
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


def sum_reduce_r(prod, L, R):
    out = prod[:]
    step = 1
    while step < R:
        rot = global_rot(out, step * L)
        out = [a + b for a, b in zip(out, rot)]
        step *= 2
    return out


def add_inplace(dst, src):
    for i, v in enumerate(src):
        dst[i] += v


def qk_mhp4(Q, K, slot_count=16384, L=128, head_pack=4):
    heads = len(Q)
    head_dim = len(Q[0][0])
    half_slot = slot_count // 2
    R = head_dim // head_pack
    chunk_pairs = head_dim // (2 * R)
    groups = heads // head_pack
    diag_pairs = L // (2 * R)
    q_cts, k_cts = pack_qk_mhp4(Q, K, slot_count, L, head_pack)

    outs = [[0.0] * slot_count for _ in range(groups * diag_pairs)]
    for gh in range(groups):
        prod_t = []
        for t in range(L):
            acc = [0.0] * slot_count
            for cp in range(chunk_pairs):
                idx = gh * chunk_pairs + cp
                k_rot = inner_rot_k(k_cts[idx], t, L)
                prod = [a * b for a, b in zip(q_cts[idx], k_rot)]
                prod = sum_reduce_r(prod, L, R)
                add_inplace(acc, prod)
            add_inplace(acc, global_rot(acc, half_slot))
            prod_t.append(acc)

        for dp in range(diag_pairs):
            out = [0.0] * slot_count
            for half in (0, 1):
                half_base = half * half_slot
                for t_local in range(R):
                    t = (2 * dp + half) * R + t_local
                    moved = global_rot(prod_t[t], -t_local * L)
                    for h_local in range(head_pack):
                        block = h_local * R + t_local
                        base = half_base + block * L
                        out[base : base + L] = moved[base : base + L]
            outs[gh * diag_pairs + dp] = out
    return outs


def unpack_qk_mhp4(outs, heads=12, slot_count=16384, L=128, head_dim=64,
                   head_pack=4):
    R = head_dim // head_pack
    half_slot = slot_count // 2
    diag_pairs = L // (2 * R)
    row_major = [[[0.0 for _ in range(L)] for _ in range(L)]
                 for _ in range(heads)]
    for ct_ind, ct in enumerate(outs):
        gh = ct_ind // diag_pairs
        dp = ct_ind % diag_pairs
        for s, val in enumerate(ct):
            half = s // half_slot
            local = s % half_slot
            block = local // L
            row = local % L
            h_local = block // R
            t_local = block % R
            if h_local >= head_pack:
                continue
            h = gh * head_pack + h_local
            t = (2 * dp + half) * R + t_local
            col = (row + t) % L
            row_major[h][row][col] = val
    return row_major


def expected_qk(Q, K):
    heads = len(Q)
    L = len(Q[0])
    head_dim = len(Q[0][0])
    out = zeros3(heads, L, L)
    for h in range(heads):
        for p in range(L):
            for q in range(L):
                s = 0.0
                for d in range(head_dim):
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


def main():
    random.seed(0)
    heads, L, head_dim = 12, 128, 64
    Q = zeros3(heads, L, head_dim)
    K = zeros3(heads, L, head_dim)
    for h in range(heads):
        for p in range(L):
            for d in range(head_dim):
                Q[h][p][d] = (random.random() - 0.5) * 0.2
                K[h][p][d] = (random.random() - 0.5) * 0.2

    got = unpack_qk_mhp4(qk_mhp4(Q, K), heads=heads, L=L, head_dim=head_dim)
    exp = expected_qk(Q, K)
    diff = max_abs_diff(got, exp)
    print(f"random max_abs_diff={diff:.3e}")
    assert diff < 1e-12

    Q = zeros3(heads, L, head_dim)
    K = zeros3(heads, L, head_dim)
    Q[5][7][33] = 2.0
    K[5][11][33] = -3.0
    got = unpack_qk_mhp4(qk_mhp4(Q, K), heads=heads, L=L, head_dim=head_dim)
    nz = []
    for h in range(heads):
        for p in range(L):
            for q in range(L):
                if abs(got[h][p][q]) > 1e-12:
                    nz.append([h, p, q, got[h][p][q]])
    print(f"delta nonzeros={nz}")
    assert nz == [[5, 7, 11, -6.0]]


if __name__ == "__main__":
    main()
