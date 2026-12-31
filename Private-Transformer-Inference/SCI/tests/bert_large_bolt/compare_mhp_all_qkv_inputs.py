import sys
from pathlib import Path

import numpy as np


def parse_dump(path):
    tags = []
    cts = []
    for line in Path(path).read_text().splitlines():
        toks = line.split()
        if len(toks) < 4:
            continue
        tags.append((toks[0], int(toks[1][2:]), int(toks[2][5:])))
        cts.append(np.array([float(x) for x in toks[3:]], dtype=np.float64))
    return tags, cts


def corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def stats(name, got, exp):
    d = got - exp
    print(
        f"{name} max {np.abs(d).max():.9g} "
        f"rmse {np.sqrt(np.mean(d*d)):.9g} "
        f"meanabs {np.abs(d).mean():.9g} "
        f"corr {corr(got, exp):.12g} "
        f"got_abs {np.abs(got).max():.9g} exp_abs {np.abs(exp).max():.9g}"
    )
    return float(np.abs(d).max())


def mhp_all_qk_ct(arr, ct_ind, virtual_heads, slot=16384, seq_len=128):
    heads, _, head_dim = arr.shape
    blocks_per_ct = slot // seq_len
    exp = np.zeros(slot, dtype=np.float64)
    for block in range(blocks_per_ct):
        gb = ct_ind * blocks_per_ct + block
        if gb >= virtual_heads * head_dim:
            continue
        d = gb // virtual_heads
        h = gb % virtual_heads
        if h >= heads:
            continue
        exp[block * seq_len:(block + 1) * seq_len] = arr[h, :, d]
    return exp


def legacy_v_ct(v, ct_ind, slot=16384, seq_len=128):
    half_slot = slot // 2
    exp = np.zeros(slot, dtype=np.float64)
    for off, head in ((0, 2 * ct_ind), (half_slot, 2 * ct_ind + 1)):
        if head >= v.shape[0]:
            continue
        for d in range(v.shape[2]):
            start = off + d * seq_len
            exp[start:start + seq_len] = v[head, :, d]
    return exp


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: compare_mhp_all_qkv_inputs.py DUMP")
    tags, cts = parse_dump(sys.argv[1])
    ref = np.load("dataset/quantize/mrpc_uniform/ref/block2_L0_S0.npz")
    heads = ref["Q"].shape[0]
    virtual_heads = 16 if heads == 12 else heads
    qkv_cts = virtual_heads * ref["Q"].shape[2] // (16384 // 128)
    print(
        f"parsed_cts={len(cts)} heads={heads} "
        f"virtual_heads={virtual_heads} qkv_cts/kind={qkv_cts}"
    )
    if len(cts) < 3 * qkv_cts:
        raise SystemExit(f"dump has too few cts: {len(cts)}")

    maxima = []
    for i in range(qkv_cts):
        maxima.append(stats(f"Q ct{i}", cts[i],
                            mhp_all_qk_ct(ref["Q"], i, virtual_heads)))
    for i in range(qkv_cts):
        maxima.append(stats(f"K ct{i}", cts[qkv_cts + i],
                            mhp_all_qk_ct(ref["K"], i, virtual_heads)))
    for i in range(heads // 2):
        maxima.append(stats(f"V ct{i}", cts[2 * qkv_cts + i],
                            legacy_v_ct(ref["V"], i)))
    ok = all(m < 5e-3 for m in maxima)
    print("PASS" if ok else "FAIL threshold=0.005")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
