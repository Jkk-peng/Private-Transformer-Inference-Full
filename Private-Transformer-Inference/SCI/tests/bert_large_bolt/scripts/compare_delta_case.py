import sys
import os
from pathlib import Path

import numpy as np


def parse_dump(path):
    cts = []
    for line in Path(path).read_text().splitlines():
        toks = line.split()
        if len(toks) < 5:
            continue
        cts.append(np.array([float(x) for x in toks[4:]], dtype=np.float64))
    return cts


def corr(a, b):
    if np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def stats(name, got, exp, half):
    d = got - exp
    half_n = got.size // 2
    lower = int((np.abs(got[:half_n]) > 1e-3).sum())
    upper = int((np.abs(got[half_n:]) > 1e-3).sum())
    print(
        f"{name} max {np.abs(d).max():.9g} "
        f"rmse {np.sqrt(np.mean(d*d)):.9g} "
        f"corr {corr(got, exp):.12g} "
        f"lower_active {lower} upper_active {upper} "
        f"active_half {half}"
    )
    return float(np.abs(d).max())


def main():
    if len(sys.argv) not in (5, 6):
        raise SystemExit("usage: compare_delta_case.py DUMP HEAD ROW COL [VALUE]")
    dump, head, row, col = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    value = float(sys.argv[5]) if len(sys.argv) == 6 else 1.0
    cts = parse_dump(dump)
    ref = np.load("dataset/quantize/mrpc_uniform/ref/block2_L0_S0.npz")
    h1 = ref["H1"][:, row]

    slot = 16384
    half = slot // 2
    seq_len = 128
    num_col_per_ct = 64
    off = half if head % 2 else 0
    active_half = "upper" if head % 2 else "lower"
    pair = head // 2

    print(f"case h={head} row={row} col={col} value={value:g}; parsed_cts={len(cts)}")
    if len(cts) < 18:
        raise SystemExit(f"dump has too few cts: {len(cts)}")

    maxima = []
    skip_qk = os.getenv("BLB_COMPARE_V_ONLY", "0") not in ("", "0")
    if not skip_qk:
        outer = np.outer(value * h1, value * h1)
        for c in (0, 1):
            exp = np.zeros(slot)
            for t_local in range(num_col_per_ct):
                t_global = c * num_col_per_ct + t_local
                p = np.arange(seq_len)
                q = (p + t_global) % seq_len
                exp[off + t_local * seq_len + p] = outer[p, q]
            maxima.append(stats(f"QK ct{c}", cts[c], exp, active_half))

    v_idx = 12 + pair
    exp_v = np.zeros(slot)
    p = np.arange(seq_len)
    exp_v[off + col * seq_len + p] = value * h1[p]
    maxima.append(stats(f"V ct{v_idx}", cts[v_idx], exp_v, active_half))

    threshold = 5e-3
    ok = all(m < threshold for m in maxima)
    print("PASS" if ok else f"FAIL threshold={threshold}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
