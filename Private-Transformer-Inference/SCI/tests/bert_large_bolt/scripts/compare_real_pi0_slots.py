import sys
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


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: compare_real_pi0_slots.py DUMP")
    cts = parse_dump(sys.argv[1])
    ref = np.load("dataset/quantize/mrpc_uniform/ref/block2_L0_S0.npz")
    qk = ref["QK_raw"]
    v = ref["V"]

    slot = 16384
    half = slot // 2
    seq_len = 128
    num_col_per_ct = 64

    print(f"real pi0; parsed_cts={len(cts)}")
    if len(cts) < 18:
        raise SystemExit(f"dump has too few cts: {len(cts)}")

    maxima = []
    for c in (0, 1):
        exp = np.zeros(slot)
        for off, head in ((0, 0), (half, 1)):
            for t_local in range(num_col_per_ct):
                t_global = c * num_col_per_ct + t_local
                p = np.arange(seq_len)
                q = (p + t_global) % seq_len
                exp[off + t_local * seq_len + p] = qk[head, p, q]
        maxima.append(stats(f"QK ct{c}", cts[c], exp))

    exp_v = np.zeros(slot)
    for off, head in ((0, 0), (half, 1)):
        for k in range(64):
            p = np.arange(seq_len)
            exp_v[off + k * seq_len + p] = v[head, p, k]
    maxima.append(stats("V ct12", cts[12], exp_v))

    threshold = 2e-2
    ok = all(m < threshold for m in maxima)
    print("PASS" if ok else f"FAIL threshold={threshold}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
