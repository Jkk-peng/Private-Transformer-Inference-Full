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


def qk_exp_ct(qk, ct_ind, slot=16384, seq_len=128, head_pack=4,
              slice_cols=16):
    half_slot = slot // 2
    diag_pairs = seq_len // (2 * slice_cols)
    gh = ct_ind // diag_pairs
    dp = ct_ind % diag_pairs
    exp = np.zeros(slot, dtype=np.float64)
    p = np.arange(seq_len)
    for half in (0, 1):
        for h_local in range(head_pack):
            head = gh * head_pack + h_local
            for t_local in range(slice_cols):
                t = (2 * dp + half) * slice_cols + t_local
                q = (p + t) % seq_len
                off = half * half_slot + (h_local * slice_cols + t_local) * seq_len
                exp[off + p] = qk[head, p, q]
    return exp


def v_exp_ct(v, ct_ind, slot=16384, seq_len=128):
    half_slot = slot // 2
    pair = ct_ind
    exp = np.zeros(slot, dtype=np.float64)
    p = np.arange(seq_len)
    for off, head in ((0, 2 * pair), (half_slot, 2 * pair + 1)):
        for k in range(64):
            exp[off + k * seq_len + p] = v[head, p, k]
    return exp


def main():
    if len(sys.argv) < 3 or sys.argv[2] not in ("real", "delta"):
        raise SystemExit(
            "usage: compare_mhp4_slots.py DUMP real | "
            "compare_mhp4_slots.py DUMP delta HEAD ROW COL [VALUE]"
        )
    dump = sys.argv[1]
    mode = sys.argv[2]
    cts = parse_dump(dump)
    ref = np.load("dataset/quantize/mrpc_uniform/ref/block2_L0_S0.npz")
    print(f"mode={mode}; parsed_cts={len(cts)}")
    if len(cts) < 18:
        raise SystemExit(f"dump has too few cts: {len(cts)}")

    maxima = []
    if mode == "real":
        qk = ref["QK_raw"]
        for ct_ind in range(12):
            maxima.append(stats(f"QK ct{ct_ind}", cts[ct_ind],
                                qk_exp_ct(qk, ct_ind)))
        maxima.append(stats("V ct12", cts[12], v_exp_ct(ref["V"], 0)))
        threshold = 2e-2
    else:
        if len(sys.argv) not in (6, 7):
            raise SystemExit("delta mode requires HEAD ROW COL [VALUE]")
        head = int(sys.argv[3])
        row = int(sys.argv[4])
        col = int(sys.argv[5])
        value = float(sys.argv[6]) if len(sys.argv) == 7 else 1.0
        h1 = ref["H1"][:, row]
        qk = np.zeros((12, 128, 128), dtype=np.float64)
        qk[head] = np.outer(value * h1, value * h1)
        qk_ct = (head // 4) * 4
        for ct_ind in range(qk_ct, qk_ct + 4):
            maxima.append(stats(f"QK ct{ct_ind}", cts[ct_ind],
                                qk_exp_ct(qk, ct_ind)))
        v = np.zeros((12, 128, 64), dtype=np.float64)
        v[head, :, col] = value * h1
        v_idx = 12 + head // 2
        maxima.append(stats(f"V ct{v_idx}", cts[v_idx],
                            v_exp_ct(v, head // 2)))
        threshold = 5e-3

    ok = all(m < threshold for m in maxima)
    print("PASS" if ok else f"FAIL threshold={threshold}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
