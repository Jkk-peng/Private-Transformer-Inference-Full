#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np


SEQ_LEN = 128
HIDDEN = 768
HEADS = 12
HEAD_DIM = 64
SLOT = 16384
SCALE = 12


def load_module(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("dump_plain_step_trace", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_dump(path: pathlib.Path):
    cts = []
    tags = []
    for line in path.read_text().splitlines():
        toks = line.split()
        if len(toks) < 5:
            continue
        tags.append(toks[:4])
        cts.append(np.array([float(x) for x in toks[4:]], dtype=np.float64))
    return tags, cts


def qk_exp_ct(qk, ct_ind):
    blocks_per_ct = SLOT // SEQ_LEN
    exp = np.zeros(SLOT, dtype=np.float64)
    p = np.arange(SEQ_LEN)
    for block in range(blocks_per_ct):
        gb = ct_ind * blocks_per_ct + block
        if gb >= HEADS * SEQ_LEN:
            continue
        diag = gb // HEADS
        head = gb % HEADS
        q = (p + diag) % SEQ_LEN
        exp[block * SEQ_LEN + p] = qk[head, p, q]
    return exp


def v_exp_ct(v, ct_ind):
    half_slot = SLOT // 2
    exp = np.zeros(SLOT, dtype=np.float64)
    p = np.arange(SEQ_LEN)
    for off, head in ((0, 2 * ct_ind), (half_slot, 2 * ct_ind + 1)):
        if head >= HEADS:
            continue
        for k in range(HEAD_DIM):
            exp[off + k * SEQ_LEN + p] = v[head, p, k]
    return exp


def stats(name, got, exp):
    d = got - exp
    corr = np.nan
    if np.std(got) > 0 and np.std(exp) > 0:
        corr = float(np.corrcoef(got, exp)[0, 1])
    return {
        "name": name,
        "max": float(np.max(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "mae": float(np.mean(np.abs(d))),
        "corr": corr,
        "got_abs": float(np.max(np.abs(got))),
        "exp_abs": float(np.max(np.abs(exp))),
        "mean_diff": float(np.mean(d)),
    }


def main():
    repo = pathlib.Path(sys.argv[1]).resolve()
    weights_dir = pathlib.Path(sys.argv[2]).resolve()
    sample_id = int(sys.argv[3])
    dump_path = pathlib.Path(sys.argv[4]).resolve()

    d = load_module(repo / "SCI/tests/bert_large_bolt/scripts/dump_plain_step_trace.py")
    ns = d.load_bert_namespace(repo)
    ns["w_scale"] = np.loadtxt(weights_dir / "w_scale.txt", delimiter=",").astype(int)
    ns["b_scale"] = np.loadtxt(weights_dir / "b_scale.txt", delimiter=",").astype(int)
    w = d.load_weights(weights_dir)
    h_real = d.mat(weights_dir, f"inputs_{sample_id}_data.txt") / float(1 << SCALE)
    layer = 0
    w_scale = int(ns["w_scale"][0, layer])
    b_scale = int(ns["b_scale"][0, layer])

    q = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    k = np.zeros_like(q)
    v = np.zeros_like(q)
    for head in range(HEADS):
        q[head] = h_real @ (w.Wq[layer][head] / float(1 << w_scale)) + w.Bq[layer][head] / float(1 << b_scale)
        k[head] = h_real @ (w.Wk[layer][head] / float(1 << w_scale)) + w.Bk[layer][head] / float(1 << b_scale)
        v[head] = h_real @ (w.Wv[layer][head] / float(1 << w_scale)) + w.Bv[layer][head] / float(1 << b_scale)
    qk = np.zeros((HEADS, SEQ_LEN, SEQ_LEN), dtype=np.float64)
    for head in range(HEADS):
        qk[head] = q[head] @ k[head].T

    tags, cts = parse_dump(dump_path)
    rows = []
    for ct in range(HEADS):
        rows.append(stats(f"QK ct{ct}", cts[ct], qk_exp_ct(qk, ct)))
    for ct in range(HEADS // 2):
        rows.append(stats(f"V ct{ct}", cts[HEADS + ct], v_exp_ct(v, ct)))
    for r in rows:
        print(
            f"{r['name']} max={r['max']:.9g} rmse={r['rmse']:.9g} "
            f"mae={r['mae']:.9g} corr={r['corr']:.12g} "
            f"got_abs={r['got_abs']:.9g} exp_abs={r['exp_abs']:.9g} "
            f"mean_diff={r['mean_diff']:.9g}"
        )
    print(
        "AGG max={:.9g} rmse_mean={:.9g} mae_mean={:.9g}".format(
            max(r["max"] for r in rows),
            float(np.mean([r["rmse"] for r in rows])),
            float(np.mean([r["mae"] for r in rows])),
        )
    )


if __name__ == "__main__":
    main()
