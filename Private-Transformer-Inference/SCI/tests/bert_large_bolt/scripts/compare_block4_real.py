#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import math
import pathlib
import sys

import numpy as np


SEQ_LEN = 128
HIDDEN = 768
HEADS = 12
HEAD_DIM = 64
VIRTUAL_HEADS = 16
SLOT = 16384
SCALE = 12


def load_module(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("dump_plain_step_trace", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def read_vec(path: pathlib.Path) -> np.ndarray:
    vals = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        vals.append(float(line.split()[0]))
    return np.asarray(vals, dtype=np.float64)


def stats(name: str, got: np.ndarray, exp: np.ndarray):
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    exp = np.asarray(exp, dtype=np.float64).reshape(-1)
    n = min(got.size, exp.size)
    got = got[:n]
    exp = exp[:n]
    d = got - exp
    corr = np.nan
    if np.std(got) > 0 and np.std(exp) > 0:
        corr = float(np.corrcoef(got, exp)[0, 1])
    idx = int(np.argmax(np.abs(d)))
    print(
        f"{name}: n={n} got_abs={np.max(np.abs(got)):.9g} "
        f"exp_abs={np.max(np.abs(exp)):.9g} max={np.max(np.abs(d)):.9g} "
        f"rmse={np.sqrt(np.mean(d*d)):.9g} mae={np.mean(np.abs(d)):.9g} "
        f"corr={corr:.12g} mean_diff={np.mean(d):.9g} "
        f"idx={idx} got={got[idx]:.9g} exp={exp[idx]:.9g}"
    )


def pack_softmax_mhp(soft: np.ndarray, ct_i: int) -> np.ndarray:
    out = np.zeros(SLOT, dtype=np.float64)
    for slot_i in range(SLOT):
        block = slot_i // SEQ_LEN
        row = slot_i % SEQ_LEN
        global_block = ct_i * (SLOT // SEQ_LEN) + block
        d = global_block // VIRTUAL_HEADS
        head = global_block % VIRTUAL_HEADS
        if head < HEADS and d < SEQ_LEN:
            out[slot_i] = soft[head, row, d]
    return out


def pack_vt_mhp(v: np.ndarray, ct_i: int) -> np.ndarray:
    out = np.zeros(SLOT, dtype=np.float64)
    for slot_i in range(SLOT):
        block = slot_i // SEQ_LEN
        row = slot_i % SEQ_LEN
        global_block = ct_i * (SLOT // SEQ_LEN) + block
        d = global_block // VIRTUAL_HEADS
        head = global_block % VIRTUAL_HEADS
        if head < HEADS and d < SEQ_LEN and row < HEAD_DIM:
            out[slot_i] = v[head, d, row]
    return out


def pack_sv_diag(att: np.ndarray, out_idx: int) -> np.ndarray:
    out = np.zeros(SLOT, dtype=np.float64)
    for slot_i in range(SLOT):
        block = slot_i // SEQ_LEN
        row = slot_i % SEQ_LEN
        gb = out_idx * (SLOT // SEQ_LEN) + block
        t = gb // HEADS
        head = gb % HEADS
        col = (row + t) % SEQ_LEN
        if head < HEADS and col < HEAD_DIM:
            out[slot_i] = att[head, row, col]
    return out


def main():
    repo = pathlib.Path(sys.argv[1]).resolve()
    weights_dir = pathlib.Path(sys.argv[2]).resolve()
    sample_id = int(sys.argv[3])
    secure_dir = pathlib.Path(sys.argv[4]).resolve()
    no_sqrt = bool(int(sys.argv[5])) if len(sys.argv) > 5 else True

    d = load_module(repo / "SCI/tests/bert_large_bolt/scripts/dump_plain_step_trace.py")
    ns = d.load_bert_namespace(repo)
    ns["w_scale"] = np.loadtxt(weights_dir / "w_scale.txt", delimiter=",").astype(int)
    ns["b_scale"] = np.loadtxt(weights_dir / "b_scale.txt", delimiter=",").astype(int)
    w = d.load_weights(weights_dir)
    h = d.mat(weights_dir, f"inputs_{sample_id}_data.txt") / float(1 << SCALE)
    mask = d.mat(weights_dir, f"inputs_{sample_id}_mask.txt").reshape(-1)
    att_mask = np.where(mask[:SEQ_LEN] < 0, -10000.0, 0.0)

    layer = 0

    def wreal(arr, row):
        return arr / float(1 << int(ns["w_scale"][row, layer]))

    def breal(arr, row):
        return arr / float(1 << int(ns["b_scale"][row, layer]))

    q = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    k = np.zeros_like(q)
    v = np.zeros_like(q)
    soft = np.zeros((HEADS, SEQ_LEN, SEQ_LEN), dtype=np.float64)
    att = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    for head in range(HEADS):
        q[head] = h @ wreal(w.Wq[layer][head], 0) + breal(w.Bq[layer][head], 0)
        k[head] = h @ wreal(w.Wk[layer][head], 0) + breal(w.Bk[layer][head], 0)
        v[head] = h @ wreal(w.Wv[layer][head], 0) + breal(w.Bv[layer][head], 0)
        scores = q[head] @ k[head].T
        if not no_sqrt:
            scores = scores / math.sqrt(HEAD_DIM)
        scores = scores + att_mask.reshape(1, -1)
        scores = scores - scores.max(axis=-1, keepdims=True)
        e = np.exp(scores)
        soft[head] = e / e.sum(axis=-1, keepdims=True)
        att[head] = soft[head] @ v[head]

    stats(
        "block4_mpc2ckks_softmax_input_0",
        read_vec(secure_dir / "block4_mpc2ckks_softmax_input_0.txt"),
        pack_softmax_mhp(soft, 0),
    )
    stats(
        "block4_mpc2ckks_v_input_0",
        read_vec(secure_dir / "block4_mpc2ckks_v_input_0.txt"),
        pack_vt_mhp(v, 0),
    )
    stats(
        "block4_step4_result_0/after_softmax_v_ct0",
        read_vec(secure_dir / "block4_step4_result_0.txt"),
        pack_sv_diag(att, 0),
    )


if __name__ == "__main__":
    main()
