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


def summarize(name: str, got: np.ndarray, exp: np.ndarray) -> str:
    got = np.asarray(got, dtype=np.float64).reshape(-1)
    exp = np.asarray(exp, dtype=np.float64).reshape(-1)
    n = min(got.size, exp.size)
    got = got[:n]
    exp = exp[:n]
    diff = got - exp
    idx = int(np.argmax(np.abs(diff)))
    corr = np.nan
    if np.std(got) > 0 and np.std(exp) > 0:
        corr = float(np.corrcoef(got, exp)[0, 1])
    return (
        f"{name}: max={np.max(np.abs(diff)):.9g} "
        f"rmse={np.sqrt(np.mean(diff * diff)):.9g} "
        f"mae={np.mean(np.abs(diff)):.9g} corr={corr:.9g} "
        f"got_abs={np.max(np.abs(got)):.9g} exp_abs={np.max(np.abs(exp)):.9g} "
        f"idx={idx} block={idx // SEQ_LEN} row={idx % SEQ_LEN} "
        f"got={got[idx]:.9g} exp={exp[idx]:.9g}"
    )


def pack_softmax(soft: np.ndarray, ct_i: int) -> np.ndarray:
    out = np.zeros(SLOT, dtype=np.float64)
    for slot_i in range(SLOT):
        block = slot_i // SEQ_LEN
        row = slot_i % SEQ_LEN
        global_block = ct_i * (SLOT // SEQ_LEN) + block
        d = global_block // VIRTUAL_HEADS
        head = global_block % VIRTUAL_HEADS
        if d < SEQ_LEN and head < HEADS:
            out[slot_i] = soft[head, row, d]
    return out


def pack_vt(v: np.ndarray, ct_i: int) -> np.ndarray:
    out = np.zeros(SLOT, dtype=np.float64)
    for slot_i in range(SLOT):
        block = slot_i // SEQ_LEN
        row = slot_i % SEQ_LEN
        global_block = ct_i * (SLOT // SEQ_LEN) + block
        d = global_block // VIRTUAL_HEADS
        head = global_block % VIRTUAL_HEADS
        if d < SEQ_LEN and head < HEADS and row < HEAD_DIM:
            out[slot_i] = v[head, d, row]
    return out


def main() -> None:
    repo = pathlib.Path(sys.argv[1]).resolve()
    weights_dir = pathlib.Path(sys.argv[2]).resolve()
    sample_id = int(sys.argv[3])
    dump_dir = pathlib.Path(sys.argv[4]).resolve()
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

    for ci in range(VIRTUAL_HEADS):
        s_file = dump_dir / f"block4_step4_S_giant_ci{ci}.txt"
        v_file = dump_dir / f"block4_step4_V_baby_ci{ci}.txt"
        if s_file.exists():
            print(summarize(f"S_giant_ci{ci}", read_vec(s_file), pack_softmax(soft, ci)))
        if v_file.exists():
            print(summarize(f"V_baby_ci{ci}", read_vec(v_file), pack_vt(v, ci)))


if __name__ == "__main__":
    main()
