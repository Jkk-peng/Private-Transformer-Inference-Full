#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np


def load_module(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("dump_plain_step_trace", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def save(path: pathlib.Path, values):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    with path.open("w") as f:
        for v in arr:
            f.write(f"{float(v):.17g}\n")


def mhp_all_qk_slots(d, head_arrays):
    slot = d.SLOT
    seq = d.SEQ_LEN
    blocks_per_ct = slot // seq
    virtual_heads = 16
    cts_per_kind = virtual_heads * d.HEAD_DIM // blocks_per_ct
    out = np.zeros(cts_per_kind * slot, dtype=np.float64)
    for pack in range(cts_per_kind):
        for s in range(slot):
            local_block = s // seq
            row = s % seq
            global_block = pack * blocks_per_ct + local_block
            out_col = global_block // virtual_heads
            head = global_block % virtual_heads
            if head < d.HEADS and out_col < d.HEAD_DIM:
                out[pack * slot + s] = head_arrays[head][row, out_col]
    return out


def main():
    repo = pathlib.Path(sys.argv[1]).resolve()
    weights_dir = pathlib.Path(sys.argv[2]).resolve()
    sample_id = int(sys.argv[3])
    out_dir = pathlib.Path(sys.argv[4]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    d = load_module(repo / "SCI/tests/bert_large_bolt/scripts/dump_plain_step_trace.py")
    ns = d.load_bert_namespace(repo)
    ns["w_scale"] = np.loadtxt(weights_dir / "w_scale.txt", delimiter=",").astype(int)
    ns["b_scale"] = np.loadtxt(weights_dir / "b_scale.txt", delimiter=",").astype(int)
    w = d.load_weights(weights_dir)
    h_int = d.mat(weights_dir, f"inputs_{sample_id}_data.txt")
    layer = 0

    h_real = h_int / float(1 << d.SCALE)
    w_scale = int(ns["w_scale"][0, layer])
    b_scale = int(ns["b_scale"][0, layer])
    q_heads = []
    k_heads = []
    v_heads = []
    for hidx in range(d.HEADS):
        q_heads.append(
            np.matmul(h_real, w.Wq[layer][hidx] / float(1 << w_scale))
            + w.Bq[layer][hidx] / float(1 << b_scale)
        )
        k_heads.append(
            np.matmul(h_real, w.Wk[layer][hidx] / float(1 << w_scale))
            + w.Bk[layer][hidx] / float(1 << b_scale)
        )
        v_heads.append(
            np.matmul(h_real, w.Wv[layer][hidx] / float(1 << w_scale))
            + w.Bv[layer][hidx] / float(1 << b_scale)
        )

    save(out_dir / "L0_Q_mhp_all_ckks_real.txt", mhp_all_qk_slots(d, q_heads))
    save(out_dir / "L0_K_mhp_all_ckks_real.txt", mhp_all_qk_slots(d, k_heads))
    save(out_dir / "L0_V_feature_major_ckks_real.txt",
         d.feature_major_slots(np.hstack(v_heads)))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
