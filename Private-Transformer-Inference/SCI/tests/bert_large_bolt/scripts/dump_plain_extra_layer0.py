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


def main():
    repo = pathlib.Path(sys.argv[1]).resolve()
    weights_dir = pathlib.Path(sys.argv[2]).resolve()
    sample_id = int(sys.argv[3])
    out_dir = pathlib.Path(sys.argv[4]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    d = load_module(pathlib.Path(__file__).resolve().parent / "dump_plain_step_trace.py")
    ns = d.load_bert_namespace(repo)
    ns["x_scale"] = np.loadtxt(weights_dir / "x_scale.txt", delimiter=",").astype(int)
    ns["w_scale"] = np.loadtxt(weights_dir / "w_scale.txt", delimiter=",").astype(int)
    ns["b_scale"] = np.loadtxt(weights_dir / "b_scale.txt", delimiter=",").astype(int)
    w = d.load_weights(weights_dir)
    h = d.mat(weights_dir, f"inputs_{sample_id}_data.txt")
    mask = d.mat(weights_dir, f"inputs_{sample_id}_mask.txt").reshape(-1)
    layer = 0
    save(out_dir / "L0_input_feature_major_real.txt",
         d.feature_major_slots(h / float(1 << d.SCALE)))

    qk_int, softmax_int, v_heads, att_res = d.linear1_trace(ns, h, mask, w, layer)
    h_scaled = np.floor(h / (2 ** int(12 - ns["x_scale"][0, layer])))
    q_heads = []
    k_heads = []
    q_no_bias = []
    k_no_bias = []
    q_bias = []
    k_bias = []
    for hidx in range(d.HEADS):
        q_prod = np.matmul(h_scaled, w.Wq[layer][hidx])
        k_prod = np.matmul(h_scaled, w.Wk[layer][hidx])
        q_no_bias.append(q_prod)
        k_no_bias.append(k_prod)
        q_bias.append(np.tile(w.Bq[layer][hidx], (d.SEQ_LEN, 1)))
        k_bias.append(np.tile(w.Bk[layer][hidx], (d.SEQ_LEN, 1)))
        q_heads.append(q_prod + w.Bq[layer][hidx])
        k_heads.append(k_prod + w.Bk[layer][hidx])
    v_concat = np.hstack([v_heads[hidx] for hidx in range(d.HEADS)])
    v_no_bias = []
    v_bias = []
    for hidx in range(d.HEADS):
        prod = np.matmul(h_scaled, w.Wv[layer][hidx])
        v_no_bias.append(prod)
        v_bias.append(np.tile(w.Bv[layer][hidx], (d.SEQ_LEN, 1)))
    v_no_bias_concat = np.hstack(v_no_bias)
    v_bias_concat = np.hstack(v_bias)
    b_scale = int(ns["b_scale"][0, layer])
    save(out_dir / "L0_qk_input_plain_all_heads.txt",
         qk_int.reshape(-1) / float(1 << d.SCALE))
    qk_masked = qk_int.copy()
    qk_masked += mask[:d.SEQ_LEN].reshape(1, 1, d.SEQ_LEN) * (1 << d.SCALE)
    save(out_dir / "L0_qk_input_plain_masked_all_heads.txt",
         qk_masked.reshape(-1) / float(1 << d.SCALE))
    save(out_dir / "L0_softmax_plain_all_heads.txt",
         softmax_int.reshape(-1) / float(1 << d.SCALE))
    save(out_dir / "L0_v_semantic_bscale.txt",
         d.feature_major_slots(v_concat / float(1 << b_scale)))
    save(out_dir / "L0_v_no_bias_semantic_bscale.txt",
         d.feature_major_slots(v_no_bias_concat / float(1 << b_scale)))
    save(out_dir / "L0_v_bias_semantic_bscale.txt",
         d.feature_major_slots(v_bias_concat / float(1 << b_scale)))

    def mhp_all_qk_slots(head_arrays):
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

    save(out_dir / "L0_Q_mhp_all_semantic_bscale.txt",
         mhp_all_qk_slots(q_heads) / float(1 << b_scale))
    save(out_dir / "L0_K_mhp_all_semantic_bscale.txt",
         mhp_all_qk_slots(k_heads) / float(1 << b_scale))
    save(out_dir / "L0_Q_no_bias_mhp_all_semantic_bscale.txt",
         mhp_all_qk_slots(q_no_bias) / float(1 << b_scale))
    save(out_dir / "L0_K_no_bias_mhp_all_semantic_bscale.txt",
         mhp_all_qk_slots(k_no_bias) / float(1 << b_scale))
    save(out_dir / "L0_Q_bias_mhp_all_semantic_bscale.txt",
         mhp_all_qk_slots(q_bias) / float(1 << b_scale))
    save(out_dir / "L0_K_bias_mhp_all_semantic_bscale.txt",
         mhp_all_qk_slots(k_bias) / float(1 << b_scale))
    save(out_dir / "L0_attention_res_semantic.txt",
         d.feature_major_slots(att_res / float(1 << (b_scale + d.SCALE))))

    h4_pre = d.linear2_trace(ns, att_res, h, w, layer)
    save(out_dir / "L0_h4_pre_linear2_real.txt", d.feature_major_slots(h4_pre))
    x4, sigma4, sigma4_inv = d.layer_norm_parts(h4_pre)
    save(out_dir / "L0_x4_real.txt", d.feature_major_slots(x4))
    save(out_dir / "L0_sigma4_real.txt", sigma4)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
