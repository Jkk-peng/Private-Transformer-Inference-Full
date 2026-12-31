#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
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


def save(path: pathlib.Path, values, meta=None):
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    with path.open("w") as f:
        if meta:
            f.write("# " + json.dumps(meta, sort_keys=True) + "\n")
        for v in arr:
            f.write(f"{float(v):.17g}\n")


def layer_norm(x, gamma, beta, eps=1e-12):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def layer_norm_parts(x, d):
    mean = x.mean(axis=-1, keepdims=True)
    x_avg = x - mean
    var = (x_avg * x_avg).mean(axis=-1)
    sigma_inv = 1.0 / np.sqrt(var + 1e-12)
    return x_avg, var, sigma_inv


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def main():
    repo = pathlib.Path(sys.argv[1]).resolve()
    weights_dir = pathlib.Path(sys.argv[2]).resolve()
    sample_id = int(sys.argv[3])
    layers = int(sys.argv[4])
    out_dir = pathlib.Path(sys.argv[5]).resolve()
    no_sqrt = bool(int(sys.argv[6])) if len(sys.argv) > 6 else False
    out_dir.mkdir(parents=True, exist_ok=True)

    d = load_module(repo / "SCI/tests/bert_large_bolt/scripts/dump_plain_step_trace.py")
    ns = d.load_bert_namespace(repo)
    ns["w_scale"] = np.loadtxt(weights_dir / "w_scale.txt", delimiter=",").astype(int)
    ns["b_scale"] = np.loadtxt(weights_dir / "b_scale.txt", delimiter=",").astype(int)
    w = d.load_weights(weights_dir)
    h = d.mat(weights_dir, f"inputs_{sample_id}_data.txt") / float(1 << d.SCALE)
    mask = d.mat(weights_dir, f"inputs_{sample_id}_mask.txt").reshape(-1)
    att_mask = np.where(mask[:d.SEQ_LEN] < 0, -10000.0, 0.0)

    def wreal(arr, row, layer):
        return arr / float(1 << int(ns["w_scale"][row, layer]))

    def breal(arr, row, layer):
        return arr / float(1 << int(ns["b_scale"][row, layer]))

    for layer in range(layers):
        save(out_dir / f"L{layer}_step2_OUT_LNpart2_residual.txt", d.feature_major_slots(h))
        q = []
        k = []
        v = []
        for head in range(d.HEADS):
            q.append(h @ wreal(w.Wq[layer][head], 0, layer) + breal(w.Bq[layer][head], 0, layer))
            k.append(h @ wreal(w.Wk[layer][head], 0, layer) + breal(w.Bk[layer][head], 0, layer))
            v.append(h @ wreal(w.Wv[layer][head], 0, layer) + breal(w.Bv[layer][head], 0, layer))
        heads = []
        soft = []
        for head in range(d.HEADS):
            scores = q[head] @ k[head].T
            if not no_sqrt:
                scores = scores / np.sqrt(d.HEAD_DIM)
            scores = scores + att_mask.reshape(1, -1)
            save(out_dir / f"L{layer}_step3_INPUT_row_scores_head{head}.txt", scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            prob = np.exp(scores)
            prob = prob / prob.sum(axis=-1, keepdims=True)
            soft.append(prob)
            heads.append(prob @ v[head])
        att = np.hstack(heads)
        save(out_dir / f"L{layer}_step3_OUT_softmax_qk_.txt", np.asarray(soft))
        att_out = att @ wreal(w.Wo[layer], 1, layer) + breal(w.Bo[layer], 1, layer)
        h4_pre = att_out + h
        x4, var4, sig4 = layer_norm_parts(h4_pre, d)
        save(out_dir / f"L{layer}_step4_OUT_x_flat_avg.txt", d.feature_major_slots(x4))
        save(out_dir / f"L{layer}_step4_OUT_sigma_flat.txt", var4)
        h4 = layer_norm(h4_pre, w.Wln1[layer] / float(1 << d.SCALE),
                        w.Bln1[layer] / float(1 << d.SCALE))
        ff = h4 @ wreal(w.Wi1[layer], 2, layer) + breal(w.Bi1[layer], 2, layer)
        ff_gelu = gelu_tanh(ff)
        save(out_dir / f"L{layer}_step6_OUT_x_array.txt", d.feature_major_slots(ff, slot=d.SLOT))
        save(out_dir / f"L{layer}_step7_OUT_post_gelu.txt", d.feature_major_slots(ff_gelu, slot=d.SLOT))
        ff2 = ff_gelu @ wreal(w.Wi2[layer], 3, layer) + breal(w.Bi2[layer], 3, layer)
        h8_pre = ff2 + h4
        save(out_dir / f"L{layer}_step8_OUT_ffn2.txt", d.feature_major_slots(ff2))
        x8, var8, sig8 = layer_norm_parts(h8_pre, d)
        save(out_dir / f"L{layer}_step8_OUT_x_flat_avg.txt", d.feature_major_slots(x8))
        save(out_dir / f"L{layer}_step8_OUT_sigma_flat.txt", var8)
        h = layer_norm(h8_pre, w.Wln2[layer] / float(1 << d.SCALE),
                       w.Bln2[layer] / float(1 << d.SCALE))
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
