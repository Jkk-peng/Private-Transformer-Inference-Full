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


def layer_norm(x, gamma, beta, eps=1e-12):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))


def main():
    repo = pathlib.Path(sys.argv[1]).resolve()
    weights_dir = pathlib.Path(sys.argv[2]).resolve()
    sample_id = int(sys.argv[3])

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

    for layer in range(12):
        q = []
        k = []
        v = []
        for head in range(d.HEADS):
            q.append(h @ wreal(w.Wq[layer][head], 0, layer) + breal(w.Bq[layer][head], 0, layer))
            k.append(h @ wreal(w.Wk[layer][head], 0, layer) + breal(w.Bk[layer][head], 0, layer))
            v.append(h @ wreal(w.Wv[layer][head], 0, layer) + breal(w.Bv[layer][head], 0, layer))
        heads = []
        for head in range(d.HEADS):
            scores = (q[head] @ k[head].T) / np.sqrt(d.HEAD_DIM)
            scores = scores + att_mask.reshape(1, -1)
            scores = scores - scores.max(axis=-1, keepdims=True)
            prob = np.exp(scores)
            prob = prob / prob.sum(axis=-1, keepdims=True)
            heads.append(prob @ v[head])
        att = np.hstack(heads)
        att_out = att @ wreal(w.Wo[layer], 1, layer) + breal(w.Bo[layer], 1, layer)
        h = layer_norm(att_out + h, w.Wln1[layer] / float(1 << d.SCALE),
                       w.Bln1[layer] / float(1 << d.SCALE))
        ff = h @ wreal(w.Wi1[layer], 2, layer) + breal(w.Bi1[layer], 2, layer)
        ff = gelu_tanh(ff)
        ff2 = ff @ wreal(w.Wi2[layer], 3, layer) + breal(w.Bi2[layer], 3, layer)
        h = layer_norm(ff2 + h, w.Wln2[layer] / float(1 << d.SCALE),
                       w.Bln2[layer] / float(1 << d.SCALE))

    pool = np.tanh(h[0] @ (w.Wp / float(1 << d.SCALE)) + w.Bp / float(1 << d.SCALE))
    logits = pool @ (w.Wc / float(1 << d.SCALE)) + w.Bc / float(1 << d.SCALE)
    print("logits", logits.tolist())
    print("pred", int(np.argmax(logits)))


if __name__ == "__main__":
    main()
