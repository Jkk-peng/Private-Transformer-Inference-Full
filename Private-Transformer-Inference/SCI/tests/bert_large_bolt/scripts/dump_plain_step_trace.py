#!/usr/bin/env python3
"""Dump a plaintext step trace matching the CKKS-MPC debug tags.

The secure binary writes revealed debug arrays when BLB_CKKS_DEBUG_DUMP_DIR is
set.  This script produces same-named plaintext reference arrays for the
end-to-end BERT path.  The default ``fixed`` mode preserves the original
integer/floor arithmetic from bert.py.  ``real`` mode dequantizes the exported
weights and activations and evaluates the same graph in floating point, without
inserting BLB fixed-point floors.  It is diagnostic-only and does not
participate in the secure computation.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import types
from dataclasses import dataclass

import numpy as np


SEQ_LEN = 128
HIDDEN = 768
INTER_DIM = 3072
HEADS = 12
HEAD_DIM = 64
SLOT = 16384
SCALE = 12


def load_approx_config(path: str | None, dataset: str, stage: str) -> dict | None:
    if not path:
        return None
    cfg_path = pathlib.Path(path)
    if not cfg_path.exists():
        raise SystemExit(f"approx config not found: {cfg_path}")
    with cfg_path.open() as f:
        cfg = json.load(f)
    try:
        schedule = [int(x) for x in cfg[dataset][stage]["gelu"]]
    except KeyError as exc:
        raise SystemExit(
            f"missing GELU schedule for dataset={dataset!r} stage={stage!r}"
        ) from exc
    coeffs = {}
    for degree, item in cfg.get("gelu_coefficients", {}).items():
        coeffs[int(degree)] = {
            "positive": [float(x) for x in item["positive"]],
            "negative": [float(x) for x in item["negative"]],
        }
    return {
        "path": str(cfg_path),
        "dataset": dataset,
        "stage": stage,
        "schedule": schedule,
        "coeffs": coeffs,
    }


def eval_piecewise_gelu_raw(
    x_int: np.ndarray,
    layer: int,
    approx_cfg: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Evaluate configured raw positive/negative GeLU polynomials.

    Coefficients are in ascending powers of real x.  This mirrors the secure
    path after HE emits the positive and negative candidates and MPC muxes by
    the sign.  Values outside [-2.7, 2.7] use the same fallback as the secure
    path: max(x, 0).
    """
    schedule = approx_cfg["schedule"]
    degree = int(schedule[layer]) if layer < len(schedule) else int(schedule[-1])
    coeff = approx_cfg["coeffs"].get(degree)
    if coeff is None:
        raise SystemExit(f"no coefficients for GELU degree {degree}")

    x_real = np.asarray(x_int, dtype=np.float64) / float(1 << SCALE)
    pos = np.zeros_like(x_real)
    neg = np.zeros_like(x_real)
    for power, c in enumerate(coeff["positive"]):
        pos += float(c) * np.power(x_real, power)
    for power, c in enumerate(coeff["negative"]):
        neg += float(c) * np.power(x_real, power)

    out = pos.copy()
    out[x_real < 0] = neg[x_real < 0]
    out[x_real > 2.7] = x_real[x_real > 2.7]
    out[x_real < -2.7] = 0.0

    stats = {
        "layer": layer,
        "degree": degree,
        "total": int(x_real.size),
        "gt_2p7": int(np.sum(x_real > 2.7)),
        "lt_neg_2p7": int(np.sum(x_real < -2.7)),
        "min": float(np.min(x_real)),
        "max": float(np.max(x_real)),
        "mean_abs": float(np.mean(np.abs(x_real))),
        "max_abs": float(np.max(np.abs(x_real))),
    }
    scale = float(1 << SCALE)
    return (
        np.floor(pos * scale),
        np.floor(neg * scale),
        np.floor(out * scale),
        stats,
    )


def safe_name(tag: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in tag) + ".txt"


def save(out_dir: pathlib.Path, tag: str, values: np.ndarray, meta: dict | None = None) -> None:
    path = out_dir / safe_name(tag)
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    with path.open("w") as f:
        if meta:
            f.write("# " + json.dumps({"tag": tag, **meta}, sort_keys=True) + "\n")
        for v in flat:
            f.write(f"{float(v):.17g}\n")


def deq(arr: np.ndarray, scale_bits: int) -> np.ndarray:
    return np.asarray(arr, dtype=np.float64) / float(1 << int(scale_bits))


def softmax_real(matrix: np.ndarray) -> np.ndarray:
    x = np.asarray(matrix, dtype=np.float64)
    z = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def gelu_exact_real(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (
        1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3)))
    )


def gelu_blb_poly_real(x: np.ndarray) -> np.ndarray:
    """Continuous version of bert.py::approx_gelu, without fixed-point floors."""
    x = np.asarray(x, dtype=np.float64)
    ax = np.abs(x)
    c1 = 0.14439048359960427
    c2 = 0.7077117131613893
    c3 = 4.5702822654246535
    c4 = 8.15444702051307
    c5 = 16.382265425072532
    y = (c1 * ax - c2) * ax + c3
    res = (y + c1 * ax - c4) * y + c5 + 0.5 * x
    res[x > 2.7] = x[x > 2.7]
    res[x < -2.7] = 0.0
    return res


def feature_major_slots(row_major: np.ndarray, slot: int = SLOT) -> np.ndarray:
    row_major = np.asarray(row_major, dtype=np.float64)
    seq_len, hidden = row_major.shape
    blocks_per_ct = slot // seq_len
    out = np.zeros(seq_len * hidden, dtype=np.float64)
    for col in range(hidden):
        ct = col // blocks_per_ct
        block = col % blocks_per_ct
        base = ct * slot + block * seq_len
        out[base:base + seq_len] = row_major[:, col]
    return out


def attention_colhead_slots(attention_res: np.ndarray, slot: int = SLOT) -> np.ndarray:
    """Pack attention output in Block4 Wo-input order: col * head + h.

    The normal hidden order is h * HEAD_DIM + col.  The optimized Block4
    softmax*V path feeds Wo in col-head order and pre-permutes Wo rows to
    match it, so internal probes must use this reference when comparing the
    decrypted `block4_linear2_input_*` payloads.
    """
    attention_res = np.asarray(attention_res, dtype=np.float64)
    colhead = np.zeros_like(attention_res)
    for col in range(HEAD_DIM):
        for head in range(HEADS):
            colhead[:, col * HEADS + head] = attention_res[:, head * HEAD_DIM + col]
    return feature_major_slots(colhead, slot=slot)


def attention_diag_slots(attention_res: np.ndarray, slot: int = SLOT) -> np.ndarray:
    """Pack attention output in the diagonal layout emitted by Block4 MHP.

    Block t/head h stores value (S*V)_h[row, (row + t) mod L].  This reference
    matches `softmax_v_mhp_all` before the diag-to-column reorder.
    """
    attention_res = np.asarray(attention_res, dtype=np.float64)
    blocks_per_ct = slot // SEQ_LEN
    total_blocks = HEADS * SEQ_LEN
    out = np.zeros(((total_blocks + blocks_per_ct - 1) // blocks_per_ct) * slot,
                   dtype=np.float64)
    for t in range(SEQ_LEN):
        for head in range(HEADS):
            global_block = t * HEADS + head
            ct = global_block // blocks_per_ct
            block = global_block % blocks_per_ct
            base = ct * slot + block * SEQ_LEN
            for row in range(SEQ_LEN):
                col = (row + t) % SEQ_LEN
                if col < HEAD_DIM:
                    out[base + row] = attention_res[row, head * HEAD_DIM + col]
    return out


def softmax_mhp_slots(softmax_heads: np.ndarray, slot: int = SLOT) -> np.ndarray:
    """Pack softmax in Block4 MHP Q-like layout.

    The secure Block4 all-head path pads 12 real heads to 16 virtual heads:
    global block d * virtual_heads + head stores S_h[row, d].
    """
    softmax_heads = np.asarray(softmax_heads, dtype=np.float64)
    virtual_heads = 16 if HEADS == 12 else HEADS
    blocks_per_ct = slot // SEQ_LEN
    pack_count = virtual_heads * SEQ_LEN // blocks_per_ct
    out = np.zeros(pack_count * slot, dtype=np.float64)
    for ct_i in range(pack_count):
        for slot_i in range(slot):
            block = slot_i // SEQ_LEN
            row = slot_i % SEQ_LEN
            global_block = ct_i * blocks_per_ct + block
            d = global_block // virtual_heads
            head = global_block % virtual_heads
            if head < HEADS and d < SEQ_LEN:
                out[ct_i * slot + slot_i] = softmax_heads[head, row, d]
    return out


def vt_mhp_slots(v_heads: np.ndarray, slot: int = SLOT) -> np.ndarray:
    """Pack V^T in Block4 MHP K-like layout.

    global block d * virtual_heads + head stores V_h[d, row] for real
    value rows row < HEAD_DIM; rows in [HEAD_DIM, SEQ_LEN) are padding.
    """
    v_heads = np.asarray(v_heads, dtype=np.float64)
    virtual_heads = 16 if HEADS == 12 else HEADS
    blocks_per_ct = slot // SEQ_LEN
    pack_count = virtual_heads * SEQ_LEN // blocks_per_ct
    out = np.zeros(pack_count * slot, dtype=np.float64)
    for ct_i in range(pack_count):
        for slot_i in range(slot):
            block = slot_i // SEQ_LEN
            row = slot_i % SEQ_LEN
            global_block = ct_i * blocks_per_ct + block
            d = global_block // virtual_heads
            head = global_block % virtual_heads
            if head < HEADS and d < SEQ_LEN and row < HEAD_DIM:
                out[ct_i * slot + slot_i] = v_heads[head, d, row]
    return out


def row_major_from_feature_slots(slots: np.ndarray, hidden: int, slot: int = SLOT) -> np.ndarray:
    blocks_per_ct = slot // SEQ_LEN
    out = np.zeros((SEQ_LEN, hidden), dtype=np.float64)
    for col in range(hidden):
        ct = col // blocks_per_ct
        block = col % blocks_per_ct
        base = ct * slot + block * SEQ_LEN
        out[:, col] = slots[base:base + SEQ_LEN]
    return out


def layer_norm_parts(matrix_real: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x-mean, variance, inv_sigma using bert.py's fixed-point LN."""
    matrix = np.floor(matrix_real * (1 << SCALE))
    matrix_sum = np.sum(matrix, axis=1, keepdims=True)
    dn = np.floor((1.0 / matrix.shape[1]) * (1 << 24))
    avg = np.floor(matrix_sum * dn / (1 << 24))
    x_avg = matrix - avg
    x_avg_square = np.floor((x_avg * x_avg) / (1 << SCALE))
    var_int = np.floor(np.sum(x_avg_square, axis=1, keepdims=True) * dn / (1 << 24))
    sigma_inv = np.floor((1.0 / np.sqrt(var_int / (1 << SCALE))) * (1 << SCALE))
    return x_avg / (1 << SCALE), var_int[:, 0] / (1 << SCALE), sigma_inv[:, 0] / (1 << SCALE)


def sigma_inv_from_var(var_real: np.ndarray) -> np.ndarray:
    return np.floor((1.0 / np.sqrt(var_real)) * (1 << SCALE)) / (1 << SCALE)


def layer_norm_fix_from_parts(
    x_avg_real: np.ndarray,
    sigma_inv_real: np.ndarray,
    gamma_int: np.ndarray,
    beta_int: np.ndarray,
) -> np.ndarray:
    x_avg = np.floor(x_avg_real * (1 << SCALE))
    sigma = np.floor(sigma_inv_real.reshape(-1, 1) * (1 << SCALE))
    x_avg_sigma = np.floor(x_avg * sigma / (1 << SCALE))
    ln_w = np.floor(x_avg_sigma * gamma_int.reshape(1, -1) / (1 << SCALE))
    return ln_w + beta_int.reshape(1, -1)


def load_bert_namespace(repo_root: pathlib.Path):
    mod = types.ModuleType("transformers")
    mod.glue_compute_metrics = lambda *args, **kwargs: {}
    sys.modules["transformers"] = mod
    sys.modules["torch"] = types.ModuleType("torch")
    sys.modules["tqdm"] = types.SimpleNamespace(tqdm=lambda x: x)

    ns = {"__name__": "bert_imported"}
    src = (repo_root / "bert.py").read_text()
    exec(compile(src, "bert.py", "exec"), ns)
    ns["args"] = types.SimpleNamespace(online_prune=False)
    ns["layer_norm_max"] = 0
    return ns


def mat(weights_dir: pathlib.Path, name: str) -> np.ndarray:
    return np.loadtxt(weights_dir / name, delimiter=",").astype(np.int64)


def vec(weights_dir: pathlib.Path, name: str) -> np.ndarray:
    return np.loadtxt(weights_dir / name, delimiter=",").astype(np.int64).reshape(-1)


@dataclass
class Weights:
    Wq: list
    Wk: list
    Wv: list
    Bq: list
    Bk: list
    Bv: list
    Wo: list
    Bo: list
    Wi1: list
    Bi1: list
    Wi2: list
    Bi2: list
    Wln1: list
    Bln1: list
    Wln2: list
    Bln2: list
    Wp: np.ndarray
    Bp: np.ndarray
    Wc: np.ndarray
    Bc: np.ndarray


def load_weights(weights_dir: pathlib.Path) -> Weights:
    d = {k: [] for k in (
        "Wq", "Wk", "Wv", "Bq", "Bk", "Bv", "Wo", "Bo",
        "Wi1", "Bi1", "Wi2", "Bi2", "Wln1", "Bln1", "Wln2", "Bln2"
    )}
    for layer in range(12):
        p = f"bert.encoder.layer.{layer}."
        d["Wq"].append(mat(weights_dir, p + "attention.self.query.weight.txt").reshape((HEADS, HIDDEN, HEAD_DIM)))
        d["Wk"].append(mat(weights_dir, p + "attention.self.key.weight.txt").reshape((HEADS, HIDDEN, HEAD_DIM)))
        d["Wv"].append(mat(weights_dir, p + "attention.self.value.weight.txt").reshape((HEADS, HIDDEN, HEAD_DIM)))
        d["Bq"].append(mat(weights_dir, p + "attention.self.query.bias.txt").reshape((HEADS, HEAD_DIM)))
        d["Bk"].append(mat(weights_dir, p + "attention.self.key.bias.txt").reshape((HEADS, HEAD_DIM)))
        d["Bv"].append(mat(weights_dir, p + "attention.self.value.bias.txt").reshape((HEADS, HEAD_DIM)))
        d["Wo"].append(mat(weights_dir, p + "attention.output.dense.weight.txt"))
        d["Bo"].append(vec(weights_dir, p + "attention.output.dense.bias.txt"))
        d["Wi1"].append(mat(weights_dir, p + "intermediate.dense.weight.txt"))
        d["Bi1"].append(vec(weights_dir, p + "intermediate.dense.bias.txt"))
        d["Wi2"].append(mat(weights_dir, p + "output.dense.weight.txt"))
        d["Bi2"].append(vec(weights_dir, p + "output.dense.bias.txt"))
        d["Wln1"].append(vec(weights_dir, p + "attention.output.LayerNorm.weight.txt"))
        d["Bln1"].append(vec(weights_dir, p + "attention.output.LayerNorm.bias.txt"))
        d["Wln2"].append(vec(weights_dir, p + "output.LayerNorm.weight.txt"))
        d["Bln2"].append(vec(weights_dir, p + "output.LayerNorm.bias.txt"))
    return Weights(
        **d,
        Wp=mat(weights_dir, "bert.pooler.dense.weight.txt"),
        Bp=vec(weights_dir, "bert.pooler.dense.bias.txt"),
        Wc=mat(weights_dir, "classifier.weight.txt"),
        Bc=vec(weights_dir, "classifier.bias.txt"),
    )


def linear1_trace(ns, h_int: np.ndarray, mask: np.ndarray, w: Weights, layer: int):
    x_scale = ns["x_scale"].astype(int)
    b_scale = ns["b_scale"].astype(int)
    h_scaled = np.floor(h_int / (2 ** int(12 - x_scale[0, layer])))
    q = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    k = np.zeros_like(q)
    v = np.zeros_like(q)
    qk = np.zeros((HEADS, SEQ_LEN, SEQ_LEN), dtype=np.float64)
    for head in range(HEADS):
        q[head] = np.matmul(h_scaled, w.Wq[layer][head]) + w.Bq[layer][head]
        k[head] = np.matmul(h_scaled, w.Wk[layer][head]) + w.Bk[layer][head]
        v[head] = np.matmul(h_scaled, w.Wv[layer][head]) + w.Bv[layer][head]
        qk[head] = np.matmul(q[head], k[head].T)
    qk_scale = int(b_scale[0, layer] + b_scale[0, layer] - 12)
    if layer == 2:
        qk_scale -= 1
    qk_int = np.floor(qk / (2 ** qk_scale))
    sm = np.zeros_like(qk_int)
    for head in range(HEADS):
        sm[head], _ = ns["softmax"](qk_int[head] + mask[:SEQ_LEN] * (1 << SCALE), current_layer=layer)
    attention_res = np.hstack([np.matmul(sm[head], v[head]) for head in range(HEADS)])
    return qk_int, sm, v, attention_res


def linear2_trace(ns, attention_res: np.ndarray, h_int: np.ndarray, w: Weights, layer: int):
    x_scale = ns["x_scale"].astype(int)
    w_scale = ns["w_scale"].astype(int)
    b_scale = ns["b_scale"].astype(int)
    h2_scale = int(x_scale[0, layer] + w_scale[0, layer] + 12 - x_scale[1, layer])
    h2 = np.floor(attention_res / (2 ** h2_scale))
    wo = np.matmul(h2, w.Wo[layer]) + w.Bo[layer]
    h1_scale = int(x_scale[1, layer] + w_scale[1, layer] - 12)
    residual = h_int * (2 ** h1_scale)
    res = wo + residual
    res_linear2_scale = int(x_scale[1, layer] + w_scale[1, layer])
    return (
        res / (2 ** res_linear2_scale),
        wo / (2 ** res_linear2_scale),
        residual / (2 ** res_linear2_scale),
    )


def linear3_trace(ns, h4_real: np.ndarray, w: Weights, layer: int):
    x_scale = ns["x_scale"].astype(int)
    w_scale = ns["w_scale"].astype(int)
    h4 = np.floor(h4_real * (2 ** int(x_scale[2, layer])))
    res = np.matmul(h4, w.Wi1[layer]) + w.Bi1[layer]
    res_scale = int(12 - (x_scale[2, layer] + w_scale[2, layer]))
    return np.floor(res * (2 ** res_scale))


def linear4_trace(ns, h6_int: np.ndarray, h4_real: np.ndarray, w: Weights, layer: int):
    x_scale = ns["x_scale"].astype(int)
    b_scale = ns["b_scale"].astype(int)
    h6_scale = int(12 - x_scale[3, layer])
    h6 = np.floor(h6_int / (2 ** h6_scale))
    h4 = np.floor(h4_real * (1 << SCALE))
    h4 = h4 / (2 ** int(12 - b_scale[3, layer]))
    res = np.matmul(h6, w.Wi2[layer]) + w.Bi2[layer]
    res = res + h4
    return res / (2 ** int(b_scale[3, layer]))


def linear1_trace_real(ns, h_real: np.ndarray, mask: np.ndarray, w: Weights, layer: int):
    w_scale = ns["w_scale"].astype(int)
    b_scale = ns["b_scale"].astype(int)
    q = np.zeros((HEADS, SEQ_LEN, HEAD_DIM), dtype=np.float64)
    k = np.zeros_like(q)
    v = np.zeros_like(q)
    qk = np.zeros((HEADS, SEQ_LEN, SEQ_LEN), dtype=np.float64)
    for head in range(HEADS):
        q[head] = (
            h_real @ deq(w.Wq[layer][head], w_scale[0, layer])
            + deq(w.Bq[layer][head], b_scale[0, layer])
        )
        k[head] = (
            h_real @ deq(w.Wk[layer][head], w_scale[0, layer])
            + deq(w.Bk[layer][head], b_scale[0, layer])
        )
        v[head] = (
            h_real @ deq(w.Wv[layer][head], w_scale[0, layer])
            + deq(w.Bv[layer][head], b_scale[0, layer])
        )
        qk[head] = q[head] @ k[head].T
    sm = np.zeros_like(qk)
    real_mask = np.asarray(mask[:SEQ_LEN], dtype=np.float64)
    for head in range(HEADS):
        sm[head] = softmax_real(qk[head] + real_mask.reshape(1, -1))
    attention_res = np.hstack([sm[head] @ v[head] for head in range(HEADS)])
    return qk, sm, v, attention_res


def linear2_trace_real(ns, attention_res: np.ndarray, h_real: np.ndarray, w: Weights, layer: int):
    w_scale = ns["w_scale"].astype(int)
    b_scale = ns["b_scale"].astype(int)
    wo = (
        attention_res @ deq(w.Wo[layer], w_scale[1, layer])
        + deq(w.Bo[layer], b_scale[1, layer])
    )
    return wo + h_real, wo, h_real


def linear3_trace_real(ns, h4_real: np.ndarray, w: Weights, layer: int):
    w_scale = ns["w_scale"].astype(int)
    b_scale = ns["b_scale"].astype(int)
    return (
        h4_real @ deq(w.Wi1[layer], w_scale[2, layer])
        + deq(w.Bi1[layer], b_scale[2, layer])
    )


def linear4_trace_real(ns, gelu_real: np.ndarray, h4_real: np.ndarray, w: Weights, layer: int):
    w_scale = ns["w_scale"].astype(int)
    b_scale = ns["b_scale"].astype(int)
    return (
        gelu_real @ deq(w.Wi2[layer], w_scale[3, layer])
        + deq(w.Bi2[layer], b_scale[3, layer])
        + h4_real
    )


def layer_norm_parts_real(matrix_real: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix_real, dtype=np.float64)
    mean = np.mean(matrix, axis=1, keepdims=True)
    x_avg = matrix - mean
    var = np.mean(x_avg * x_avg, axis=1, keepdims=True)
    sigma_inv = 1.0 / np.sqrt(var)
    return x_avg, var[:, 0], sigma_inv[:, 0]


def layer_norm_real_from_parts(
    x_avg_real: np.ndarray,
    sigma_inv_real: np.ndarray,
    gamma_int: np.ndarray,
    beta_int: np.ndarray,
) -> np.ndarray:
    return (
        x_avg_real
        * sigma_inv_real.reshape(-1, 1)
        * deq(gamma_int.reshape(1, -1), SCALE)
        + deq(beta_int.reshape(1, -1), SCALE)
    )


def gelu_branches(
    ns,
    x_int: np.ndarray,
    layer: int,
    approx_cfg: dict | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    if approx_cfg is not None:
        return eval_piecewise_gelu_raw(x_int, layer, approx_cfg)
    abs_x = np.abs(x_int)
    pos = ns["approx_gelu"](abs_x.copy())
    neg = ns["approx_gelu"]((-abs_x).copy())
    out = pos.copy()
    out[x_int < 0] = neg[x_int < 0]
    x_real = np.asarray(x_int, dtype=np.float64) / float(1 << SCALE)
    stats = {
        "layer": layer,
        "degree": 4,
        "total": int(x_real.size),
        "gt_2p7": int(np.sum(x_real > 2.7)),
        "lt_neg_2p7": int(np.sum(x_real < -2.7)),
        "min": float(np.min(x_real)),
        "max": float(np.max(x_real)),
        "mean_abs": float(np.mean(np.abs(x_real))),
        "max_abs": float(np.max(np.abs(x_real))),
    }
    return pos, neg, out, stats


def gelu_branches_real(
    x_real: np.ndarray,
    layer: int,
    approx_cfg: dict | None,
    gelu_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    if approx_cfg is not None:
        schedule = approx_cfg["schedule"]
        degree = int(schedule[layer]) if layer < len(schedule) else int(schedule[-1])
        coeff = approx_cfg["coeffs"].get(degree)
        if coeff is None:
            raise SystemExit(f"no coefficients for GELU degree {degree}")
        pos = np.zeros_like(x_real, dtype=np.float64)
        neg = np.zeros_like(x_real, dtype=np.float64)
        for power, c in enumerate(coeff["positive"]):
            pos += float(c) * np.power(x_real, power)
        for power, c in enumerate(coeff["negative"]):
            neg += float(c) * np.power(x_real, power)
        out = pos.copy()
        out[x_real < 0] = neg[x_real < 0]
    elif gelu_mode == "secure_poly":
        degree = 4
        pos = gelu_blb_poly_real(np.abs(x_real))
        neg = gelu_blb_poly_real(-np.abs(x_real))
        out = pos.copy()
        out[x_real < 0] = neg[x_real < 0]
    else:
        degree = -1
        pos = gelu_exact_real(x_real)
        neg = pos.copy()
        out = pos.copy()

    out[x_real > 2.7] = x_real[x_real > 2.7]
    out[x_real < -2.7] = 0.0
    pos[x_real > 2.7] = x_real[x_real > 2.7]
    pos[x_real < -2.7] = 0.0
    neg[x_real > 2.7] = x_real[x_real > 2.7]
    neg[x_real < -2.7] = 0.0
    stats = {
        "layer": layer,
        "degree": degree,
        "mode": gelu_mode if approx_cfg is None else "configured_piecewise",
        "total": int(x_real.size),
        "gt_2p7": int(np.sum(x_real > 2.7)),
        "lt_neg_2p7": int(np.sum(x_real < -2.7)),
        "min": float(np.min(x_real)),
        "max": float(np.max(x_real)),
        "mean_abs": float(np.mean(np.abs(x_real))),
        "max_abs": float(np.max(np.abs(x_real))),
    }
    return pos, neg, out, stats


def dump_layer(out_dir: pathlib.Path, ns, w: Weights, h_int: np.ndarray, mask: np.ndarray,
               layer: int, x_avg_prev: np.ndarray | None, sigma_prev: np.ndarray | None,
               approx_cfg: dict | None, outlier_stats: list[dict]):
    if layer == 0:
        x_avg = h_int / (1 << SCALE)
        sigma_inv = np.ones(SEQ_LEN, dtype=np.float64)
        save(out_dir, f"L{layer} step1 OUT x_flat_avg", x_avg)
        save(out_dir, f"L{layer} step1 OUT sigma_inv (or sigma)", np.repeat(sigma_inv[:, None], HIDDEN, axis=1))
        h_pre_int = h_int
    else:
        assert x_avg_prev is not None and sigma_prev is not None
        x_avg = row_major_from_feature_slots(x_avg_prev, HIDDEN)
        sigma_inv = sigma_inv_from_var(sigma_prev)
        save(out_dir, f"L{layer} step1 OUT x_flat_avg", x_avg_prev)
        save(out_dir, f"L{layer} step1 OUT sigma_inv (or sigma)", feature_major_slots(np.repeat(sigma_inv[:, None], HIDDEN, axis=1)))
        h_pre_int = layer_norm_fix_from_parts(x_avg, sigma_inv, w.Wln2[layer - 1], w.Bln2[layer - 1])

    qk_int, softmax_int, v_heads, att_res = linear1_trace(ns, h_pre_int, mask, w, layer)
    v_concat = np.hstack([v_heads[h] for h in range(HEADS)])
    save(out_dir, f"L{layer} step2 OUT qkv[0] (Q row 0)", qk_int[0].reshape(-1) / (1 << SCALE))
    save(out_dir, f"L{layer} step2 OUT packed V", feature_major_slots(v_concat / (1 << SCALE)))
    save(out_dir, f"L{layer} step2 OUT LNpart2 residual", feature_major_slots(h_pre_int / (1 << SCALE)))
    save(out_dir, f"L{layer} step3 OUT softmax(qk)", softmax_int.reshape(-1) / (1 << SCALE))
    save(out_dir, f"L{layer} step4 INTERNAL softmax_mhp",
         softmax_mhp_slots(softmax_int / (1 << SCALE)))
    save(out_dir, f"L{layer} step4 INTERNAL vt_mhp",
         vt_mhp_slots(v_heads / (1 << SCALE)))

    save(out_dir, f"L{layer} step4 INTERNAL attention_res", feature_major_slots(att_res / (1 << SCALE)))
    save(out_dir, f"L{layer} step4 INTERNAL attention_res_colhead",
         attention_colhead_slots(att_res / (1 << SCALE)))
    save(out_dir, f"L{layer} step4 INTERNAL attention_res_diag",
         attention_diag_slots(att_res / (1 << SCALE)))
    # This is the actual plaintext domain consumed by Block4 Wo: linear2_trace
    # first divides attention_res by h2_scale before the Wo matmul.
    x_scale = ns["x_scale"].astype(int)
    w_scale = ns["w_scale"].astype(int)
    h2_scale = int(x_scale[0, layer] + w_scale[0, layer] + 12 - x_scale[1, layer])
    h2_pre_wo = np.floor(att_res / (2 ** h2_scale)) / float(1 << SCALE)
    save(out_dir, f"L{layer} step4 INTERNAL attention_res_colhead_pre_Wo_scaled",
         attention_colhead_slots(h2_pre_wo))
    save(out_dir, f"L{layer} step4 INTERNAL attention_res_diag_pre_Wo_scaled",
         attention_diag_slots(h2_pre_wo))
    h4_pre, h4_wo, h4_residual = linear2_trace(ns, att_res, h_pre_int, w, layer)
    save(out_dir, f"L{layer} step4 INTERNAL wo_pre_residual", feature_major_slots(h4_wo))
    save(out_dir, f"L{layer} step4 INTERNAL residual_aligned", feature_major_slots(h4_residual))
    save(out_dir, f"L{layer} step4 INTERNAL pre_ln", feature_major_slots(h4_pre))
    x4, sigma4, sigma4_inv = layer_norm_parts(h4_pre)
    save(out_dir, f"L{layer} step4 OUT x_flat_avg", feature_major_slots(x4))
    save(out_dir, f"L{layer} step4 OUT sigma_flat", sigma4)
    save(out_dir, f"L{layer} step4 OUT sigma_flat MPC recomputed", sigma4)

    h4_int = layer_norm_fix_from_parts(x4, sigma4_inv, w.Wln1[layer], w.Bln1[layer])
    h4_real = h4_int / (1 << SCALE)
    save(out_dir, f"L{layer} step5 OUT x_flat_avg", feature_major_slots(x4))
    save(out_dir, f"L{layer} step5 OUT sigma_flat", feature_major_slots(np.repeat(sigma4_inv[:, None], HIDDEN, axis=1)))

    ffn1_int = linear3_trace(ns, h4_real, w, layer)
    gelu_pos_int, gelu_neg_int, gelu_int, gelu_stats = gelu_branches(
        ns, ffn1_int, layer, approx_cfg
    )
    outlier_stats.append(gelu_stats)
    save(out_dir, f"L{layer} step6 OUT x_array", feature_major_slots(ffn1_int / (1 << SCALE), slot=SLOT))
    save(out_dir, f"L{layer} step6 OUT gelu_poly_flat", feature_major_slots(gelu_pos_int / (1 << SCALE), slot=SLOT))
    save(out_dir, f"L{layer} step6 OUT gelu_poly_neg_flat", feature_major_slots(gelu_neg_int / (1 << SCALE), slot=SLOT))
    save(out_dir, f"L{layer} step6 OUT ffn_residual", feature_major_slots(h4_real))
    save(out_dir, f"L{layer} step6 OUT ffn_residual right-LN part2", feature_major_slots(h4_real))
    save(out_dir, f"L{layer} step7 OUT post_gelu", feature_major_slots(gelu_int / (1 << SCALE), slot=SLOT))

    h8_pre = linear4_trace(ns, gelu_int, h4_real, w, layer)
    save(out_dir, f"L{layer} step8 OUT ffn2", feature_major_slots(h8_pre / (1 << SCALE)))
    x8, sigma8, _ = layer_norm_parts(h8_pre)
    x8_slots = feature_major_slots(x8)
    save(out_dir, f"L{layer} step8 OUT x_flat_avg", x8_slots)
    save(out_dir, f"L{layer} step8 OUT sigma_flat", sigma8)
    return layer_norm_fix_from_parts(x8, sigma_inv_from_var(sigma8), w.Wln2[layer], w.Bln2[layer]), x8_slots, sigma8


def dump_layer_real(
    out_dir: pathlib.Path,
    ns,
    w: Weights,
    h_real: np.ndarray,
    mask: np.ndarray,
    layer: int,
    x_avg_prev: np.ndarray | None,
    sigma_prev: np.ndarray | None,
    approx_cfg: dict | None,
    outlier_stats: list[dict],
    gelu_mode: str,
):
    if layer == 0:
        x_avg = h_real
        sigma_inv = np.ones(SEQ_LEN, dtype=np.float64)
        save(out_dir, f"L{layer} step1 OUT x_flat_avg", x_avg)
        save(out_dir, f"L{layer} step1 OUT sigma_inv (or sigma)", np.repeat(sigma_inv[:, None], HIDDEN, axis=1))
        h_pre = h_real
    else:
        assert x_avg_prev is not None and sigma_prev is not None
        x_avg = row_major_from_feature_slots(x_avg_prev, HIDDEN)
        sigma_inv = 1.0 / np.sqrt(sigma_prev)
        save(out_dir, f"L{layer} step1 OUT x_flat_avg", x_avg_prev)
        save(out_dir, f"L{layer} step1 OUT sigma_inv (or sigma)", feature_major_slots(np.repeat(sigma_inv[:, None], HIDDEN, axis=1)))
        h_pre = layer_norm_real_from_parts(
            x_avg, sigma_inv, w.Wln2[layer - 1], w.Bln2[layer - 1]
        )

    qk, softmax_out, v_heads, att_res = linear1_trace_real(ns, h_pre, mask, w, layer)
    v_concat = np.hstack([v_heads[h] for h in range(HEADS)])
    save(out_dir, f"L{layer} step2 OUT qkv[0] (Q row 0)", qk[0].reshape(-1))
    save(out_dir, f"L{layer} step2 OUT packed V", feature_major_slots(v_concat))
    save(out_dir, f"L{layer} step2 OUT LNpart2 residual", feature_major_slots(h_pre))
    save(out_dir, f"L{layer} step3 OUT softmax(qk)", softmax_out.reshape(-1))
    save(out_dir, f"L{layer} step4 INTERNAL softmax_mhp", softmax_mhp_slots(softmax_out))
    save(out_dir, f"L{layer} step4 INTERNAL vt_mhp", vt_mhp_slots(v_heads))

    save(out_dir, f"L{layer} step4 INTERNAL attention_res", feature_major_slots(att_res))
    save(out_dir, f"L{layer} step4 INTERNAL attention_res_colhead",
         attention_colhead_slots(att_res))
    save(out_dir, f"L{layer} step4 INTERNAL attention_res_diag",
         attention_diag_slots(att_res))
    save(out_dir, f"L{layer} step4 INTERNAL attention_res_colhead_pre_Wo_scaled",
         attention_colhead_slots(att_res))
    save(out_dir, f"L{layer} step4 INTERNAL attention_res_diag_pre_Wo_scaled",
         attention_diag_slots(att_res))

    h4_pre, h4_wo, h4_residual = linear2_trace_real(ns, att_res, h_pre, w, layer)
    save(out_dir, f"L{layer} step4 INTERNAL wo_pre_residual", feature_major_slots(h4_wo))
    save(out_dir, f"L{layer} step4 INTERNAL residual_aligned", feature_major_slots(h4_residual))
    save(out_dir, f"L{layer} step4 INTERNAL pre_ln", feature_major_slots(h4_pre))
    x4, sigma4, sigma4_inv = layer_norm_parts_real(h4_pre)
    save(out_dir, f"L{layer} step4 OUT x_flat_avg", feature_major_slots(x4))
    save(out_dir, f"L{layer} step4 OUT sigma_flat", sigma4)
    save(out_dir, f"L{layer} step4 OUT sigma_flat MPC recomputed", sigma4)

    h4_real = layer_norm_real_from_parts(x4, sigma4_inv, w.Wln1[layer], w.Bln1[layer])
    save(out_dir, f"L{layer} step5 OUT x_flat_avg", feature_major_slots(x4))
    save(out_dir, f"L{layer} step5 OUT sigma_flat", feature_major_slots(np.repeat(sigma4_inv[:, None], HIDDEN, axis=1)))

    ffn1_real = linear3_trace_real(ns, h4_real, w, layer)
    gelu_pos, gelu_neg, gelu_out, gelu_stats = gelu_branches_real(
        ffn1_real, layer, approx_cfg, gelu_mode
    )
    outlier_stats.append(gelu_stats)
    save(out_dir, f"L{layer} step6 OUT x_array", feature_major_slots(ffn1_real, slot=SLOT))
    save(out_dir, f"L{layer} step6 OUT gelu_poly_flat", feature_major_slots(gelu_pos, slot=SLOT))
    save(out_dir, f"L{layer} step6 OUT gelu_poly_neg_flat", feature_major_slots(gelu_neg, slot=SLOT))
    save(out_dir, f"L{layer} step6 OUT ffn_residual", feature_major_slots(h4_real))
    save(out_dir, f"L{layer} step6 OUT ffn_residual right-LN part2", feature_major_slots(h4_real))
    save(out_dir, f"L{layer} step7 OUT post_gelu", feature_major_slots(gelu_out, slot=SLOT))

    h8_pre = linear4_trace_real(ns, gelu_out, h4_real, w, layer)
    save(out_dir, f"L{layer} step8 OUT ffn2", feature_major_slots(h8_pre))
    x8, sigma8, sigma8_inv = layer_norm_parts_real(h8_pre)
    x8_slots = feature_major_slots(x8)
    save(out_dir, f"L{layer} step8 OUT x_flat_avg", x8_slots)
    save(out_dir, f"L{layer} step8 OUT sigma_flat", sigma8)
    next_h = layer_norm_real_from_parts(x8, sigma8_inv, w.Wln2[layer], w.Bln2[layer])
    return next_h, x8_slots, sigma8


def dump_head(out_dir: pathlib.Path, ns, w: Weights, h12_int: np.ndarray) -> np.ndarray:
    h12_real = h12_int / (1 << SCALE)
    save(out_dir, "head step1 OUT h12 (post final-LN) CLS row", h12_real)
    pool_linear = np.matmul(h12_int[0], w.Wp) + w.Bp
    h99_int = np.floor(pool_linear / (1 << SCALE))
    save(out_dir, "head step3 OUT h99 (post pooler matmul + bp, pre-tanh)", h99_int / (1 << SCALE))
    h100_real = ns["approx_tanh"](h99_int.copy())
    h100_int = np.floor(h100_real * (1 << SCALE))
    save(out_dir, "head step4 OUT h100 (post tanh)", h100_int / (1 << SCALE))
    logits = (np.matmul(h100_int, w.Wc) + w.Bc) / float(1 << 24)
    save(out_dir, "plain_logits", logits)
    return logits


def dump_head_real(out_dir: pathlib.Path, ns, w: Weights, h12_real: np.ndarray) -> np.ndarray:
    save(out_dir, "head step1 OUT h12 (post final-LN) CLS row", h12_real)
    pool = h12_real[0] @ deq(w.Wp, SCALE) + deq(w.Bp, 2 * SCALE)
    save(out_dir, "head step3 OUT h99 (post pooler matmul + bp, pre-tanh)", pool)
    pooled = np.tanh(pool)
    save(out_dir, "head step4 OUT h100 (post tanh)", pooled)
    logits = pooled @ deq(w.Wc, SCALE) + deq(w.Bc, 2 * SCALE)
    save(out_dir, "plain_logits", logits)
    return logits


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", default=".")
    p.add_argument("--weights_dir", required=True)
    p.add_argument("--sample_id", type=int, required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument(
        "--reference_mode",
        choices=["fixed", "real"],
        default="fixed",
        help="fixed: original BLB integer/floor trace; real: dequantized real-valued trace",
    )
    p.add_argument(
        "--real_gelu",
        choices=["exact", "secure_poly"],
        default="exact",
        help="GELU used by --reference_mode real when --approx_config is not supplied",
    )
    p.add_argument("--approx_config", default=None)
    p.add_argument("--approx_dataset", default="mrpc")
    p.add_argument("--approx_stage", default="stage1")
    p.add_argument("--num_layers", type=int, default=12)
    args = p.parse_args()
    if args.num_layers < 1 or args.num_layers > 12:
        raise SystemExit(f"--num_layers must be in [1, 12], got {args.num_layers}")

    repo_root = pathlib.Path(args.repo_root).resolve()
    weights_dir = pathlib.Path(args.weights_dir).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ns = load_bert_namespace(repo_root)
    ns["x_scale"] = np.loadtxt(weights_dir / "x_scale.txt", delimiter=",").astype(int)
    ns["w_scale"] = np.loadtxt(weights_dir / "w_scale.txt", delimiter=",").astype(int)
    ns["b_scale"] = np.loadtxt(weights_dir / "b_scale.txt", delimiter=",").astype(int)
    w = load_weights(weights_dir)
    approx_cfg = load_approx_config(
        args.approx_config,
        args.approx_dataset,
        args.approx_stage,
    )

    h_int = mat(weights_dir, f"inputs_{args.sample_id}_data.txt")
    mask = mat(weights_dir, f"inputs_{args.sample_id}_mask.txt").reshape(-1)
    x_prev = None
    sigma_prev = None
    outlier_stats: list[dict] = []
    if args.reference_mode == "real":
        h_real = deq(h_int, SCALE)
        for layer in range(args.num_layers):
            h_real, x_prev, sigma_prev = dump_layer_real(
                out_dir, ns, w, h_real, mask, layer, x_prev, sigma_prev,
                approx_cfg, outlier_stats, args.real_gelu,
            )
        logits = dump_head_real(out_dir, ns, w, h_real) if args.num_layers >= 12 else None
    else:
        h = h_int
        for layer in range(args.num_layers):
            h, x_prev, sigma_prev = dump_layer(
                out_dir, ns, w, h, mask, layer, x_prev, sigma_prev,
                approx_cfg, outlier_stats,
            )
        logits = dump_head(out_dir, ns, w, h) if args.num_layers >= 12 else None

    with (out_dir / "plain_trace_summary.json").open("w") as f:
        json.dump({
            "sample_id": args.sample_id,
            "num_layers": args.num_layers,
            "reference_mode": args.reference_mode,
            "real_gelu": args.real_gelu if args.reference_mode == "real" else None,
            "pred": None if logits is None else int(np.argmax(logits)),
            "logits": None if logits is None else [float(x) for x in logits],
            "approx_config": None if approx_cfg is None else {
                "path": approx_cfg["path"],
                "dataset": approx_cfg["dataset"],
                "stage": approx_cfg["stage"],
                "gelu_schedule": approx_cfg["schedule"],
            },
            "gelu_outliers": outlier_stats,
        }, f, indent=2)
    print(f"wrote plaintext step trace to {out_dir}")
    if logits is None:
        print(f"num_layers={args.num_layers} < 12, skipped plaintext head/logits")
    else:
        print(f"logits={logits.tolist()} pred={int(np.argmax(logits))}")


if __name__ == "__main__":
    main()
