#!/usr/bin/env python3
import os
import sys

import numpy as np


SEQ = 128
HIDDEN = 768
LN_RAW_SCALE = 12
POOL_W_RAW_SCALE = 12
POOL_B_RAW_SCALE = 24
CLASS_W_RAW_SCALE = 12
CLASS_B_RAW_SCALE = 24


def read_vec(path):
    vals = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "," in line:
                vals.extend(float(x) for x in line.split(",") if x.strip())
            else:
                vals.append(float(line))
    return np.asarray(vals, dtype=np.float64)


def read_int_matrix(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append([int(x) for x in line.split(",") if x.strip()])
    return np.asarray(rows, dtype=np.float64)


def metric(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    corr = float("nan")
    if np.std(a) != 0 and np.std(b) != 0:
        corr = float(np.corrcoef(a, b)[0, 1])
    return rmse, corr, float(np.max(np.abs(a - b)))


def reorder_feature_major(x, slot):
    blocks_per_ct = slot // SEQ
    out = np.zeros(SEQ * HIDDEN, dtype=np.float64)
    for col in range(HIDDEN):
        ct = col // blocks_per_ct
        block = col % blocks_per_ct
        src_base = ct * slot + block * SEQ
        out[col::HIDDEN] = x[src_base:src_base + SEQ]
    return out


def load_weight_vec(weights_dir, name, raw_scale):
    return read_vec(os.path.join(weights_dir, name)) / (2.0 ** raw_scale)


def head_from_preln(pre_ln_row_major, sigma, weights_dir):
    gamma = load_weight_vec(
        weights_dir, "bert.encoder.layer.11.output.LayerNorm.weight.txt",
        LN_RAW_SCALE)
    beta = load_weight_vec(
        weights_dir, "bert.encoder.layer.11.output.LayerNorm.bias.txt",
        LN_RAW_SCALE)
    h12 = (
        pre_ln_row_major.reshape(SEQ, HIDDEN)
        * (1.0 / np.sqrt(sigma.reshape(SEQ, 1)))
        * gamma.reshape(1, HIDDEN)
        + beta.reshape(1, HIDDEN)
    )
    cls = h12[0]
    wp = read_int_matrix(os.path.join(
        weights_dir, "bert.pooler.dense.weight.txt")) / (2.0 ** POOL_W_RAW_SCALE)
    bp = load_weight_vec(weights_dir, "bert.pooler.dense.bias.txt",
                         POOL_B_RAW_SCALE)
    wc = read_int_matrix(os.path.join(
        weights_dir, "classifier.weight.txt")) / (2.0 ** CLASS_W_RAW_SCALE)
    bc = load_weight_vec(weights_dir, "classifier.bias.txt",
                         CLASS_B_RAW_SCALE)
    h99 = cls @ wp + bp
    h100 = np.tanh(h99)
    logits = h100 @ wc + bc
    return h12, h99, h100, logits


def print_pooler_attribution(tag, secure_h12_cls, plain_h12_cls, weights_dir,
                             plain_h99):
    wp = read_int_matrix(os.path.join(
        weights_dir, "bert.pooler.dense.weight.txt")) / (2.0 ** POOL_W_RAW_SCALE)
    delta = secure_h12_cls - plain_h12_cls
    projected = delta @ wp
    top_out = np.argsort(np.abs(projected))[-8:][::-1]
    print(" ", tag, "top pooler projected-error dims:")
    for j in top_out:
        contrib = delta * wp[:, j]
        top_in = np.argsort(np.abs(contrib))[-5:][::-1]
        pieces = ",".join(
            f"{int(i)}:{contrib[i]:+.3g}" for i in top_in)
        print(
            f"   h99[{int(j)}] d={projected[j]:+.6g} "
            f"plain={plain_h99[j]:+.6g} top_in={pieces}")


def main():
    if len(sys.argv) != 3:
        print("usage: offline_head_slot_probe.py RUN_ROOT WEIGHTS_DIR",
              file=sys.stderr)
        return 2
    run_root, weights_dir = sys.argv[1], sys.argv[2]
    plain_dir = os.path.join(run_root, "plain_real")
    plain_h12 = read_vec(os.path.join(
        plain_dir, "head_step1_OUT_h12__post_final_LN__CLS_row.txt"))
    plain_h99 = read_vec(os.path.join(
        plain_dir, "head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt"))
    plain_h100 = read_vec(os.path.join(
        plain_dir, "head_step4_OUT_h100__post_tanh_.txt"))
    plain_logits = read_vec(os.path.join(plain_dir, "plain_logits.txt"))
    plain_preln = read_vec(os.path.join(plain_dir, "L11_step8_OUT_x_flat_avg.txt"))
    print("plain_logits", plain_logits.tolist())

    for variant in ["legacy_deg4", "heopt_deg4", "heopt_layerwise"]:
        secure_dir = os.path.join(run_root, variant, "secure_dump")
        if not os.path.isdir(secure_dir):
            print("missing", variant)
            continue
        x = read_vec(os.path.join(secure_dir, "L11_step8_OUT_x_flat_avg.txt"))
        sigma = read_vec(os.path.join(secure_dir, "L11_step8_OUT_sigma_flat.txt"))
        old_h12 = read_vec(os.path.join(
            secure_dir, "head_step1_OUT_h12__post_final_LN__CLS_row.txt"))
        old_h99 = read_vec(os.path.join(
            secure_dir, "head_step3_OUT_h99__post_pooler_matmul___bp__pre_tanh_.txt"))
        old_h100 = read_vec(os.path.join(
            secure_dir, "head_step4_OUT_h100__post_tanh_.txt"))
        logits_path = os.path.join(secure_dir, "final_logits_alice.txt")
        old_logits = read_vec(logits_path) if os.path.exists(logits_path) else None
        print()
        print("VAR", variant)
        print(" old_h12_vs_plain", metric(old_h12[:HIDDEN], plain_h12[:HIDDEN]))
        print(" old_h99_vs_plain", metric(old_h99, plain_h99))
        print(" old_h100_vs_plain", metric(old_h100, plain_h100))
        if old_logits is not None:
            print(" old_logits", old_logits.tolist(), "metric",
                  metric(old_logits, plain_logits))
        print_pooler_attribution("old_h12", old_h12[:HIDDEN],
                                 plain_h12[:HIDDEN], weights_dir, plain_h99)
        for slot in (16384, 8192):
            row_major = reorder_feature_major(x, slot)
            h12, h99, h100, logits = head_from_preln(
                row_major, sigma, weights_dir)
            print(" slot", slot, "blocks_per_ct", slot // SEQ)
            print("  preln_cls_vs_plain", metric(row_major[:HIDDEN],
                                                  plain_preln[:HIDDEN]))
            print("  h12_vs_plain", metric(h12[0], plain_h12[:HIDDEN]))
            print("  h99_vs_plain", metric(h99, plain_h99))
            print("  h100_vs_plain", metric(h100, plain_h100))
            print("  logits", logits.tolist(), "metric",
                  metric(logits, plain_logits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
