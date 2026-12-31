import pathlib
import sys
import types

import numpy as np


WEIGHTS_DIR = "/var/tmp/root-home/model_weights/bolt/quantize/mrpc/weights_txt/"
BERT_PY = "/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/bert.py"
SEQ_LEN = 128
HIDDEN = 768
SLOT = 16384


def load_bert_namespace():
    mod = types.ModuleType("transformers")
    mod.glue_compute_metrics = lambda *args, **kwargs: {}
    sys.modules["transformers"] = mod
    sys.modules["torch"] = types.ModuleType("torch")
    sys.modules["tqdm"] = types.SimpleNamespace(tqdm=lambda x: x)

    ns = {"__name__": "bert_imported"}
    src = pathlib.Path(BERT_PY).read_text()
    exec(compile(src, "bert.py", "exec"), ns)
    ns["args"] = types.SimpleNamespace(online_prune=False)
    ns["x_scale"] = np.loadtxt(
        WEIGHTS_DIR + "x_scale.txt", delimiter=",").astype(int)
    ns["w_scale"] = np.loadtxt(
        WEIGHTS_DIR + "w_scale.txt", delimiter=",").astype(int)
    ns["b_scale"] = np.loadtxt(
        WEIGHTS_DIR + "b_scale.txt", delimiter=",").astype(int)
    ns["layer_norm_max"] = 0
    return ns


def mat(name):
    return np.loadtxt(WEIGHTS_DIR + name, delimiter=",").astype(np.int64)


def vec(name):
    return np.loadtxt(WEIGHTS_DIR + name, delimiter=",").astype(np.int64).reshape(-1)


def load_weights():
    weights = {
        "Wq": [], "Wk": [], "Wv": [], "Bq": [], "Bk": [], "Bv": [],
        "Wo": [], "Bo": [], "Wi1": [], "Bi1": [], "Wi2": [], "Bi2": [],
        "Wln1": [], "Bln1": [], "Wln2": [], "Bln2": [],
    }
    for layer in range(12):
        p = f"bert.encoder.layer.{layer}."
        weights["Wq"].append(
            mat(p + "attention.self.query.weight.txt").reshape((12, 768, 64)))
        weights["Wk"].append(
            mat(p + "attention.self.key.weight.txt").reshape((12, 768, 64)))
        weights["Wv"].append(
            mat(p + "attention.self.value.weight.txt").reshape((12, 768, 64)))
        weights["Bq"].append(
            mat(p + "attention.self.query.bias.txt").reshape((12, 64)))
        weights["Bk"].append(
            mat(p + "attention.self.key.bias.txt").reshape((12, 64)))
        weights["Bv"].append(
            mat(p + "attention.self.value.bias.txt").reshape((12, 64)))
        weights["Wo"].append(mat(p + "attention.output.dense.weight.txt"))
        weights["Bo"].append(vec(p + "attention.output.dense.bias.txt"))
        weights["Wi1"].append(mat(p + "intermediate.dense.weight.txt"))
        weights["Bi1"].append(vec(p + "intermediate.dense.bias.txt"))
        weights["Wi2"].append(mat(p + "output.dense.weight.txt"))
        weights["Bi2"].append(vec(p + "output.dense.bias.txt"))
        weights["Wln1"].append(vec(p + "attention.output.LayerNorm.weight.txt"))
        weights["Bln1"].append(vec(p + "attention.output.LayerNorm.bias.txt"))
        weights["Wln2"].append(vec(p + "output.LayerNorm.weight.txt"))
        weights["Bln2"].append(vec(p + "output.LayerNorm.bias.txt"))
    weights["Wp"] = mat("bert.pooler.dense.weight.txt")
    weights["Bp"] = vec("bert.pooler.dense.bias.txt")
    weights["Wc"] = mat("classifier.weight.txt")
    weights["Bc"] = vec("classifier.bias.txt")
    return weights


def feature_major_slots(row_major):
    blocks_per_ct = SLOT // SEQ_LEN
    out = np.zeros(SEQ_LEN * HIDDEN, dtype=np.float64)
    for col in range(HIDDEN):
        ct = col // blocks_per_ct
        block = col % blocks_per_ct
        base = ct * SLOT + block * SEQ_LEN
        out[base:base + SEQ_LEN] = row_major[:, col]
    return out


def final_layer_pre_ln(ns, weights, h, mask):
    layer = 11
    linear1 = ns["linear1"]
    linear2 = ns["linear2"]
    linear3 = ns["linear3"]
    linear4 = ns["linear4"]
    layer_norm_fix = ns["layer_norm_fix"]
    approx_gelu = ns["approx_gelu"]
    x_scale = ns["x_scale"]
    w_scale = ns["w_scale"]

    res1 = linear1(
        h, weights["Wq"][layer], weights["Wk"][layer], weights["Wv"][layer],
        weights["Bq"][layer], weights["Bk"][layer], weights["Bv"][layer],
        mask, layer)
    res2 = linear2(res1, weights["Wo"][layer], weights["Bo"][layer], h, layer)
    res2 = res2 / (2 ** (x_scale[1, layer] + w_scale[1, layer]))
    h4 = layer_norm_fix(
        res2, weights["Wln1"][layer], weights["Bln1"][layer]) / (2 ** 12)

    res3 = linear3(h4, weights["Wi1"][layer], weights["Bi1"][layer], layer)
    res3_scale = 12 - (x_scale[2, layer] + w_scale[2, layer])
    res3 = np.floor(res3 * (2 ** res3_scale))
    h6 = approx_gelu(res3)
    h8 = linear4(h6, weights["Wi2"][layer], weights["Bi2"][layer], h4, layer)
    h9 = layer_norm_fix(h8, weights["Wln2"][layer], weights["Bln2"][layer])
    return h8, h9


def dump_one(ns, weights, sample_id, out_root):
    out_dir = pathlib.Path(out_root) / f"id{sample_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    h = np.loadtxt(
        WEIGHTS_DIR + f"inputs_{sample_id}_data.txt",
        delimiter=",").astype(np.int64)
    mask = np.loadtxt(
        WEIGHTS_DIR + f"inputs_{sample_id}_mask.txt",
        delimiter=",").astype(np.int64)

    for layer in range(11):
        h = ns["attention_layer"](
            h,
            weights["Wq"][layer], weights["Wk"][layer], weights["Wv"][layer],
            weights["Bq"][layer], weights["Bk"][layer], weights["Bv"][layer],
            weights["Wo"][layer], weights["Bo"][layer],
            weights["Wi1"][layer], weights["Bi1"][layer],
            weights["Wi2"][layer], weights["Bi2"][layer],
            weights["Wln1"][layer], weights["Bln1"][layer],
            weights["Wln2"][layer], weights["Bln2"][layer],
            mask, layer)

    h8, h9 = final_layer_pre_ln(ns, weights, h, mask)
    logits = ns["pool_classify_layer"](
        h9[0], weights["Wp"], weights["Wc"], weights["Bp"], weights["Bc"])

    mean = h8.mean(axis=1, keepdims=True)
    x_avg = h8 - mean
    sigma = (x_avg * x_avg).mean(axis=1)
    np.savetxt(
        out_dir / "encoder_final_x_flat_avg.txt",
        feature_major_slots(x_avg), fmt="%.17g")
    np.savetxt(out_dir / "encoder_final_sigma_flat.txt", sigma, fmt="%.17g")
    np.savetxt(out_dir / "plain_logits.txt", logits, fmt="%.17g")
    np.savetxt(out_dir / "plain_h9_cls.txt", h9[0], fmt="%.17g")
    print(
        f"sid {sample_id} logits {logits} pred {int(np.argmax(logits))} "
        f"x_cls_first8 {x_avg[0, :8]} sigma0 {sigma[0]}")


def main():
    if len(sys.argv) < 3:
        raise SystemExit(
            "usage: plain_head_state_dump.py OUT_ROOT SAMPLE_ID [SAMPLE_ID...]")
    out_root = sys.argv[1]
    sample_ids = [int(x) for x in sys.argv[2:]]
    ns = load_bert_namespace()
    weights = load_weights()
    for sample_id in sample_ids:
        dump_one(ns, weights, sample_id, out_root)


if __name__ == "__main__":
    main()
