#!/usr/bin/env python3
import csv
import math
import pathlib
import re
import sys


def load_values(path: pathlib.Path):
    vals = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals.append(float(line))
    return vals


def concat_prefix(dir_path: pathlib.Path, prefix: str):
    def key(path):
        m = re.search(r"_(\d+)\.txt$", path.name)
        return int(m.group(1)) if m else 10**9

    vals = []
    for path in sorted(dir_path.glob(prefix + "_*.txt"), key=key):
        vals.extend(load_values(path))
    return vals


def stats(a, b):
    n = min(len(a), len(b))
    a = a[:n]
    b = b[:n]
    if n == 0:
        return {"n": 0}
    ma = sum(a) / n
    mb = sum(b) / n
    da = [x - ma for x in a]
    db = [x - mb for x in b]
    va = sum(x * x for x in da)
    vb = sum(x * x for x in db)
    corr = sum(x * y for x, y in zip(da, db)) / math.sqrt(va * vb) if va > 0 and vb > 0 else float("nan")
    cov_ba = sum(x * y for x, y in zip(db, da))
    slope = cov_ba / vb if vb > 0 else float("nan")
    intercept = ma - slope * mb if vb > 0 else float("nan")
    diff = [x - y for x, y in zip(a, b)]
    affine_diff = [x - (slope * y + intercept) for x, y in zip(a, b)] if vb > 0 else []
    rmse = math.sqrt(sum(x * x for x in diff) / n)
    return {
        "n": n,
        "corr": corr,
        "affine_slope_secure_vs_plain": slope,
        "affine_intercept_secure_vs_plain": intercept,
        "affine_rmse": math.sqrt(sum(x * x for x in affine_diff) / n) if affine_diff else float("nan"),
        "rmse": rmse,
        "max_abs": max(abs(x) for x in diff),
        "mean_abs": sum(abs(x) for x in diff) / n,
        "secure_abs_max": max(abs(x) for x in a),
        "plain_abs_max": max(abs(x) for x in b),
        "secure_mean": ma,
        "plain_mean": mb,
    }


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_block4_ln_debug.py RUN_ROOT VARIANT")
    root = pathlib.Path(sys.argv[1])
    variant = sys.argv[2]
    plain = root / "plain_deg4"
    vroot = root / variant

    plain_pre_ln = load_values(plain / "L0_step4_INTERNAL_pre_ln.txt")
    plain_xmean = load_values(plain / "L0_step4_OUT_x_flat_avg.txt")
    n = min(len(plain_pre_ln), len(plain_xmean))
    plain_mean = [plain_pre_ln[i] - plain_xmean[i] for i in range(n)]

    rows = []
    softmax_mhp = plain / "L0_step4_INTERNAL_softmax_mhp.txt"
    if softmax_mhp.exists():
        rows.append(("mpc2ckks_softmax_input_vs_softmax_mhp",
                     concat_prefix(vroot / "block4_inputs",
                                   "block4_mpc2ckks_softmax_input"),
                     load_values(softmax_mhp)))
    vt_mhp = plain / "L0_step4_INTERNAL_vt_mhp.txt"
    if vt_mhp.exists():
        rows.append(("mpc2ckks_v_input_vs_vt_mhp",
                     concat_prefix(vroot / "block4_inputs",
                                   "block4_mpc2ckks_v_input"),
                     load_values(vt_mhp)))
    rows.append(("post_residual_pre_LN",
                 concat_prefix(vroot / "block4_post_residual", "block4_post_residual"),
                 plain_pre_ln))
    rows.append(("ln_mean",
                 concat_prefix(vroot / "block4_ln_mean", "block4_ln_mean"),
                 plain_mean))
    rows.append(("ln_xmean",
                 concat_prefix(vroot / "block4_ln_xmean", "block4_ln_xmean"),
                 plain_xmean))
    rows.append(("wo_pre_residual",
                 concat_prefix(vroot / "block4_wo", "block4_wo_output"),
                 load_values(plain / "L0_step4_INTERNAL_wo_pre_residual.txt")))
    pre_wo_diag = plain / "L0_step4_INTERNAL_attention_res_diag_pre_Wo_scaled.txt"
    if pre_wo_diag.exists():
        rows.append(("softmax_v_diag_pre_Wo_scaled",
                     concat_prefix(vroot / "block4_result", "block4_step4_result"),
                     load_values(pre_wo_diag)))
    raw_diag = plain / "L0_step4_INTERNAL_attention_res_diag.txt"
    if raw_diag.exists():
        rows.append(("softmax_v_diag_unscaled_reference",
                     concat_prefix(vroot / "block4_result", "block4_step4_result"),
                     load_values(raw_diag)))
    pre_wo_scaled = plain / "L0_step4_INTERNAL_attention_res_colhead_pre_Wo_scaled.txt"
    if pre_wo_scaled.exists():
        rows.append(("diag_to_col_pre_Wo_scaled",
                     concat_prefix(vroot / "block4_col_major", "block4_col_major"),
                     load_values(pre_wo_scaled)))
        rows.append(("attention_to_wo_input_pre_Wo_scaled",
                     concat_prefix(vroot / "block4_linear2_input", "block4_linear2_input"),
                     load_values(pre_wo_scaled)))
    rows.append(("attention_to_wo_input_unscaled_reference",
                 concat_prefix(vroot / "block4_linear2_input", "block4_linear2_input"),
                 load_values(plain / "L0_step4_INTERNAL_attention_res_colhead.txt")))

    by_name = {name: secure for name, secure, _ in rows}
    secure_post = by_name["post_residual_pre_LN"]
    secure_mean = by_name["ln_mean"]
    secure_xmean = by_name["ln_xmean"]
    n_secure = min(len(secure_post), len(secure_mean), len(secure_xmean))
    rows.append(("secure_identity_post_minus_mean_vs_xmean",
                 [secure_post[i] - secure_mean[i] for i in range(n_secure)],
                 secure_xmean[:n_secure]))

    out_path = root / "block4_ln_debug_summary.csv"
    with out_path.open("w", newline="") as f:
        fieldnames = ["signal", "n", "corr", "affine_slope_secure_vs_plain",
                      "affine_intercept_secure_vs_plain", "affine_rmse",
                      "rmse", "max_abs", "mean_abs",
                      "secure_abs_max", "plain_abs_max", "secure_mean", "plain_mean"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for name, secure, ref in rows:
            row = {"signal": name, **stats(secure, ref)}
            w.writerow(row)
    print(out_path)


if __name__ == "__main__":
    main()
