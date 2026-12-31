#!/usr/bin/env python3
import csv
import math
import sys
from pathlib import Path


SIGNALS = [
    ("step1 x_flat_avg", "L0_step1_OUT_x_flat_avg.txt"),
    ("step2 LNpart2 residual", "L0_step2_OUT_LNpart2_residual.txt"),
    ("step2 packed V", "L0_step2_OUT_packed_V.txt"),
    ("step3 softmax_qk", "L0_step3_OUT_softmax_qk_.txt"),
    ("step4 LN1 x_flat_avg", "L0_step4_OUT_x_flat_avg.txt"),
    ("step4 LN1 sigma", "L0_step4_OUT_sigma_flat.txt"),
    ("step5 LN1 normalized x", "L0_step5_OUT_x_flat_avg.txt"),
    ("step5 LN1 sigma", "L0_step5_OUT_sigma_flat.txt"),
    ("step6 FFN1/GELU input x_array", "L0_step6_OUT_x_array.txt"),
    ("step7 post_gelu", "L0_step7_OUT_post_gelu.txt"),
    ("step8 next LN input", "L0_step8_OUT_x_flat_avg.txt"),
]


def as_float(value):
    if value is None or value == "" or value == "nan":
        return float("nan")
    return float(value)


def load_stats(path):
    rows = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("layer") == "0":
                rows[row["name"]] = row
    return rows


def fmt_num(value, digits=6):
    value = as_float(value)
    if math.isnan(value):
        return "nan"
    if abs(value) >= 1000 or (0 < abs(value) < 1e-4):
        return f"{value:.3e}"
    return f"{value:.{digits}f}"


def fmt_cell(row):
    if not row:
        return "missing"
    return (
        f"{fmt_num(row.get('corr'), 9)} / "
        f"{fmt_num(row.get('rmse'), 6)} / "
        f"{fmt_num(row.get('max_abs'), 6)}"
    )


def load_block4_internal(path):
    rows = {}
    if not path.exists():
        return rows
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.setdefault(row["variant"], {})[row["signal"]] = row
    return rows


def build_report(root):
    variants = {
        "legacy stable": root / "legacy_step_error_stats.csv",
        "HE-opt V=24 old Block4": root / "v24_step_error_stats.csv",
        "HE-opt V=35 new Block4": root / "v35_step_error_stats.csv",
    }
    stats = {name: load_stats(path) for name, path in variants.items()}
    internal = load_block4_internal(root / "block4_internal_summary.csv")
    server_root = (
        "/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt/"
        "perf_reports/real_plain_block4_three_variants_id392_20260527_131654"
    )
    legacy_source = (
        "/var/tmp/root-home/CKKS-MPC/CKKS-MPC-main/SCI/tests/bert_large_bolt/"
        "perf_reports/e2e_three_variants_id392_full_current/legacy_deg4/secure_dump"
    )

    out = []
    out.append("# Real Plaintext Reference 单层精度对比报告")
    out.append("")
    out.append("## 运行设置")
    out.append("")
    out.append("- 输入样本：`id=392`。")
    out.append("- 明文参照：`reference_mode=real`，真实/dequantized 权重和输入；线性层、QK、softmax、LayerNorm 不再走 BLB integer/floor 路径。")
    out.append("- GELU 明文：`real_gelu=exact`。因此 step6/step7 之后包含“安全多项式 GELU vs 真实 exact GELU”的近似差异。")
    out.append("- 密文配置：`BLB_CKKS_REAL_WEIGHTS=1`，单层 `BLB_CKKS_NUM_LAYERS=1`，跳过分类头。")
    out.append(f"- 主运行目录：`{server_root}`。")
    out.append("- legacy fresh run：随机端口曾遇到 bind 冲突；固定端口后进入计算，但在当前 Block4 internal probe/strict graph 组合中触发 SEAL `encrypted is not valid for encryption parameters`，未产生完整 secure dump；本表 legacy 使用同一 input 的已有稳定 secure dump 与本次 `plain_real` 做对比。")
    out.append(f"- legacy stable secure dump：`{legacy_source}`。")
    out.append("")
    out.append("## Layer0 逐操作精度")
    out.append("")
    out.append("单元格格式：`corr / RMSE / max_abs_error`。")
    out.append("")
    header = [
        "signal",
        "legacy stable",
        "HE-opt V=24 old Block4",
        "HE-opt V=35 new Block4",
    ]
    out.append("| " + " | ".join(header) + " |")
    out.append("|" + "|".join(["---"] * len(header)) + "|")
    for label, filename in SIGNALS:
        row = [label]
        for variant in header[1:]:
            row.append(fmt_cell(stats[variant].get(filename)))
        out.append("| " + " | ".join(row) + " |")
    out.append("")
    out.append("## Block4 内部 Probe")
    out.append("")
    out.append("`mpc2ckks_*_input` 是 packed/virtual lane 级别的内部输入检查，包含 padding/布局 lane，不能直接等同最终有效输出误差；更应关注 `softmax_v_diag`、`Wo_pre_residual`、`post_residual_pre_LN`。")
    out.append("")
    internal_signals = [
        "softmax_v_diag_vs_attention_res_diag",
        "diag_to_col_full_vs_attention_res_colhead",
        "linear2_input_vs_attention_res",
        "Wo_pre_residual",
        "post_residual_pre_LN",
    ]
    out.append("| internal signal | HE-opt V=24 old Block4 | HE-opt V=35 new Block4 |")
    out.append("|---|---|---|")
    for sig in internal_signals:
        v24 = fmt_cell(internal.get("heopt_v24_old_block4_fused", {}).get(sig))
        v35 = fmt_cell(internal.get("heopt_v35_new_block4_fused", {}).get(sig))
        out.append(f"| {sig} | {v24} | {v35} |")
    out.append("")
    out.append("## 结论")
    out.append("")
    out.append("1. 改成真实明文参照后，之前 `softmax_qk` 只有约 `0.978`、Block4/LN1 只有约 `0.86` 的低相关性现象消失：V=24/V=35 两个 HE-opt 分支在 `step3 softmax_qk` 均达到约 `0.999` corr，在 `step4 x_flat_avg/sigma` 也达到约 `0.9997/0.9998` corr。")
    out.append("2. 这说明主要误差来源不是 Block4 HE 优化本身，而是此前把安全真实数路径拿去和 BLB integer/floor 明文路径比较，参照语义不一致。")
    out.append("3. V=35 新 Block4 与 V=24 旧 Block4 在真实明文参照下都稳定；本次 L0 上 V=35 的 `x_flat_avg/sigma` RMSE 略低于 V=24，但差别很小。")
    out.append("4. legacy stable 对真实明文的 step2-step4 误差也很小；step6/step7 以后误差变大主要因为本次明文使用 exact GELU，而安全路径仍是 degree-4/piecewise GELU 多项式。若要只评估 HE 算术误差，应另跑 `PLAIN_REAL_GELU=secure_poly`。")
    return "\n".join(out) + "\n"


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/private/tmp/real_plain_id392_report")
    dst = root / "real_plain_precision_report.md"
    dst.write_text(build_report(root))
    print(dst)


if __name__ == "__main__":
    main()
