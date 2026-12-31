import os
import math
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = "./ckks_error_out/summary.csv"
OUT_DIR = "./ckks_error_out/plots"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(IN_CSV)

# 只保留我们关心的几类
ops = [
    "encode_only",
    "fresh",
    "rotate_total",
    "rotate_extra",
    "rescale_total",
    "rescale_extra",
]

df = df[df["op"].isin(ops)].copy()
df = df.sort_values(["op", "scale_bits"])

def one_plot(op, y_exp, y_theory, title, ylabel, filename):
    sub = df[df["op"] == op].copy()
    if sub.empty:
        return

    plt.figure()
    plt.plot(sub["scale_bits"], sub[y_exp], marker="o", label=y_exp)
    if y_theory in sub.columns and sub[y_theory].notna().any():
        plt.plot(sub["scale_bits"], sub[y_theory], marker="s", linestyle="--", label=y_theory)

    # Set y-axis limits from data so small error values are visible (avoid default large ymin)
    y_vals = sub[y_exp].dropna()
    if y_theory in sub.columns and sub[y_theory].notna().any():
        y_vals = pd.concat([y_vals, sub[y_theory].dropna()])
    if not y_vals.empty:
        y_min, y_max = y_vals.min(), y_vals.max()
        # Lower bound: at least down to 1e-5 so small errors are visible
        y_lo_data = y_min * 0.1 if y_min > 0 else y_min - 0.05 * max(y_max - y_min, 1e-50)
        y_lo = min(y_lo_data, 1e-5)
        y_hi = y_max * 1.15
        plt.ylim(bottom=y_lo, top=y_hi)

    plt.xlabel("scale bits")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=200)
    plt.close()

# For *_extra ops, the theoretical noise is the OPERATION-ADDED noise only,
# so we must compare against avg_*_extra (rescale-only / rotate-only contribution),
# NOT avg_*_total (which still carries the prior fresh noise).
def metric_suffix(op):
    return "extra" if op.endswith("_extra") else "total"

# 1) 线性误差（rms / max）
for op in ops:
    suf = metric_suffix(op)
    one_plot(
        op=op,
        y_exp=f"avg_rms_{suf}",
        y_theory="theory_std_real",
        title=f"{op}: avg real-slot RMS vs theory",
        ylabel="error",
        filename=f"{op}_rms_vs_theory.png",
    )
    one_plot(
        op=op,
        y_exp=f"avg_max_{suf}",
        y_theory="theory_inf_real",
        title=f"{op}: avg max-real-error vs theory",
        ylabel="error",
        filename=f"{op}_max_vs_theory.png",
    )

# 2) bits 视角
for op in ops:
    sub = df[df["op"] == op].copy()
    if sub.empty:
        continue
    suf = metric_suffix(op)

    plt.figure()
    plt.plot(sub["scale_bits"], sub[f"avg_bits_rms_{suf}"], marker="o", label=f"avg_bits_rms_{suf}")
    plt.plot(sub["scale_bits"], sub[f"worst_bits_rms_{suf}"], marker="^", label=f"worst_bits_rms_{suf}")
    if sub["theory_std_real"].notna().any():
        theory_bits = -sub["theory_std_real"].clip(lower=1e-300).map(math.log2)
        plt.plot(sub["scale_bits"], theory_bits, marker="s", linestyle="--", label="theory_bits_std_real")

    plt.xlabel("scale bits")
    plt.ylabel("bits")
    plt.title(f"{op}: RMS bits vs theory")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"{op}_bits_rms_vs_theory.png"), dpi=200)
    plt.close()

    plt.figure()
    plt.plot(sub["scale_bits"], sub[f"avg_bits_max_{suf}"], marker="o", label=f"avg_bits_max_{suf}")
    plt.plot(sub["scale_bits"], sub[f"worst_bits_max_{suf}"], marker="^", label=f"worst_bits_max_{suf}")
    if sub["theory_inf_real"].notna().any():
        theory_bits = -sub["theory_inf_real"].clip(lower=1e-300).map(math.log2)
        plt.plot(sub["scale_bits"], theory_bits, marker="s", linestyle="--", label="theory_bits_inf_real")

    plt.xlabel("scale bits")
    plt.ylabel("bits")
    plt.title(f"{op}: max-error bits vs theory")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"{op}_bits_max_vs_theory.png"), dpi=200)
    plt.close()

print(f"Plots written to {OUT_DIR}")