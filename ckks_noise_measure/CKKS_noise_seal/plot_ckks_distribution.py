import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statistics import NormalDist

IN_CSV = "./ckks_error_out/slot_errors.csv"
OUT_DIR = "./ckks_error_out/dist_plots"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(IN_CSV)

# 你想画哪些 op
OPS = [
    "encode_only",
    "fresh",
    "rotate_extra",
    "rescale_extra",
]

def sample_stats(x: np.ndarray):
    n = len(x)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if n > 1 else float("nan")
    if n < 3 or std == 0:
        return {
            "n": n,
            "mean": mean,
            "std": std,
            "skew": float("nan"),
            "excess_kurtosis": float("nan"),
            "jb": float("nan"),
        }

    z = (x - mean) / std
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4) - 3.0)  # excess kurtosis
    jb = n / 6.0 * (skew**2 + 0.25 * kurt**2)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "skew": skew,
        "excess_kurtosis": kurt,
        "jb": jb,
    }

def gaussian_pdf(x, mu, sigma):
    return (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

summary_rows = []

for op in OPS:
    sub_op = df[df["op"] == op].copy()
    if sub_op.empty:
        continue

    for scale_bits in sorted(sub_op["scale_bits"].unique()):
        sub = sub_op[sub_op["scale_bits"] == scale_bits].copy()
        if sub.empty:
            continue

        x = sub["error_real"].to_numpy(dtype=float)
        theory_std = float(sub["theory_std_real"].dropna().iloc[0]) if sub["theory_std_real"].notna().any() else float("nan")

        st = sample_stats(x)
        summary_rows.append({
            "op": op,
            "scale_bits": scale_bits,
            "n": st["n"],
            "mean": st["mean"],
            "sample_std": st["std"],
            "theory_std": theory_std,
            "std_ratio_sample_over_theory": (st["std"] / theory_std) if theory_std > 0 else float("nan"),
            "skew": st["skew"],
            "excess_kurtosis": st["excess_kurtosis"],
            "jb": st["jb"],
        })

        # -------- 图1：signed error histogram + Gaussian overlay --------
        plt.figure(figsize=(7, 5))
        bins = 80
        plt.hist(x, bins=bins, density=True, alpha=0.45, label="empirical signed error")

        if st["std"] > 0:
            xs = np.linspace(np.min(x), np.max(x), 500)
            plt.plot(xs, gaussian_pdf(xs, st["mean"], st["std"]),
                     label=f"fitted N({st['mean']:.2e}, {st['std']:.2e})")

        if theory_std > 0:
            xs = np.linspace(np.min(x), np.max(x), 500)
            plt.plot(xs, gaussian_pdf(xs, 0.0, theory_std),
                     linestyle="--", label=f"theory N(0, {theory_std:.2e})")

        plt.title(f"{op}, scale=2^{scale_bits}: signed error histogram")
        plt.xlabel("signed real-slot error")
        plt.ylabel("density")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_hist.png"), dpi=220)
        plt.close()

        # -------- 图2：standardized histogram --------
        if st["std"] > 0:
            z = (x - st["mean"]) / st["std"]

            plt.figure(figsize=(7, 5))
            plt.hist(z, bins=80, density=True, alpha=0.45, label="empirical standardized error")

            xs = np.linspace(-5, 5, 500)
            plt.plot(xs, gaussian_pdf(xs, 0.0, 1.0), label="N(0,1)")
            plt.title(f"{op}, scale=2^{scale_bits}: standardized error")
            plt.xlabel("z-score")
            plt.ylabel("density")
            plt.legend()
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_z_hist.png"), dpi=220)
            plt.close()

        # -------- 图3：QQ plot --------
        if st["std"] > 0 and len(x) >= 20:
            xs_sorted = np.sort(x)
            n = len(xs_sorted)
            probs = np.array([(i + 0.5) / n for i in range(n)], dtype=float)
            theo = np.array([NormalDist(mu=st["mean"], sigma=st["std"]).inv_cdf(p) for p in probs])

            plt.figure(figsize=(6, 6))
            plt.scatter(theo, xs_sorted, s=6, alpha=0.5)
            lo = min(theo.min(), xs_sorted.min())
            hi = max(theo.max(), xs_sorted.max())
            plt.plot([lo, hi], [lo, hi], "r--", label="y=x")
            plt.title(f"{op}, scale=2^{scale_bits}: QQ plot")
            plt.xlabel("theoretical quantiles")
            plt.ylabel("empirical quantiles")
            plt.legend()
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_qq.png"), dpi=220)
            plt.close()

# -------- 保存 summary --------
summary_df = pd.DataFrame(summary_rows)
summary_path = os.path.join(OUT_DIR, "distribution_summary.csv")
summary_df.to_csv(summary_path, index=False)

print(f"distribution summary -> {summary_path}")
print(f"plots -> {OUT_DIR}")