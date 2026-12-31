import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statistics import NormalDist

IN_SUMMARY = "./encoding_amp_out/summary.csv"
IN_SLOTS = "./encoding_amp_out/slot_errors.csv"
OUT_DIR = "./encoding_amp_out/plots"
os.makedirs(OUT_DIR, exist_ok=True)

summary = pd.read_csv(IN_SUMMARY).sort_values("amplitude")
slots = pd.read_csv(IN_SLOTS)

def gaussian_pdf(x, mu, sigma):
    return (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

# ------------------------
# 1) Absolute error vs amplitude
# ------------------------
plt.figure()
plt.plot(summary["amplitude"], summary["avg_rms_err"], marker="o", label="avg RMS abs error")
plt.plot(summary["amplitude"], summary["avg_max_abs"], marker="o", label="avg max abs error")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("message amplitude")
plt.ylabel("absolute error")
plt.title("Encoding absolute error vs message amplitude")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "abs_error_vs_amplitude.png"), dpi=220)
plt.close()

# ------------------------
# 2) Relative error vs amplitude
# ------------------------
plt.figure()
plt.plot(summary["amplitude"], summary["avg_rel_rms"], marker="o", label="empirical relative RMS")
plt.plot(summary["amplitude"], summary["theory_rel_rms"], marker="s", linestyle="--", label="theory relative RMS")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("message amplitude")
plt.ylabel("relative RMS error")
plt.title("Encoding relative error vs message amplitude")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "rel_error_vs_amplitude.png"), dpi=220)
plt.close()

# ------------------------
# 3) SNR vs amplitude
# ------------------------
plt.figure()
plt.plot(summary["amplitude"], summary["avg_snr_db"], marker="o", label="empirical SNR (dB)")
plt.plot(summary["amplitude"], summary["theory_snr_db"], marker="s", linestyle="--", label="theory SNR (dB)")
plt.xscale("log")
plt.xlabel("message amplitude")
plt.ylabel("SNR (dB)")
plt.title("Encoding SNR vs message amplitude")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "snr_vs_amplitude.png"), dpi=220)
plt.close()

# ------------------------
# 4) Theory-vs-sample std ratio
# ------------------------
plt.figure()
plt.plot(summary["amplitude"], summary["std_ratio_sample_over_theory"], marker="o")
plt.xscale("log")
plt.xlabel("message amplitude")
plt.ylabel("sample_std / theory_std")
plt.title("Encoding slot-error std ratio vs amplitude")
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "std_ratio_vs_amplitude.png"), dpi=220)
plt.close()

# ------------------------
# 5) Distribution plots for dumped amplitudes
# ------------------------
dump_amps = sorted(slots["amplitude"].unique())

dist_summary_rows = []

for amp in dump_amps:
    sub = slots[slots["amplitude"] == amp].copy()
    x = sub["error_real"].to_numpy(dtype=float)
    theory_std = float(sub["theory_std_real"].iloc[0])

    n = len(x)
    mean = float(np.mean(x))
    sample_std = float(np.std(x, ddof=1)) if n > 1 else float("nan")

    if n > 2 and sample_std > 0:
        z = (x - mean) / sample_std
        skew = float(np.mean(z**3))
        excess_kurtosis = float(np.mean(z**4) - 3.0)
        jb = n / 6.0 * (skew**2 + 0.25 * excess_kurtosis**2)
    else:
        skew = float("nan")
        excess_kurtosis = float("nan")
        jb = float("nan")

    dist_summary_rows.append({
        "amplitude": amp,
        "n": n,
        "mean": mean,
        "sample_std": sample_std,
        "theory_std": theory_std,
        "std_ratio": sample_std / theory_std if theory_std > 0 else float("nan"),
        "skew": skew,
        "excess_kurtosis": excess_kurtosis,
        "jb": jb,
    })

    # Histogram + Gaussian overlay
    plt.figure(figsize=(7, 5))
    plt.hist(x, bins=80, density=True, alpha=0.45, label="empirical signed error")

    xs = np.linspace(np.min(x), np.max(x), 600)
    if sample_std > 0:
        plt.plot(xs, gaussian_pdf(xs, mean, sample_std),
                 label=f"fitted N({mean:.2e}, {sample_std:.2e})")
    if theory_std > 0:
        plt.plot(xs, gaussian_pdf(xs, 0.0, theory_std),
                 linestyle="--", label=f"theory N(0, {theory_std:.2e})")

    plt.title(f"Amplitude={amp:g}: signed error histogram")
    plt.xlabel("signed real-slot error")
    plt.ylabel("density")
    plt.legend()
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"amp_{amp:g}_hist.png"), dpi=220)
    plt.close()

    # Standardized histogram
    if sample_std > 0:
        z = (x - mean) / sample_std
        plt.figure(figsize=(7, 5))
        plt.hist(z, bins=80, density=True, alpha=0.45, label="empirical standardized error")
        xs = np.linspace(-5, 5, 600)
        plt.plot(xs, gaussian_pdf(xs, 0.0, 1.0), label="N(0,1)")
        plt.title(f"Amplitude={amp:g}: standardized error")
        plt.xlabel("z-score")
        plt.ylabel("density")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"amp_{amp:g}_z_hist.png"), dpi=220)
        plt.close()

    # QQ plot
    if sample_std > 0 and n >= 20:
        xs_sorted = np.sort(x)
        probs = np.array([(i + 0.5) / n for i in range(n)], dtype=float)
        theo = np.array([NormalDist(mu=mean, sigma=sample_std).inv_cdf(p) for p in probs])

        plt.figure(figsize=(6, 6))
        plt.scatter(theo, xs_sorted, s=6, alpha=0.5)
        lo = min(theo.min(), xs_sorted.min())
        hi = max(theo.max(), xs_sorted.max())
        plt.plot([lo, hi], [lo, hi], "r--", label="y=x")
        plt.title(f"Amplitude={amp:g}: QQ plot")
        plt.xlabel("theoretical quantiles")
        plt.ylabel("empirical quantiles")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"amp_{amp:g}_qq.png"), dpi=220)
        plt.close()

dist_summary = pd.DataFrame(dist_summary_rows)
dist_summary.to_csv(os.path.join(OUT_DIR, "distribution_summary.csv"), index=False)

print(f"Plots written to {OUT_DIR}")