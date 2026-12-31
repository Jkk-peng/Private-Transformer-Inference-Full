import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = "./ckks_message_sim_compare_out/compare_errors.csv"
MSG_CSV = "./ckks_message_sim_compare_out/fixed_message.csv"
OUT_DIR = "./ckks_message_sim_compare_out/plots"
os.makedirs(OUT_DIR, exist_ok=True)

MAX_STAT_N = 50000
QQ_POINTS = 2000
WASS_POINTS = 2000
SELECTED_SLOTS = [0, 1, 2, 3, 7, 15, 31, 63]


df = pd.read_csv(IN_CSV)
msg = pd.read_csv(MSG_CSV)


def sample_stats(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if n > 1 else float("nan")
    if n < 3 or std == 0 or not np.isfinite(std):
        return {"n": n, "mean": mean, "std": std, "skew": np.nan, "excess_kurtosis": np.nan}
    z = (x - mean) / std
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "skew": float(np.mean(z**3)),
        "excess_kurtosis": float(np.mean(z**4) - 3.0),
    }


def gaussian_pdf(x, mu, sigma):
    return (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def maybe_subsample(x: np.ndarray, n: int = MAX_STAT_N, seed: int = 0):
    x = np.asarray(x, dtype=float)
    if len(x) <= n:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=n, replace=False)
    return x[idx]


def ks_two_sample(x: np.ndarray, y: np.ndarray):
    x = np.sort(np.asarray(x, dtype=float))
    y = np.sort(np.asarray(y, dtype=float))
    z = np.sort(np.concatenate([x, y]))
    cdf_x = np.searchsorted(x, z, side="right") / len(x)
    cdf_y = np.searchsorted(y, z, side="right") / len(y)
    return float(np.max(np.abs(cdf_x - cdf_y)))


def quantile_rmse(x: np.ndarray, y: np.ndarray, m: int = QQ_POINTS):
    ps = np.linspace(0.001, 0.999, m)
    qx = np.quantile(x, ps)
    qy = np.quantile(y, ps)
    return float(np.sqrt(np.mean((qx - qy) ** 2)))


def wasserstein_equal_mass(x: np.ndarray, y: np.ndarray, m: int = WASS_POINTS):
    ps = np.linspace(0.0, 1.0, m)
    xs = np.quantile(x, ps)
    ys = np.quantile(y, ps)
    return float(np.mean(np.abs(xs - ys)))


def safe_std(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(np.std(x, ddof=1))


def metric_col_for_op(op: str) -> str:
    return "error_real" if op == "encode_only" else "residual_real"


def sim_kinds_for_fresh(sub: pd.DataFrame):
    sim = sub[sub["source"] == "sim"].copy()
    kinds = []
    for k in ["fresh_calibrated_global_gaussian", "fresh_calibrated_gmm2_zero_mean"]:
        if k in set(sim["sim_kind"].unique()):
            kinds.append(k)
    return kinds


def label_of_sim_kind(kind: str) -> str:
    return {
        "fresh_calibrated_global_gaussian": "Gaussian sim",
        "fresh_calibrated_gmm2_zero_mean": "GMM(2) sharp-center heavy-tail sim",
        "encode_theory_gaussian": "Gaussian sim",
    }.get(kind, kind)


def short_of_sim_kind(kind: str) -> str:
    return {
        "fresh_calibrated_global_gaussian": "gauss",
        "fresh_calibrated_gmm2_zero_mean": "gmm2",
        "encode_theory_gaussian": "gauss",
    }.get(kind, kind)


def per_slot_summary(he_df: pd.DataFrame, sim_df: pd.DataFrame, metric_col: str, op: str, scale_bits: int, sim_kind: str):
    rows = []
    common_slots = sorted(set(he_df["slot"].unique()).intersection(set(sim_df["slot"].unique())))
    for slot in common_slots:
        he_slot = he_df[he_df["slot"] == slot].copy()
        sim_slot = sim_df[sim_df["slot"] == slot].copy()

        he_out = he_slot["output_real"].to_numpy(dtype=float)
        sim_out = sim_slot["output_real"].to_numpy(dtype=float)
        he_metric = he_slot[metric_col].to_numpy(dtype=float)
        sim_metric = sim_slot[metric_col].to_numpy(dtype=float)

        row = {
            "op": op,
            "scale_bits": scale_bits,
            "sim_kind": sim_kind,
            "slot": slot,
            "he_out_mean": float(np.mean(he_out)),
            "sim_out_mean": float(np.mean(sim_out)),
            "he_metric_mean": float(np.mean(he_metric)),
            "sim_metric_mean": float(np.mean(sim_metric)),
            "he_out_std": safe_std(he_out),
            "sim_out_std": safe_std(sim_out),
            "he_metric_std": safe_std(he_metric),
            "sim_metric_std": safe_std(sim_metric),
        }
        row["out_mean_bias"] = row["he_out_mean"] - row["sim_out_mean"]
        row["out_mean_abs_bias"] = abs(row["out_mean_bias"])
        row["metric_mean_bias"] = row["he_metric_mean"] - row["sim_metric_mean"]
        row["metric_mean_abs_bias"] = abs(row["metric_mean_bias"])
        row["out_std_ratio"] = row["he_out_std"] / row["sim_out_std"] if np.isfinite(row["sim_out_std"]) and row["sim_out_std"] > 0 else np.nan
        row["metric_std_ratio"] = row["he_metric_std"] / row["sim_metric_std"] if np.isfinite(row["sim_metric_std"]) and row["sim_metric_std"] > 0 else np.nan

        if op == "encode_only":
            row["metric_zscore_vs_sim"] = row["metric_mean_bias"] / row["sim_metric_std"] if np.isfinite(row["sim_metric_std"]) and row["sim_metric_std"] > 0 else np.nan
        else:
            row["slot_ks_metric"] = ks_two_sample(he_metric, sim_metric)
            row["slot_wasserstein_metric"] = wasserstein_equal_mass(he_metric, sim_metric)
            row["slot_qq_rmse_metric"] = quantile_rmse(he_metric, sim_metric)
        rows.append(row)
    return pd.DataFrame(rows)


plt.figure(figsize=(10, 4))
plt.plot(msg["slot"], msg["x_real"], linewidth=1.0)
plt.title("Fixed deterministic plaintext message used in HE-vs-plaintext simulation")
plt.xlabel("slot")
plt.ylabel("x_j")
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fixed_message.png"), dpi=220)
plt.close()

summary_rows = []
slot_summary_frames = []

# encode_only (same as before, one sim kind)
sub_encode = df[df["op"] == "encode_only"].copy()
if not sub_encode.empty:
    metric_col = metric_col_for_op("encode_only")
    for scale_bits in sorted(sub_encode["scale_bits"].unique()):
        sub = sub_encode[sub_encode["scale_bits"] == scale_bits].copy()
        he = sub[sub["source"] == "he"].copy()
        sim = sub[(sub["source"] == "sim")].copy()
        if he.empty or sim.empty:
            continue
        he_metric = he[metric_col].to_numpy(dtype=float)
        sim_metric = sim[metric_col].to_numpy(dtype=float)
        theory_std = float(sub["theory_std_real"].dropna().iloc[0])

        he_stat = maybe_subsample(he_metric, MAX_STAT_N, seed=scale_bits + 100)
        sim_stat = maybe_subsample(sim_metric, MAX_STAT_N, seed=scale_bits + 200)

        st_he = sample_stats(he_stat)
        st_sim = sample_stats(sim_stat)
        summary_rows.append({
            "op": "encode_only",
            "scale_bits": scale_bits,
            "sim_kind": "encode_theory_gaussian",
            "metric_col": metric_col,
            "theory_std_real": theory_std,
            "he_mean": st_he["mean"],
            "he_std": st_he["std"],
            "sim_mean": st_sim["mean"],
            "sim_std": st_sim["std"],
            "std_ratio_he_over_sim": st_he["std"] / st_sim["std"] if st_sim["std"] > 0 else np.nan,
            "ks_he_vs_sim": ks_two_sample(he_stat, sim_stat),
            "wasserstein_he_vs_sim": wasserstein_equal_mass(he_stat, sim_stat),
            "qq_rmse_he_vs_sim": quantile_rmse(he_stat, sim_stat),
            "he_skew": st_he["skew"],
            "sim_skew": st_sim["skew"],
            "he_excess_kurtosis": st_he["excess_kurtosis"],
            "sim_excess_kurtosis": st_sim["excess_kurtosis"],
        })

        plt.figure(figsize=(7, 5))
        plt.hist(he_stat, bins=100, density=True, alpha=0.45, label="HE error")
        plt.hist(sim_stat, bins=100, density=True, alpha=0.35, label="Gaussian sim")
        lo = min(np.min(he_stat), np.min(sim_stat))
        hi = max(np.max(he_stat), np.max(sim_stat))
        xs = np.linspace(lo, hi, 400)
        plt.plot(xs, gaussian_pdf(xs, 0.0, theory_std), "k--", label=f"ref N(0,{theory_std:.2e})")
        plt.title(f"encode_only, scale=2^{scale_bits}: HE vs simulation")
        plt.xlabel("real-slot error")
        plt.ylabel("density")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"encode_only_scale{scale_bits}_hist_he_vs_sim.png"), dpi=220)
        plt.close()

        ps = np.linspace(0.001, 0.999, QQ_POINTS)
        q_he = np.quantile(he_stat, ps)
        q_sim = np.quantile(sim_stat, ps)
        lo = min(q_he.min(), q_sim.min())
        hi = max(q_he.max(), q_sim.max())
        plt.figure(figsize=(6, 6))
        plt.scatter(q_sim, q_he, s=5, alpha=0.55)
        plt.plot([lo, hi], [lo, hi], "r--")
        plt.title(f"encode_only, scale=2^{scale_bits}: QQ plot (HE vs sim)")
        plt.xlabel("simulation quantiles")
        plt.ylabel("HE quantiles")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"encode_only_scale{scale_bits}_qq_he_vs_sim.png"), dpi=220)
        plt.close()

        slot_df = per_slot_summary(he, sim, metric_col, "encode_only", scale_bits, "encode_theory_gaussian")
        slot_summary_frames.append(slot_df)
        plt.figure(figsize=(10, 4))
        he_one = he[he["rep"] == 0].sort_values("slot")
        sim_one = sim[sim["rep"] == 0].sort_values("slot")
        plt.plot(he_one["slot"], he_one[metric_col], label="HE deterministic slot error", linewidth=1.0)
        plt.plot(sim_one["slot"], sim_one[metric_col], label="one Gaussian simulation draw", linewidth=0.9, alpha=0.75)
        plt.axhline(2.0 * theory_std, color="k", linestyle="--", linewidth=0.8, alpha=0.7)
        plt.axhline(-2.0 * theory_std, color="k", linestyle="--", linewidth=0.8, alpha=0.7)
        plt.title(f"encode_only, scale=2^{scale_bits}: slotwise error trace")
        plt.xlabel("slot")
        plt.ylabel("error")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"encode_only_scale{scale_bits}_slot_trace.png"), dpi=220)
        plt.close()

        z = slot_df["metric_zscore_vs_sim"].dropna().to_numpy(dtype=float)
        if len(z) > 0:
            plt.figure(figsize=(10, 4))
            plt.plot(slot_df["slot"], slot_df["metric_zscore_vs_sim"], linewidth=1.0)
            plt.axhline(0.0, color="k", linestyle="--", linewidth=0.8)
            plt.axhline(2.0, color="r", linestyle="--", linewidth=0.8, alpha=0.7)
            plt.axhline(-2.0, color="r", linestyle="--", linewidth=0.8, alpha=0.7)
            plt.title(f"encode_only, scale=2^{scale_bits}: slotwise z-score vs simulated slot distribution")
            plt.xlabel("slot")
            plt.ylabel("z-score")
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"encode_only_scale{scale_bits}_slotwise_zscore.png"), dpi=220)
            plt.close()

# fresh: compare Gaussian vs GMM2
sub_fresh = df[df["op"] == "fresh"].copy()
if not sub_fresh.empty:
    metric_col = metric_col_for_op("fresh")
    for scale_bits in sorted(sub_fresh["scale_bits"].unique()):
        sub = sub_fresh[sub_fresh["scale_bits"] == scale_bits].copy()
        he = sub[sub["source"] == "he"].copy()
        if he.empty:
            continue
        sim_kinds = sim_kinds_for_fresh(sub)
        if not sim_kinds:
            continue

        calibrated_std = float(sub["calibrated_std_real"].dropna().iloc[0]) if sub["calibrated_std_real"].notna().any() else np.nan
        gmm_weight = float(sub["mix_weight_core"].dropna().iloc[0]) if sub["mix_weight_core"].notna().any() else np.nan
        gmm_sigma_core = float(sub["mix_sigma_core"].dropna().iloc[0]) if sub["mix_sigma_core"].notna().any() else np.nan
        gmm_sigma_tail = float(sub["mix_sigma_tail"].dropna().iloc[0]) if sub["mix_sigma_tail"].notna().any() else np.nan

        he_metric = he[metric_col].to_numpy(dtype=float)
        he_stat = maybe_subsample(he_metric, MAX_STAT_N, seed=scale_bits + 1000)
        he_stats = sample_stats(he_stat)

        sim_groups = {}
        stat_groups = {}
        slot_groups = {}
        for k in sim_kinds:
            sim_k = sub[(sub["source"] == "sim") & (sub["sim_kind"] == k)].copy()
            if sim_k.empty:
                continue
            sim_groups[k] = sim_k
            stat_groups[k] = maybe_subsample(sim_k[metric_col].to_numpy(dtype=float), MAX_STAT_N, seed=abs(hash((scale_bits, k))) % (2**31))
            slot_groups[k] = per_slot_summary(he, sim_k, metric_col, "fresh", scale_bits, k)
            slot_summary_frames.append(slot_groups[k])

            st_sim = sample_stats(stat_groups[k])
            summary_rows.append({
                "op": "fresh",
                "scale_bits": scale_bits,
                "sim_kind": k,
                "metric_col": metric_col,
                "calibrated_std_real": calibrated_std,
                "mix_weight_core": gmm_weight,
                "mix_sigma_core": gmm_sigma_core,
                "mix_sigma_tail": gmm_sigma_tail,
                "he_mean": he_stats["mean"],
                "he_std": he_stats["std"],
                "sim_mean": st_sim["mean"],
                "sim_std": st_sim["std"],
                "std_ratio_he_over_sim": he_stats["std"] / st_sim["std"] if st_sim["std"] > 0 else np.nan,
                "ks_he_vs_sim": ks_two_sample(he_stat, stat_groups[k]),
                "wasserstein_he_vs_sim": wasserstein_equal_mass(he_stat, stat_groups[k]),
                "qq_rmse_he_vs_sim": quantile_rmse(he_stat, stat_groups[k]),
                "he_skew": he_stats["skew"],
                "sim_skew": st_sim["skew"],
                "he_excess_kurtosis": he_stats["excess_kurtosis"],
                "sim_excess_kurtosis": st_sim["excess_kurtosis"],
                "median_slot_abs_bias": float(slot_groups[k]["out_mean_abs_bias"].median()),
                "median_slot_std_ratio": float(slot_groups[k]["out_std_ratio"].median()),
                "median_slot_ks_metric": float(slot_groups[k]["slot_ks_metric"].median()),
            })

        # Hist overlay: HE vs both sims
        plt.figure(figsize=(8, 5))
        plt.hist(he_stat, bins=100, density=True, alpha=0.40, label="HE residual")
        for k in sim_kinds:
            plt.hist(stat_groups[k], bins=100, density=True, alpha=0.25, label=label_of_sim_kind(k))
        if np.isfinite(calibrated_std) and calibrated_std > 0:
            xs = np.linspace(min(np.min(he_stat), *[np.min(stat_groups[k]) for k in sim_kinds]), max(np.max(he_stat), *[np.max(stat_groups[k]) for k in sim_kinds]), 500)
            plt.plot(xs, gaussian_pdf(xs, 0.0, calibrated_std), "k--", label=f"ref N(0,{calibrated_std:.2e})")
        plt.title(f"fresh, scale=2^{scale_bits}: HE vs Gaussian vs GMM2 (residual)")
        plt.xlabel("real-slot residual")
        plt.ylabel("density")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_hist_he_vs_gauss_vs_gmm.png"), dpi=220)
        plt.close()

        # CDF overlay
        plt.figure(figsize=(8, 5))
        he_sorted = np.sort(he_stat)
        he_cdf = np.arange(1, len(he_sorted) + 1) / len(he_sorted)
        plt.plot(he_sorted, he_cdf, label="HE empirical CDF", linewidth=2.0)
        for k in sim_kinds:
            ss = np.sort(stat_groups[k])
            cc = np.arange(1, len(ss) + 1) / len(ss)
            plt.plot(ss, cc, label=label_of_sim_kind(k))
        plt.title(f"fresh, scale=2^{scale_bits}: empirical CDF (residual)")
        plt.xlabel("real-slot residual")
        plt.ylabel("CDF")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_cdf_he_vs_gauss_vs_gmm.png"), dpi=220)
        plt.close()

        # QQ plots for each sim kind
        for k in sim_kinds:
            ps = np.linspace(0.001, 0.999, QQ_POINTS)
            q_he = np.quantile(he_stat, ps)
            q_sim = np.quantile(stat_groups[k], ps)
            lo = min(q_he.min(), q_sim.min())
            hi = max(q_he.max(), q_sim.max())
            plt.figure(figsize=(6, 6))
            plt.scatter(q_sim, q_he, s=6, alpha=0.55)
            plt.plot([lo, hi], [lo, hi], "r--", label="y=x")
            plt.title(f"fresh, scale=2^{scale_bits}: QQ plot (HE vs {short_of_sim_kind(k)}, residual)")
            plt.xlabel("simulation quantiles")
            plt.ylabel("HE quantiles")
            plt.legend()
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_qq_he_vs_{short_of_sim_kind(k)}.png"), dpi=220)
            plt.close()

        # Compare per-slot metric histograms across sim kinds
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for k in sim_kinds:
            sg = slot_groups[k]
            axes[0].hist(sg["out_mean_abs_bias"].dropna().to_numpy(dtype=float), bins=80, density=True, alpha=0.35, label=label_of_sim_kind(k))
            axes[1].hist(sg["out_std_ratio"].dropna().to_numpy(dtype=float), bins=80, density=True, alpha=0.35, label=label_of_sim_kind(k))
            axes[2].hist(sg["slot_ks_metric"].dropna().to_numpy(dtype=float), bins=80, density=True, alpha=0.35, label=label_of_sim_kind(k))
        axes[0].set_title("slotwise abs output mean bias")
        axes[0].set_xlabel("|mean_HE - mean_SIM|")
        axes[1].set_title("slotwise output std ratio (HE / SIM)")
        axes[1].set_xlabel("std ratio")
        axes[1].axvline(1.0, color="k", linestyle="--", linewidth=0.8)
        axes[2].set_title("slotwise KS distance on residual")
        axes[2].set_xlabel("KS distance")
        for ax in axes:
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
        fig.suptitle(f"fresh, scale=2^{scale_bits}: slotwise comparison (Gaussian vs GMM2)")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_slotwise_compare_histograms.png"), dpi=220)
        plt.close(fig)

        # Default high-fidelity target = GMM2 if present, else first sim
        target_kind = "fresh_calibrated_gmm2_zero_mean" if "fresh_calibrated_gmm2_zero_mean" in sim_kinds else sim_kinds[0]
        target_slot = slot_groups[target_kind]
        short = short_of_sim_kind(target_kind)

        plt.figure(figsize=(10, 4))
        plt.plot(target_slot["slot"], target_slot["out_mean_bias"], linewidth=1.0)
        plt.axhline(0.0, color="k", linestyle="--", linewidth=0.8)
        plt.title(f"fresh, scale=2^{scale_bits}: slotwise output mean bias ({short})")
        plt.xlabel("slot")
        plt.ylabel("mean bias")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{short}_slotwise_out_mean_bias.png"), dpi=220)
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.plot(target_slot["slot"], target_slot["out_mean_abs_bias"], linewidth=1.0)
        plt.title(f"fresh, scale=2^{scale_bits}: slotwise absolute output mean bias ({short})")
        plt.xlabel("slot")
        plt.ylabel("|mean_HE - mean_SIM|")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{short}_slotwise_out_abs_bias.png"), dpi=220)
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.plot(target_slot["slot"], target_slot["slot_ks_metric"], linewidth=1.0)
        plt.title(f"fresh, scale=2^{scale_bits}: slotwise KS distance on residual ({short})")
        plt.xlabel("slot")
        plt.ylabel("KS distance")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{short}_slotwise_ks_metric.png"), dpi=220)
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.plot(target_slot["slot"], target_slot["out_std_ratio"], linewidth=1.0)
        plt.axhline(1.0, color="k", linestyle="--", linewidth=0.8)
        plt.title(f"fresh, scale=2^{scale_bits}: slotwise output std ratio (HE / SIM, {short})")
        plt.xlabel("slot")
        plt.ylabel("std ratio")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{short}_slotwise_out_std_ratio.png"), dpi=220)
        plt.close()

        tmp = target_slot.dropna(subset=["he_out_std", "sim_out_std"]).copy()
        if not tmp.empty:
            lo = min(tmp["he_out_std"].min(), tmp["sim_out_std"].min())
            hi = max(tmp["he_out_std"].max(), tmp["sim_out_std"].max())
            plt.figure(figsize=(6, 6))
            plt.scatter(tmp["sim_out_std"], tmp["he_out_std"], s=8, alpha=0.45)
            plt.plot([lo, hi], [lo, hi], "r--", label="y=x")
            plt.title(f"fresh, scale=2^{scale_bits}: slotwise output std scatter ({short})")
            plt.xlabel("SIM std (per slot)")
            plt.ylabel("HE std (per slot)")
            plt.legend()
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{short}_slotwise_std_scatter.png"), dpi=220)
            plt.close()

        # three-way selected-slot boxplot: HE / Gaussian / GMM2
        slots = [s for s in SELECTED_SLOTS if s in set(sub["slot"].unique())]
        if slots:
            data = []
            positions = []
            labels = []
            pos = 1.0
            for slot in slots:
                he_slot = maybe_subsample(he[he["slot"] == slot]["output_real"].to_numpy(dtype=float), 5000, seed=slot + scale_bits + 1)
                data.append(he_slot); positions.append(pos); labels.append(f"{slot}\nHE")
                pos += 0.28
                if "fresh_calibrated_global_gaussian" in sim_groups:
                    gg = maybe_subsample(sim_groups["fresh_calibrated_global_gaussian"][sim_groups["fresh_calibrated_global_gaussian"]["slot"] == slot]["output_real"].to_numpy(dtype=float), 5000, seed=slot + scale_bits + 101)
                    data.append(gg); positions.append(pos); labels.append(f"{slot}\nG")
                    pos += 0.28
                if "fresh_calibrated_gmm2_zero_mean" in sim_groups:
                    gm = maybe_subsample(sim_groups["fresh_calibrated_gmm2_zero_mean"][sim_groups["fresh_calibrated_gmm2_zero_mean"]["slot"] == slot]["output_real"].to_numpy(dtype=float), 5000, seed=slot + scale_bits + 201)
                    data.append(gm); positions.append(pos); labels.append(f"{slot}\nM")
                    pos += 0.55
            plt.figure(figsize=(14, 5))
            bp = plt.boxplot(data, positions=positions, widths=0.18, patch_artist=True, showfliers=False)
            color_cycle = ["tab:blue", "tab:orange", "tab:green"]
            for i, patch in enumerate(bp["boxes"]):
                patch.set_alpha(0.55)
                patch.set_facecolor(color_cycle[i % len(color_cycle)])
            plt.xticks(positions, labels)
            plt.title(f"fresh, scale=2^{scale_bits}: output distribution on selected fixed-message slots")
            plt.ylabel("decoded output")
            plt.grid(True, axis="y", alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_selected_slots_boxplot_compare.png"), dpi=220)
            plt.close()

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUT_DIR, "he_vs_plain_sim_summary_v3.csv"), index=False)
if slot_summary_frames:
    pd.concat(slot_summary_frames, ignore_index=True).to_csv(os.path.join(OUT_DIR, "slotwise_summary_v3.csv"), index=False)

print(f"[done] summary -> {os.path.join(OUT_DIR, 'he_vs_plain_sim_summary_v3.csv')}", flush=True)
print(f"[done] slotwise -> {os.path.join(OUT_DIR, 'slotwise_summary_v3.csv')}", flush=True)
print(f"[done] plots -> {OUT_DIR}", flush=True)
