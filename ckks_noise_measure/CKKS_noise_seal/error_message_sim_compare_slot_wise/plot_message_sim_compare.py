
import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = "./ckks_message_sim_compare_out/compare_errors.csv"
MSG_CSV = "./ckks_message_sim_compare_out/fixed_message.csv"
SLOT_FEAT_CSV = "./ckks_message_sim_compare_out/slotwise_feature_summary.csv"
OUT_DIR = "./ckks_message_sim_compare_out/plots"
os.makedirs(OUT_DIR, exist_ok=True)

MAX_STAT_N = 50000
QQ_POINTS = 2000
WASS_POINTS = 2000
SELECTED_SLOTS = [0, 1, 2, 3, 7, 15, 31, 63]

df = pd.read_csv(IN_CSV)
msg = pd.read_csv(MSG_CSV)
slot_feat = pd.read_csv(SLOT_FEAT_CSV) if os.path.exists(SLOT_FEAT_CSV) else pd.DataFrame()


def maybe_subsample(x: np.ndarray, n: int = MAX_STAT_N, seed: int = 0):
    x = np.asarray(x, dtype=float)
    if len(x) <= n:
        return x
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=n, replace=False)
    return x[idx]


def sample_stats(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(np.mean(x)) if n else np.nan
    std = float(np.std(x, ddof=1)) if n > 1 else np.nan
    if n < 3 or not np.isfinite(std) or std == 0:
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
    sigma = max(float(sigma), 1e-18)
    return (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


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
    qx = np.quantile(x, ps)
    qy = np.quantile(y, ps)
    return float(np.mean(np.abs(qx - qy)))


def safe_std(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    return float(np.std(x, ddof=1)) if len(x) > 1 else np.nan


def metric_col_for_op(op: str) -> str:
    return "error_real" if op == "encode_only" else "residual_real"


LABELS = {
    "encode_theory_gaussian": "Gaussian sim",
    "fresh_calibrated_global_gaussian": "Global Gaussian sim",
    "fresh_calibrated_gmm2_zero_mean": "Global GMM(2) sim",
    "fresh_slotwise_locscale_gaussian": "Slotwise loc-scale Gaussian sim",
    "fresh_slotwise_locscale_gmm2": "Slotwise loc-scale GMM(2) sim",
}
SHORT = {
    "encode_theory_gaussian": "gauss",
    "fresh_calibrated_global_gaussian": "global_gauss",
    "fresh_calibrated_gmm2_zero_mean": "global_gmm2",
    "fresh_slotwise_locscale_gaussian": "slot_gauss",
    "fresh_slotwise_locscale_gmm2": "slot_gmm2",
}


def label(kind: str) -> str:
    return LABELS.get(kind, kind)


def short(kind: str) -> str:
    return SHORT.get(kind, kind)


def available_fresh_sim_kinds(sub: pd.DataFrame):
    order = [
        "fresh_calibrated_global_gaussian",
        "fresh_calibrated_gmm2_zero_mean",
        "fresh_slotwise_locscale_gaussian",
        "fresh_slotwise_locscale_gmm2",
    ]
    have = set(sub[sub["source"] == "sim"]["sim_kind"].unique())
    return [k for k in order if k in have]


def per_slot_summary(he_df: pd.DataFrame, sim_df: pd.DataFrame, metric_col: str, op: str, scale_bits: int, sim_kind: str):
    rows = []
    common_slots = sorted(set(he_df["slot"]).intersection(set(sim_df["slot"])))
    for slot in common_slots:
        he_slot = he_df[he_df["slot"] == slot]
        sim_slot = sim_df[sim_df["slot"] == slot]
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
        if len(he_metric) > 1 and len(sim_metric) > 1:
            row["slot_ks_metric"] = ks_two_sample(he_metric, sim_metric)
            row["slot_wasserstein_metric"] = wasserstein_equal_mass(he_metric, sim_metric)
            row["slot_qq_rmse_metric"] = quantile_rmse(he_metric, sim_metric)
        else:
            row["slot_ks_metric"] = np.nan
            row["slot_wasserstein_metric"] = np.nan
            row["slot_qq_rmse_metric"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# fixed message plot
plt.figure(figsize=(10, 4))
plt.plot(msg["slot"], msg["x_real"], linewidth=1.0)
plt.title("Fixed deterministic plaintext message")
plt.xlabel("slot")
plt.ylabel("x_j")
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fixed_message.png"), dpi=220)
plt.close()

summary_rows = []
slotwise_frames = []
feature_rows = []

# encode_only: keep a basic comparison
sub_encode = df[df["op"] == "encode_only"].copy()
if not sub_encode.empty:
    metric_col = metric_col_for_op("encode_only")
    for scale_bits in sorted(sub_encode["scale_bits"].unique()):
        sub = sub_encode[sub_encode["scale_bits"] == scale_bits]
        he = sub[sub["source"] == "he"]
        sim = sub[(sub["source"] == "sim") & (sub["sim_kind"] == "encode_theory_gaussian")]
        if he.empty or sim.empty:
            continue

        he_metric = maybe_subsample(he[metric_col].to_numpy(dtype=float), seed=scale_bits + 1)
        sim_metric = maybe_subsample(sim[metric_col].to_numpy(dtype=float), seed=scale_bits + 2)
        th_std = float(sub["theory_std_real"].dropna().iloc[0])

        st_he = sample_stats(he_metric)
        st_sim = sample_stats(sim_metric)
        summary_rows.append({
            "op": "encode_only",
            "scale_bits": scale_bits,
            "sim_kind": "encode_theory_gaussian",
            "he_std": st_he["std"],
            "sim_std": st_sim["std"],
            "ks_he_vs_sim": ks_two_sample(he_metric, sim_metric),
            "qq_rmse_he_vs_sim": quantile_rmse(he_metric, sim_metric),
            "wasserstein_he_vs_sim": wasserstein_equal_mass(he_metric, sim_metric),
            "theory_std_real": th_std,
        })

# fresh: main analysis
sub_fresh = df[df["op"] == "fresh"].copy()
if not sub_fresh.empty:
    metric_col = metric_col_for_op("fresh")
    for scale_bits in sorted(sub_fresh["scale_bits"].unique()):
        sub = sub_fresh[sub_fresh["scale_bits"] == scale_bits].copy()
        he = sub[sub["source"] == "he"].copy()
        if he.empty:
            continue

        sim_kinds = available_fresh_sim_kinds(sub)
        sim_groups = {k: sub[(sub["source"] == "sim") & (sub["sim_kind"] == k)].copy() for k in sim_kinds}
        if not sim_groups:
            continue

        he_metric = maybe_subsample(he[metric_col].to_numpy(dtype=float), seed=scale_bits + 10)
        he_stat = sample_stats(he_metric)

        group_metrics = {}
        for k in sim_kinds:
            sim_metric = maybe_subsample(sim_groups[k][metric_col].to_numpy(dtype=float), seed=scale_bits + 100 + hash(k) % 997)
            group_metrics[k] = sim_metric
            st = sample_stats(sim_metric)
            summary_rows.append({
                "op": "fresh",
                "scale_bits": scale_bits,
                "sim_kind": k,
                "he_std": he_stat["std"],
                "sim_std": st["std"],
                "he_skew": he_stat["skew"],
                "sim_skew": st["skew"],
                "he_excess_kurtosis": he_stat["excess_kurtosis"],
                "sim_excess_kurtosis": st["excess_kurtosis"],
                "ks_he_vs_sim": ks_two_sample(he_metric, sim_metric),
                "qq_rmse_he_vs_sim": quantile_rmse(he_metric, sim_metric),
                "wasserstein_he_vs_sim": wasserstein_equal_mass(he_metric, sim_metric),
            })

        # global hist
        plt.figure(figsize=(8, 5))
        plt.hist(he_metric, bins=100, density=True, alpha=0.40, label="HE residual")
        for k in sim_kinds:
            plt.hist(group_metrics[k], bins=100, density=True, alpha=0.22, label=label(k))
        ref_std = float(sub["calibrated_std_real"].dropna().iloc[0])
        xs = np.linspace(min(np.min(he_metric), *[np.min(group_metrics[k]) for k in sim_kinds]),
                         max(np.max(he_metric), *[np.max(group_metrics[k]) for k in sim_kinds]), 500)
        plt.plot(xs, gaussian_pdf(xs, 0.0, ref_std), "k--", label=f"ref N(0,{ref_std:.2e})")
        plt.title(f"fresh, scale=2^{scale_bits}: HE vs sims (residual)")
        plt.xlabel("real-slot residual")
        plt.ylabel("density")
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_hist_he_vs_all.png"), dpi=220)
        plt.close()

        # cdf
        plt.figure(figsize=(8, 5))
        hs = np.sort(he_metric)
        plt.plot(hs, np.arange(1, len(hs) + 1) / len(hs), label="HE empirical CDF", linewidth=2.0)
        for k in sim_kinds:
            ss = np.sort(group_metrics[k])
            plt.plot(ss, np.arange(1, len(ss) + 1) / len(ss), label=label(k))
        plt.title(f"fresh, scale=2^{scale_bits}: empirical CDF (residual)")
        plt.xlabel("real-slot residual")
        plt.ylabel("CDF")
        plt.legend(fontsize=8)
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_cdf_he_vs_all.png"), dpi=220)
        plt.close()

        # qq for each sim
        ps = np.linspace(0.001, 0.999, QQ_POINTS)
        q_he = np.quantile(he_metric, ps)
        for k in sim_kinds:
            q_sim = np.quantile(group_metrics[k], ps)
            lo = min(q_he.min(), q_sim.min())
            hi = max(q_he.max(), q_sim.max())
            plt.figure(figsize=(6, 6))
            plt.scatter(q_sim, q_he, s=5, alpha=0.55)
            plt.plot([lo, hi], [lo, hi], "r--")
            plt.title(f"fresh, scale=2^{scale_bits}: QQ plot (HE vs {short(k)}, residual)")
            plt.xlabel("simulation quantiles")
            plt.ylabel("HE quantiles")
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_qq_he_vs_{short(k)}.png"), dpi=220)
            plt.close()

        # per-slot summaries
        slot_groups = {}
        for k in sim_kinds:
            slot_df = per_slot_summary(he, sim_groups[k], metric_col, "fresh", scale_bits, k)
            slot_groups[k] = slot_df
            slotwise_frames.append(slot_df)

        # compare histograms for slotwise metrics
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for k in sim_kinds:
            sg = slot_groups[k]
            axes[0].hist(sg["out_mean_abs_bias"].dropna().to_numpy(dtype=float), bins=80, density=True, alpha=0.32, label=label(k))
            axes[1].hist(sg["out_std_ratio"].dropna().to_numpy(dtype=float), bins=80, density=True, alpha=0.32, label=label(k))
            axes[2].hist(sg["slot_ks_metric"].dropna().to_numpy(dtype=float), bins=80, density=True, alpha=0.32, label=label(k))
        axes[0].set_title("slotwise abs output mean bias")
        axes[0].set_xlabel("|mean_HE - mean_SIM|")
        axes[1].set_title("slotwise output std ratio (HE / SIM)")
        axes[1].set_xlabel("std ratio")
        axes[1].axvline(1.0, color="k", linestyle="--", linewidth=0.8)
        axes[2].set_title("slotwise KS distance on residual")
        axes[2].set_xlabel("KS distance")
        for ax in axes:
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=7)
        fig.suptitle(f"fresh, scale=2^{scale_bits}: slotwise comparison")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_slotwise_compare_histograms.png"), dpi=220)
        plt.close(fig)

        # best target = slotwise locscale gmm2 if present
        if "fresh_slotwise_locscale_gmm2" in sim_kinds:
            target_kind = "fresh_slotwise_locscale_gmm2"
        elif "fresh_slotwise_locscale_gaussian" in sim_kinds:
            target_kind = "fresh_slotwise_locscale_gaussian"
        elif "fresh_calibrated_gmm2_zero_mean" in sim_kinds:
            target_kind = "fresh_calibrated_gmm2_zero_mean"
        else:
            target_kind = sim_kinds[0]

        target_slot = slot_groups[target_kind]
        sh = short(target_kind)

        plt.figure(figsize=(10, 4))
        plt.plot(target_slot["slot"], target_slot["out_mean_abs_bias"], linewidth=1.0)
        plt.title(f"fresh, scale=2^{scale_bits}: slotwise absolute output mean bias ({sh})")
        plt.xlabel("slot")
        plt.ylabel("|mean_HE - mean_SIM|")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{sh}_slotwise_out_abs_bias.png"), dpi=220)
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.plot(target_slot["slot"], target_slot["out_mean_bias"], linewidth=1.0)
        plt.axhline(0.0, color="k", linestyle="--", linewidth=0.8)
        plt.title(f"fresh, scale=2^{scale_bits}: slotwise output mean bias ({sh})")
        plt.xlabel("slot")
        plt.ylabel("mean bias")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{sh}_slotwise_out_mean_bias.png"), dpi=220)
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.plot(target_slot["slot"], target_slot["out_std_ratio"], linewidth=1.0)
        plt.axhline(1.0, color="k", linestyle="--", linewidth=0.8)
        plt.title(f"fresh, scale=2^{scale_bits}: slotwise output std ratio (HE / SIM, {sh})")
        plt.xlabel("slot")
        plt.ylabel("std ratio")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{sh}_slotwise_out_std_ratio.png"), dpi=220)
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.plot(target_slot["slot"], target_slot["slot_ks_metric"], linewidth=1.0)
        plt.title(f"fresh, scale=2^{scale_bits}: slotwise KS distance on residual ({sh})")
        plt.xlabel("slot")
        plt.ylabel("KS distance")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{sh}_slotwise_ks_metric.png"), dpi=220)
        plt.close()

        tmp = target_slot.dropna(subset=["he_out_std", "sim_out_std"])
        if not tmp.empty:
            lo = min(tmp["he_out_std"].min(), tmp["sim_out_std"].min())
            hi = max(tmp["he_out_std"].max(), tmp["sim_out_std"].max())
            plt.figure(figsize=(6, 6))
            plt.scatter(tmp["sim_out_std"], tmp["he_out_std"], s=8, alpha=0.45)
            plt.plot([lo, hi], [lo, hi], "r--", label="y=x")
            plt.title(f"fresh, scale=2^{scale_bits}: slotwise output std scatter ({sh})")
            plt.xlabel("SIM std (per slot)")
            plt.ylabel("HE std (per slot)")
            plt.legend()
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_{sh}_slotwise_std_scatter.png"), dpi=220)
            plt.close()

        # selected slot boxplots
        slots = [s for s in SELECTED_SLOTS if s in set(sub["slot"].unique())]
        if slots:
            data = []
            positions = []
            labels_ = []
            pos = 1.0
            representative = ["none"] + [k for k in sim_kinds if k in ("fresh_calibrated_global_gaussian", "fresh_slotwise_locscale_gmm2")]
            for slot in slots:
                he_slot = maybe_subsample(he[he["slot"] == slot]["output_real"].to_numpy(dtype=float), 5000, seed=scale_bits + slot + 1)
                data.append(he_slot); positions.append(pos); labels_.append(f"{slot}\nHE"); pos += 0.28
                for k in representative[1:]:
                    arr = maybe_subsample(sim_groups[k][sim_groups[k]["slot"] == slot]["output_real"].to_numpy(dtype=float), 5000, seed=scale_bits + slot + 100 + len(data))
                    data.append(arr)
                    positions.append(pos)
                    labels_.append(f"{slot}\n{short(k)}")
                    pos += 0.28
                pos += 0.32
            plt.figure(figsize=(16, 5))
            bp = plt.boxplot(data, positions=positions, widths=0.18, patch_artist=True, showfliers=False)
            colors = ["tab:blue", "tab:orange", "tab:green"]
            for i, patch in enumerate(bp["boxes"]):
                patch.set_facecolor(colors[i % len(colors)])
                patch.set_alpha(0.55)
            plt.xticks(positions, labels_)
            plt.title(f"fresh, scale=2^{scale_bits}: output distribution on selected fixed-message slots")
            plt.ylabel("decoded output")
            plt.grid(True, axis="y", alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_selected_slots_boxplot_compare.png"), dpi=220)
            plt.close()

        # slot feature diagnostics from HE
        if not slot_feat.empty:
            feat = slot_feat[slot_feat["scale_bits"] == scale_bits].copy()
            if not feat.empty:
                # feature summary rows
                feature_rows.append({
                    "scale_bits": scale_bits,
                    "corr_std_absx": float(np.corrcoef(feat["std_resid_he"], feat["abs_x_real"])[0,1]) if feat["std_resid_he"].std() > 0 and feat["abs_x_real"].std() > 0 else np.nan,
                    "corr_absmean_absx": float(np.corrcoef(np.abs(feat["mu_resid_he"]), feat["abs_x_real"])[0,1]) if np.abs(feat["mu_resid_he"]).std() > 0 and feat["abs_x_real"].std() > 0 else np.nan,
                    "median_std_resid_he": float(feat["std_resid_he"].median()),
                    "median_abs_mu_resid_he": float(np.abs(feat["mu_resid_he"]).median()),
                    "median_abs_skew_he": float(np.abs(feat["skew_resid_he"]).median()),
                    "median_excess_kurt_he": float(feat["excess_kurt_resid_he"].median()),
                    "pooled_base_weight_core": float(feat["slotwise_base_mix_weight_core"].iloc[0]),
                    "pooled_base_sigma_core": float(feat["slotwise_base_mix_sigma_core"].iloc[0]),
                    "pooled_base_sigma_tail": float(feat["slotwise_base_mix_sigma_tail"].iloc[0]),
                })

                plt.figure(figsize=(6, 5))
                plt.scatter(feat["abs_x_real"], feat["std_resid_he"], s=8, alpha=0.45)
                plt.title(f"fresh, scale=2^{scale_bits}: slot feature std vs |x_j|")
                plt.xlabel("|x_j|")
                plt.ylabel("HE residual std (slot)")
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_slot_feature_std_vs_absx.png"), dpi=220)
                plt.close()

                plt.figure(figsize=(6, 5))
                plt.scatter(feat["abs_x_real"], np.abs(feat["mu_resid_he"]), s=8, alpha=0.45)
                plt.title(f"fresh, scale=2^{scale_bits}: slot feature |mean residual| vs |x_j|")
                plt.xlabel("|x_j|")
                plt.ylabel("|HE residual mean|")
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_slot_feature_absmean_vs_absx.png"), dpi=220)
                plt.close()

                plt.figure(figsize=(6, 5))
                plt.hist(feat["skew_resid_he"].dropna().to_numpy(dtype=float), bins=80, density=True, alpha=0.7)
                plt.title(f"fresh, scale=2^{scale_bits}: slotwise residual skew")
                plt.xlabel("skew")
                plt.ylabel("density")
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_slot_feature_skew_hist.png"), dpi=220)
                plt.close()

                plt.figure(figsize=(6, 5))
                plt.hist(feat["excess_kurt_resid_he"].dropna().to_numpy(dtype=float), bins=80, density=True, alpha=0.7)
                plt.title(f"fresh, scale=2^{scale_bits}: slotwise residual excess kurtosis")
                plt.xlabel("excess kurtosis")
                plt.ylabel("density")
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_slot_feature_kurt_hist.png"), dpi=220)
                plt.close()

                ff = feat.sort_values("std_resid_he").reset_index(drop=True)
                plt.figure(figsize=(10, 4))
                plt.plot(ff.index, ff["std_resid_he"], linewidth=1.0)
                plt.title(f"fresh, scale=2^{scale_bits}: slotwise residual std rank")
                plt.xlabel("slot rank")
                plt.ylabel("HE residual std")
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_slot_feature_std_rank.png"), dpi=220)
                plt.close()

                plt.figure(figsize=(6, 5))
                plt.scatter(feat["std_resid_he"], feat["excess_kurt_resid_he"], s=8, alpha=0.45)
                plt.title(f"fresh, scale=2^{scale_bits}: slotwise std vs excess kurtosis")
                plt.xlabel("HE residual std")
                plt.ylabel("HE residual excess kurtosis")
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"fresh_scale{scale_bits}_slot_feature_std_vs_kurt.png"), dpi=220)
                plt.close()

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(os.path.join(OUT_DIR, "he_vs_plain_sim_summary_v4.csv"), index=False)

if slotwise_frames:
    slotwise_df = pd.concat(slotwise_frames, ignore_index=True)
    slotwise_df.to_csv(os.path.join(OUT_DIR, "slotwise_summary_v4.csv"), index=False)

if feature_rows:
    pd.DataFrame(feature_rows).to_csv(os.path.join(OUT_DIR, "slotwise_feature_diagnostics_v4.csv"), index=False)

print(f"[done] summary -> {os.path.join(OUT_DIR, 'he_vs_plain_sim_summary_v4.csv')}", flush=True)
print(f"[done] slotwise -> {os.path.join(OUT_DIR, 'slotwise_summary_v4.csv')}", flush=True)
print(f"[done] features -> {os.path.join(OUT_DIR, 'slotwise_feature_diagnostics_v4.csv')}", flush=True)
print(f"[done] plots -> {OUT_DIR}", flush=True)
