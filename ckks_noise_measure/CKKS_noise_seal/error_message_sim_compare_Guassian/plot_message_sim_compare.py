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


df = pd.read_csv(IN_CSV)
msg = pd.read_csv(MSG_CSV)

OPS = ["encode_only", "fresh", "rescale"]
SELECTED_SLOTS = [0, 1, 2, 3, 7, 15, 31, 63]


def sample_stats(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    n = len(x)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1)) if n > 1 else float("nan")
    if n < 3 or std == 0 or not np.isfinite(std):
        return {
            "n": n,
            "mean": mean,
            "std": std,
            "skew": float("nan"),
            "excess_kurtosis": float("nan"),
        }
    z = (x - mean) / std
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4) - 3.0)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "skew": skew,
        "excess_kurtosis": kurt,
    }


def gaussian_pdf(x, mu, sigma):
    return (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def safe_std(x: np.ndarray):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(np.std(x, ddof=1))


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


def metric_col_for_op(op: str) -> str:
    return "error_real" if op == "encode_only" else "residual_real"


def sim_filter(sub: pd.DataFrame, op: str) -> pd.DataFrame:
    sim = sub[sub["source"] == "sim"].copy()
    if "sim_kind" not in sim.columns:
        return sim
    if op == "fresh":
        fresh_sim = sim[sim["sim_kind"] == "fresh_calibrated_global"].copy()
        if not fresh_sim.empty:
            return fresh_sim
    if op == "rescale":
        rs_sim = sim[sim["sim_kind"] == "rs_calibrated_global"].copy()
        if not rs_sim.empty:
            return rs_sim
    return sim


def per_slot_summary(he_df: pd.DataFrame, sim_df: pd.DataFrame, op: str, scale_bits: int, metric_col: str):
    rows = []
    common_slots = sorted(set(he_df["slot"].unique()).intersection(set(sim_df["slot"].unique())))

    for slot in common_slots:
        he_slot = he_df[he_df["slot"] == slot].copy()
        sim_slot = sim_df[sim_df["slot"] == slot].copy()

        he_out = he_slot["output_real"].to_numpy(dtype=float)
        sim_out = sim_slot["output_real"].to_numpy(dtype=float)
        he_metric = he_slot[metric_col].to_numpy(dtype=float)
        sim_metric = sim_slot[metric_col].to_numpy(dtype=float)

        he_out_mean = float(np.mean(he_out))
        sim_out_mean = float(np.mean(sim_out))
        he_metric_mean = float(np.mean(he_metric))
        sim_metric_mean = float(np.mean(sim_metric))

        he_out_std = safe_std(he_out)
        sim_out_std = safe_std(sim_out)
        he_metric_std = safe_std(he_metric)
        sim_metric_std = safe_std(sim_metric)

        row = {
            "op": op,
            "scale_bits": scale_bits,
            "slot": slot,
            "he_out_mean": he_out_mean,
            "sim_out_mean": sim_out_mean,
            "out_mean_bias": he_out_mean - sim_out_mean,
            "out_mean_abs_bias": abs(he_out_mean - sim_out_mean),
            "he_metric_mean": he_metric_mean,
            "sim_metric_mean": sim_metric_mean,
            "metric_mean_bias": he_metric_mean - sim_metric_mean,
            "metric_mean_abs_bias": abs(he_metric_mean - sim_metric_mean),
            "he_out_std": he_out_std,
            "sim_out_std": sim_out_std,
            "out_std_ratio": he_out_std / sim_out_std if np.isfinite(sim_out_std) and sim_out_std > 0 else np.nan,
            "out_std_gap": he_out_std - sim_out_std if np.isfinite(he_out_std) and np.isfinite(sim_out_std) else np.nan,
            "he_metric_std": he_metric_std,
            "sim_metric_std": sim_metric_std,
            "metric_std_ratio": he_metric_std / sim_metric_std if np.isfinite(sim_metric_std) and sim_metric_std > 0 else np.nan,
            "metric_std_gap": he_metric_std - sim_metric_std if np.isfinite(he_metric_std) and np.isfinite(sim_metric_std) else np.nan,
        }

        if op == "encode_only":
            if np.isfinite(sim_out_std) and sim_out_std > 0:
                row["out_zscore_vs_sim"] = (he_out_mean - sim_out_mean) / sim_out_std
            else:
                row["out_zscore_vs_sim"] = np.nan

            if np.isfinite(sim_metric_std) and sim_metric_std > 0:
                row["metric_zscore_vs_sim"] = (he_metric_mean - sim_metric_mean) / sim_metric_std
            else:
                row["metric_zscore_vs_sim"] = np.nan
        else:
            row["slot_ks_metric"] = ks_two_sample(he_metric, sim_metric)
            row["slot_wasserstein_metric"] = wasserstein_equal_mass(he_metric, sim_metric)
            row["slot_qq_rmse_metric"] = quantile_rmse(he_metric, sim_metric)
            row["slot_ks_out"] = ks_two_sample(he_out, sim_out)
            row["slot_wasserstein_out"] = wasserstein_equal_mass(he_out, sim_out)
            row["slot_qq_rmse_out"] = quantile_rmse(he_out, sim_out)

            merged = pd.merge(
                he_slot[["rep", "slot", "output_real", metric_col]],
                sim_slot[["rep", "slot", "output_real", metric_col]],
                on=["rep", "slot"],
                suffixes=("_he", "_sim"),
                how="inner",
            )
            if not merged.empty:
                delta_out = merged["output_real_he"].to_numpy(dtype=float) - merged["output_real_sim"].to_numpy(dtype=float)
                delta_metric = merged[f"{metric_col}_he"].to_numpy(dtype=float) - merged[f"{metric_col}_sim"].to_numpy(dtype=float)
                row["paired_delta_out_mean"] = float(np.mean(delta_out))
                row["paired_delta_out_std"] = safe_std(delta_out)
                row["paired_delta_metric_mean"] = float(np.mean(delta_metric))
                row["paired_delta_metric_std"] = safe_std(delta_metric)
            else:
                row["paired_delta_out_mean"] = np.nan
                row["paired_delta_out_std"] = np.nan
                row["paired_delta_metric_mean"] = np.nan
                row["paired_delta_metric_std"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows)


plt.figure(figsize=(10, 4))
plt.plot(msg["slot"], msg["x_real"], linewidth=1.0)
plt.title("Fixed deterministic plaintext message used in HE-vs-Gaussian simulation")
plt.xlabel("slot")
plt.ylabel("x_j")
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "fixed_message.png"), dpi=220)
plt.close()

summary_rows = []

for op in OPS:
    sub_op = df[df["op"] == op].copy()
    if sub_op.empty:
        continue

    metric_col = metric_col_for_op(op)

    for scale_bits in sorted(sub_op["scale_bits"].unique()):
        sub = sub_op[sub_op["scale_bits"] == scale_bits].copy()
        he = sub[sub["source"] == "he"].copy()
        sim = sim_filter(sub, op)
        if he.empty or sim.empty:
            continue

        he_metric = he[metric_col].to_numpy(dtype=float)
        sim_metric = sim[metric_col].to_numpy(dtype=float)
        theory_std = float(sub["theory_std_real"].dropna().iloc[0])
        calibrated_std = float(sub["calibrated_std_real"].dropna().iloc[0]) if "calibrated_std_real" in sub.columns else float("nan")
        alpha_fresh = float(sub["alpha_fresh"].dropna().iloc[0]) if "alpha_fresh" in sub.columns and sub["alpha_fresh"].notna().any() else float("nan")

        print(
            f"[start] op={op}, scale=2^{scale_bits}, "
            f"he_n={len(he_metric)}, sim_n={len(sim_metric)}, metric={metric_col}",
            flush=True,
        )

        he_metric_stat = maybe_subsample(he_metric, MAX_STAT_N, seed=scale_bits + 100)
        sim_metric_stat = maybe_subsample(sim_metric, MAX_STAT_N, seed=scale_bits + 200)

        st_he = sample_stats(he_metric_stat)
        st_sim = sample_stats(sim_metric_stat)
        summary_rows.append({
            "op": op,
            "scale_bits": scale_bits,
            "metric_col": metric_col,
            "theory_std_real": theory_std,
            "calibrated_std_real": calibrated_std,
            "alpha_fresh": alpha_fresh,
            "he_n_full": len(he_metric),
            "sim_n_full": len(sim_metric),
            "he_n_stat": st_he["n"],
            "sim_n_stat": st_sim["n"],
            "he_mean": st_he["mean"],
            "he_std": st_he["std"],
            "sim_mean": st_sim["mean"],
            "sim_std": st_sim["std"],
            "std_ratio_he_over_theory": st_he["std"] / theory_std if theory_std > 0 else np.nan,
            "std_ratio_he_over_sim": st_he["std"] / st_sim["std"] if st_sim["std"] > 0 else np.nan,
            "ks_he_vs_sim": ks_two_sample(he_metric_stat, sim_metric_stat),
            "wasserstein_he_vs_sim": wasserstein_equal_mass(he_metric_stat, sim_metric_stat, m=WASS_POINTS),
            "qq_rmse_he_vs_sim": quantile_rmse(he_metric_stat, sim_metric_stat, m=QQ_POINTS),
            "he_skew": st_he["skew"],
            "he_excess_kurtosis": st_he["excess_kurtosis"],
            "sim_skew": st_sim["skew"],
            "sim_excess_kurtosis": st_sim["excess_kurtosis"],
        })

        label_metric = "error" if metric_col == "error_real" else "residual"

        plt.figure(figsize=(7, 5))
        bins = 100
        plt.hist(he_metric_stat, bins=bins, density=True, alpha=0.45, label=f"HE {label_metric}")
        plt.hist(sim_metric_stat, bins=bins, density=True, alpha=0.35, label=f"Plain simulation {label_metric}")
        lo = min(np.min(he_metric_stat), np.min(sim_metric_stat))
        hi = max(np.max(he_metric_stat), np.max(sim_metric_stat))
        xs = np.linspace(lo, hi, 500)
        ref_std = theory_std if op == "encode_only" else calibrated_std
        if np.isfinite(ref_std) and ref_std > 0:
            plt.plot(xs, gaussian_pdf(xs, 0.0, ref_std), "k--", label=f"ref N(0,{ref_std:.2e})")
        plt.title(f"{op}, scale=2^{scale_bits}: HE vs simulation ({label_metric})")
        plt.xlabel(f"real-slot {label_metric}")
        plt.ylabel("density")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        out_path = os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_hist_he_vs_sim.png")
        plt.savefig(out_path, dpi=220)
        plt.close()
        print(f"[saved] {out_path}", flush=True)

        ps = np.linspace(0.001, 0.999, QQ_POINTS)
        q_he = np.quantile(he_metric_stat, ps)
        q_sim = np.quantile(sim_metric_stat, ps)
        lo = min(q_he.min(), q_sim.min())
        hi = max(q_he.max(), q_sim.max())
        plt.figure(figsize=(6, 6))
        plt.scatter(q_sim, q_he, s=6, alpha=0.55)
        plt.plot([lo, hi], [lo, hi], 'r--', label='y=x')
        plt.title(f"{op}, scale=2^{scale_bits}: QQ plot (HE vs sim, {label_metric})")
        plt.xlabel("simulation quantiles")
        plt.ylabel("HE quantiles")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        out_path = os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_qq_he_vs_sim.png")
        plt.savefig(out_path, dpi=220)
        plt.close()
        print(f"[saved] {out_path}", flush=True)

        he_sorted = np.sort(he_metric_stat)
        sim_sorted = np.sort(sim_metric_stat)
        he_cdf = np.arange(1, len(he_sorted) + 1) / len(he_sorted)
        sim_cdf = np.arange(1, len(sim_sorted) + 1) / len(sim_sorted)
        plt.figure(figsize=(7, 5))
        plt.plot(he_sorted, he_cdf, label='HE empirical CDF')
        plt.plot(sim_sorted, sim_cdf, label='Simulation empirical CDF')
        plt.title(f"{op}, scale=2^{scale_bits}: empirical CDF ({label_metric})")
        plt.xlabel(f"real-slot {label_metric}")
        plt.ylabel("CDF")
        plt.legend()
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        out_path = os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_cdf_he_vs_sim.png")
        plt.savefig(out_path, dpi=220)
        plt.close()
        print(f"[saved] {out_path}", flush=True)

        if op == "encode_only":
            he_one = he[he["rep"] == 0].sort_values("slot")
            sim_one = sim[sim["rep"] == 0].sort_values("slot")
            plt.figure(figsize=(10, 4))
            plt.plot(he_one["slot"], he_one[metric_col], label='HE deterministic slot error', linewidth=1.0)
            plt.plot(sim_one["slot"], sim_one[metric_col], label='one Gaussian simulation draw', linewidth=0.9, alpha=0.75)
            plt.axhline(2.0 * theory_std, color='k', linestyle='--', linewidth=0.8, alpha=0.7)
            plt.axhline(-2.0 * theory_std, color='k', linestyle='--', linewidth=0.8, alpha=0.7)
            plt.title(f"encode_only, scale=2^{scale_bits}: slotwise error trace")
            plt.xlabel("slot")
            plt.ylabel("error")
            plt.legend()
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            out_path = os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_slot_trace.png")
            plt.savefig(out_path, dpi=220)
            plt.close()
            print(f"[saved] {out_path}", flush=True)
        else:
            slots = [s for s in SELECTED_SLOTS if s in set(sub["slot"].unique())]
            if slots:
                data = []
                positions = []
                labels = []
                pos = 1
                for slot in slots:
                    he_slot = he[he["slot"] == slot]["output_real"].to_numpy(dtype=float)
                    sim_slot = sim[sim["slot"] == slot]["output_real"].to_numpy(dtype=float)
                    he_slot = maybe_subsample(he_slot, 5000, seed=slot + scale_bits + 1)
                    sim_slot = maybe_subsample(sim_slot, 5000, seed=slot + scale_bits + 101)
                    data.extend([he_slot, sim_slot])
                    positions.extend([pos, pos + 0.35])
                    labels.extend([f"{slot}\nHE", f"{slot}\nSIM"])
                    pos += 1.2
                plt.figure(figsize=(12, 5))
                bp = plt.boxplot(data, positions=positions, widths=0.25, patch_artist=True, showfliers=False)
                for i, patch in enumerate(bp['boxes']):
                    patch.set_alpha(0.55)
                    patch.set_facecolor('tab:blue' if i % 2 == 0 else 'tab:orange')
                plt.xticks(positions, labels)
                plt.title(f"fresh, scale=2^{scale_bits}: output distribution on selected fixed-message slots")
                plt.ylabel("decoded output")
                plt.grid(True, axis='y', alpha=0.25)
                plt.tight_layout()
                out_path = os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_selected_slots_boxplot.png")
                plt.savefig(out_path, dpi=220)
                plt.close()
                print(f"[saved] {out_path}", flush=True)

        slot_df = per_slot_summary(he, sim, op, scale_bits, metric_col)
        slot_csv = os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_slotwise_summary.csv")
        slot_df.to_csv(slot_csv, index=False)

        plt.figure(figsize=(10, 4))
        plt.plot(slot_df["slot"], slot_df["out_mean_bias"], linewidth=1.0)
        plt.axhline(0.0, color="k", linestyle="--", linewidth=0.8)
        plt.title(f"{op}, scale=2^{scale_bits}: slotwise output mean bias (HE - SIM)")
        plt.xlabel("slot")
        plt.ylabel("mean bias")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_slotwise_out_mean_bias.png"), dpi=220)
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.plot(slot_df["slot"], slot_df["out_mean_abs_bias"], linewidth=1.0)
        plt.title(f"{op}, scale=2^{scale_bits}: slotwise absolute output mean bias")
        plt.xlabel("slot")
        plt.ylabel("|mean_HE - mean_SIM|")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_slotwise_out_abs_bias.png"), dpi=220)
        plt.close()

        if op == "encode_only":
            plt.figure(figsize=(10, 4))
            plt.plot(slot_df["slot"], slot_df["out_zscore_vs_sim"], linewidth=1.0)
            plt.axhline(0.0, color="k", linestyle="--", linewidth=0.8)
            plt.axhline(2.0, color="r", linestyle="--", linewidth=0.8, alpha=0.7)
            plt.axhline(-2.0, color="r", linestyle="--", linewidth=0.8, alpha=0.7)
            plt.title(f"encode_only, scale=2^{scale_bits}: slotwise z-score vs simulated slot distribution")
            plt.xlabel("slot")
            plt.ylabel("z-score")
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_slotwise_zscore.png"), dpi=220)
            plt.close()

            z = slot_df["out_zscore_vs_sim"].dropna().to_numpy(dtype=float)
            if len(z) > 0:
                plt.figure(figsize=(7, 5))
                plt.hist(z, bins=60, density=True, alpha=0.55)
                xs = np.linspace(min(z.min(), -4), max(z.max(), 4), 400)
                plt.plot(xs, gaussian_pdf(xs, 0.0, 1.0), "r--", label="N(0,1)")
                plt.title(f"encode_only, scale=2^{scale_bits}: z-score histogram across slots")
                plt.xlabel("z-score")
                plt.ylabel("density")
                plt.legend()
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_zscore_hist.png"), dpi=220)
                plt.close()
        else:
            plt.figure(figsize=(10, 4))
            plt.plot(slot_df["slot"], slot_df["out_std_ratio"], linewidth=1.0)
            plt.axhline(1.0, color="k", linestyle="--", linewidth=0.8)
            plt.title(f"fresh, scale=2^{scale_bits}: slotwise output std ratio (HE / SIM)")
            plt.xlabel("slot")
            plt.ylabel("std ratio")
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_slotwise_out_std_ratio.png"), dpi=220)
            plt.close()

            plt.figure(figsize=(10, 4))
            plt.plot(slot_df["slot"], slot_df["slot_ks_metric"], linewidth=1.0)
            plt.title(f"fresh, scale=2^{scale_bits}: slotwise KS distance on residual")
            plt.xlabel("slot")
            plt.ylabel("KS distance")
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_slotwise_ks_err.png"), dpi=220)
            plt.close()

            tmp = slot_df.dropna(subset=["he_out_std", "sim_out_std"]).copy()
            if not tmp.empty:
                lo = min(tmp["he_out_std"].min(), tmp["sim_out_std"].min())
                hi = max(tmp["he_out_std"].max(), tmp["sim_out_std"].max())
                plt.figure(figsize=(6, 6))
                plt.scatter(tmp["sim_out_std"], tmp["he_out_std"], s=8, alpha=0.5)
                plt.plot([lo, hi], [lo, hi], "r--", label="y=x")
                plt.title(f"fresh, scale=2^{scale_bits}: slotwise output std scatter")
                plt.xlabel("SIM std (per slot)")
                plt.ylabel("HE std (per slot)")
                plt.legend()
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_slotwise_std_scatter.png"), dpi=220)
                plt.close()

            merged_all = pd.merge(
                he[["rep", "slot", "output_real", metric_col]],
                sim[["rep", "slot", "output_real", metric_col]],
                on=["rep", "slot"],
                suffixes=("_he", "_sim"),
                how="inner",
            )
            if not merged_all.empty:
                delta_out = merged_all["output_real_he"].to_numpy(dtype=float) - merged_all["output_real_sim"].to_numpy(dtype=float)
                plt.figure(figsize=(7, 5))
                plt.hist(delta_out, bins=100, density=True, alpha=0.55)
                plt.title(f"fresh, scale=2^{scale_bits}: rep-index paired output delta (HE - SIM)")
                plt.xlabel("paired delta")
                plt.ylabel("density")
                plt.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(OUT_DIR, f"{op}_scale{scale_bits}_paired_delta_out_hist.png"), dpi=220)
                plt.close()

summary_df = pd.DataFrame(summary_rows)
summary_path = os.path.join(OUT_DIR, "he_vs_plain_gaussian_summary.csv")
summary_df.to_csv(summary_path, index=False)

print(f"[done] summary -> {summary_path}", flush=True)
print(f"[done] plots -> {OUT_DIR}", flush=True)
