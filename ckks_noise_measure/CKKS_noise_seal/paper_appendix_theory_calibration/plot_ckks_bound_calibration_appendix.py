#!/usr/bin/env python3
"""Audit CKKS maximum-error models against per-trial SEAL measurements."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np


MEASURED = "#252525"
ANALYTIC = "#b64a45"
CALIBRATED = "#286ca6"
WHISKER = "#777777"
GRID = "#777777"
SPINE = "#3b3b3b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detailed-csv", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    return parser.parse_args()


def configure_fonts() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "mathtext.fallback": None,
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def collect_series(
    rows: list[dict[str, str]], op: str, measured_column: str, kappa: float
) -> dict[str, np.ndarray | float | int]:
    grouped: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if row["op"] != op:
            continue
        try:
            measured = float(row[measured_column])
            calibrated = float(row["theory_inf_real"])
        except (TypeError, ValueError):
            continue
        if math.isfinite(measured) and math.isfinite(calibrated):
            grouped[int(row["scale_bits"])].append((measured, calibrated))

    if not grouped:
        raise RuntimeError(f"No finite measurements found for {op}")

    scales: list[float] = []
    means: list[float] = []
    p05s: list[float] = []
    p95s: list[float] = []
    calibrated_bounds: list[float] = []
    all_measured: list[float] = []
    all_calibrated: list[float] = []
    per_scale_rows: list[dict[str, str]] = []

    for scale in sorted(grouped):
        values = np.asarray([pair[0] for pair in grouped[scale]], dtype=float)
        calibrated = float(grouped[scale][0][1])
        raw = calibrated / kappa
        scales.append(float(scale))
        means.append(float(np.mean(values)))
        p05s.append(float(np.quantile(values, 0.05)))
        p95s.append(float(np.quantile(values, 0.95)))
        calibrated_bounds.append(calibrated)
        all_measured.extend(values.tolist())
        all_calibrated.extend([calibrated] * len(values))
        per_scale_rows.append(
            {
                "operation": op,
                "scale_bits": str(scale),
                "trials": str(len(values)),
                "measured_mean_max": f"{np.mean(values):.12g}",
                "measured_p05_max": f"{np.quantile(values, 0.05):.12g}",
                "measured_p95_max": f"{np.quantile(values, 0.95):.12g}",
                "uncalibrated_bound": f"{raw:.12g}",
                "calibrated_bound": f"{calibrated:.12g}",
                "uncalibrated_coverage_percent": f"{np.mean(values <= raw) * 100.0:.9f}",
                "calibrated_coverage_percent": f"{np.mean(values <= calibrated) * 100.0:.9f}",
            }
        )

    scales_array = np.asarray(scales)
    means_array = np.asarray(means)
    calibrated_array = np.asarray(calibrated_bounds)
    raw_array = calibrated_array / kappa
    all_measured_array = np.asarray(all_measured)
    all_calibrated_array = np.asarray(all_calibrated)

    return {
        "scales": scales_array,
        "means": means_array,
        "p05": np.asarray(p05s),
        "p95": np.asarray(p95s),
        "raw": raw_array,
        "calibrated": calibrated_array,
        "trials": len(all_measured),
        "raw_coverage": float(np.mean(all_measured_array <= all_calibrated_array / kappa) * 100.0),
        "calibrated_coverage": float(np.mean(all_measured_array <= all_calibrated_array) * 100.0),
        "raw_gap": float(np.mean(np.abs(raw_array - means_array) / means_array) * 100.0),
        "calibrated_gap": float(
            np.mean(np.abs(calibrated_array - means_array) / means_array) * 100.0
        ),
        "max_ratio": float(np.max(all_measured_array / all_calibrated_array)),
        "per_scale_rows": per_scale_rows,
    }


def style_axis(axis: plt.Axes) -> None:
    axis.set_yscale("log")
    axis.set_xlim(19.0, 51.0)
    axis.set_xticks([20, 25, 30, 35, 40, 45, 50])
    axis.tick_params(axis="both", labelsize=6.4, width=0.62, length=2.2, pad=1.5)
    for label in [*axis.get_xticklabels(), *axis.get_yticklabels()]:
        label.set_fontweight("semibold")
    axis.yaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    axis.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(2.0, 5.0), numticks=14))
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.grid(True, which="major", color=GRID, linewidth=0.32, alpha=0.18, zorder=0)
    axis.grid(False, which="minor")
    for spine in axis.spines.values():
        spine.set_color(SPINE)
        spine.set_linewidth(0.72)


def main() -> None:
    args = parse_args()
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    configure_fonts()
    rows = read_rows(args.detailed_csv)

    configs = [
        {
            "op": "encode_only",
            "measured": "max_abs_total",
            "kappa": math.sqrt(2.0),
            "title": r"(a) Encoding ($\kappa_B=\sqrt{2}$)",
        },
        {
            "op": "fresh",
            "measured": "max_abs_total",
            "kappa": 0.064 * 1.30,
            "title": r"(b) Fresh ciphertext ($\kappa_B=0.0832$)",
        },
        {
            "op": "rescale_extra",
            "measured": "max_abs_extra",
            "kappa": 1.30,
            "title": r"(c) Rescale-added ($\kappa_B=1.30$)",
        },
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.40))
    fig.subplots_adjust(left=0.075, right=0.993, top=0.790, bottom=0.225, wspace=0.265)
    metric_rows: list[dict[str, str]] = []
    per_scale_rows: list[dict[str, str]] = []

    for axis, config in zip(axes, configs):
        series = collect_series(
            rows,
            str(config["op"]),
            str(config["measured"]),
            float(config["kappa"]),
        )
        scales = np.asarray(series["scales"])
        means = np.asarray(series["means"])
        p05 = np.asarray(series["p05"])
        p95 = np.asarray(series["p95"])
        raw = np.asarray(series["raw"])
        calibrated = np.asarray(series["calibrated"])

        axis.errorbar(
            scales,
            means,
            yerr=np.vstack([means - p05, p95 - means]),
            fmt="o",
            markersize=3.15,
            markerfacecolor="white",
            markeredgecolor=MEASURED,
            markeredgewidth=0.80,
            ecolor=WHISKER,
            elinewidth=0.70,
            capsize=1.8,
            capthick=0.65,
            zorder=4,
        )
        axis.plot(
            scales,
            raw,
            color=ANALYTIC,
            linewidth=1.02,
            linestyle=(0, (3.5, 2.0)),
            dash_capstyle="round",
            zorder=2,
        )
        axis.plot(
            scales,
            calibrated,
            color=CALIBRATED,
            linewidth=1.20,
            solid_capstyle="round",
            zorder=3,
        )

        all_values = np.concatenate([p05, p95, raw, calibrated])
        axis.set_ylim(all_values.min() / 2.0, all_values.max() * 2.1)
        style_axis(axis)
        axis.set_title(str(config["title"]), fontsize=7.4, fontweight="bold", pad=2.4)
        axis.set_xlabel(
            r"Scale bits, $\log_2 \Delta$",
            fontsize=6.7,
            fontweight="semibold",
            labelpad=2.0,
        )
        axis.text(
            0.97,
            0.95,
            "Trial coverage\n"
            + f"{float(series['raw_coverage']):.1f}% "
            + r"$\rightarrow$"
            + f" {float(series['calibrated_coverage']):.1f}%",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=5.45,
            color="#383838",
            linespacing=1.05,
        )

        metric_rows.append(
            {
                "operation": str(config["op"]),
                "bound_kappa": f"{float(config['kappa']):.12g}",
                "trials": str(int(series["trials"])),
                "mean_relative_gap_raw_percent": f"{float(series['raw_gap']):.9f}",
                "mean_relative_gap_calibrated_percent": f"{float(series['calibrated_gap']):.9f}",
                "trial_coverage_raw_percent": f"{float(series['raw_coverage']):.9f}",
                "trial_coverage_calibrated_percent": f"{float(series['calibrated_coverage']):.9f}",
                "worst_measured_over_calibrated_bound": f"{float(series['max_ratio']):.9f}",
            }
        )
        per_scale_rows.extend(series["per_scale_rows"])

    axes[0].set_ylabel(
        "Maximum error magnitude",
        fontsize=6.9,
        fontweight="semibold",
        labelpad=2.5,
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            color=WHISKER,
            marker="o",
            markersize=3.5,
            markerfacecolor="white",
            markeredgecolor=MEASURED,
            markeredgewidth=0.82,
            linewidth=0.70,
            label="Measured max (mean, 5--95%)",
        ),
        Line2D(
            [0],
            [0],
            color=ANALYTIC,
            linewidth=1.02,
            linestyle=(0, (3.5, 2.0)),
            label="Uncalibrated theory",
        ),
        Line2D(
            [0],
            [0],
            color=CALIBRATED,
            linewidth=1.20,
            label="Calibrated max model",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 0.985),
        ncol=3,
        frameon=False,
        fontsize=6.7,
        handlelength=2.25,
        handletextpad=0.45,
        columnspacing=1.25,
    )

    fig.savefig(
        args.output_stem.with_suffix(".png"),
        dpi=600,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.015,
    )
    fig.savefig(
        args.output_stem.with_suffix(".pdf"),
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.015,
    )
    plt.close(fig)

    metrics_path = args.output_stem.with_name(args.output_stem.name + "_metrics").with_suffix(".csv")
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)

    per_scale_path = args.output_stem.with_name(
        args.output_stem.name + "_per_scale"
    ).with_suffix(".csv")
    with per_scale_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_scale_rows[0]))
        writer.writeheader()
        writer.writerows(per_scale_rows)


if __name__ == "__main__":
    main()
