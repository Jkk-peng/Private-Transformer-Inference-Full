#!/usr/bin/env python3
"""Create the double-column CE-bound and CLT-distribution calibration figure."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

from plot_ckks_bound_calibration_appendix import collect_series, configure_fonts, read_rows
from plot_ckks_theory_calibration_appendix import series_for


MEASURED = "#252525"
ANALYTIC = "#b64a45"
CALIBRATED = "#286ca6"
WHISKER = "#777777"
GRID = "#777777"
SPINE = "#3b3b3b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detailed-csv", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    return parser.parse_args()


def mean_relative_gap(reference: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction - reference) / reference) * 100.0)


def format_percent(value: float) -> str:
    if value >= 100.0:
        return f"{value:.0f}%"
    if value >= 1.0:
        return f"{value:.1f}%"
    return f"{value:.2f}%"


def style_axis(axis: plt.Axes) -> None:
    axis.set_yscale("log")
    axis.set_xlim(19.0, 51.0)
    axis.set_xticks([20, 25, 30, 35, 40, 45, 50])
    axis.tick_params(axis="both", labelsize=6.25, width=0.62, length=2.1, pad=1.35)
    for label in [*axis.get_xticklabels(), *axis.get_yticklabels()]:
        label.set_fontweight("semibold")
    axis.yaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    axis.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(2.0, 5.0), numticks=14))
    axis.yaxis.set_minor_formatter(NullFormatter())
    axis.grid(True, which="major", color=GRID, linewidth=0.30, alpha=0.18, zorder=0)
    axis.grid(False, which="minor")
    for spine in axis.spines.values():
        spine.set_color(SPINE)
        spine.set_linewidth(0.72)


def main() -> None:
    args = parse_args()
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    configure_fonts()
    detailed_rows = read_rows(args.detailed_csv)
    with args.summary_csv.open(newline="", encoding="utf-8") as stream:
        summary_rows = list(csv.DictReader(stream))

    columns = ["Encoding", "Fresh ciphertext", "Rescale-added"]
    ce_configs = [
        ("encode_only", "max_abs_total", math.sqrt(2.0), r"$\kappa_B=\sqrt{2}$"),
        ("fresh", "max_abs_total", 0.064 * 1.30, r"$\kappa_B=0.0832$"),
        ("rescale_extra", "max_abs_extra", 1.30, r"$\kappa_B=1.30$"),
    ]
    clt_configs = [
        ("encode_only", "avg_rms_total", math.sqrt(2.0), r"$\kappa_\sigma=\sqrt{2}$"),
        ("fresh", "avg_rms_total", 0.064, r"$\kappa_\sigma=0.064$"),
        ("rescale_extra", "avg_rms_extra", 1.0, r"$\kappa_\sigma=1.00$"),
    ]

    fig = plt.figure(figsize=(7.0, 4.95))
    grid = fig.add_gridspec(
        4,
        3,
        height_ratios=[1.0, 0.16, 1.0, 0.12],
        left=0.075,
        right=0.993,
        top=0.910,
        bottom=0.025,
        wspace=0.265,
        hspace=0.20,
    )
    ce_axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
    ce_caption = fig.add_subplot(grid[1, :])
    clt_axes = [fig.add_subplot(grid[2, index]) for index in range(3)]
    clt_caption = fig.add_subplot(grid[3, :])
    ce_caption.axis("off")
    clt_caption.axis("off")
    ce_caption.text(
        0.5,
        0.28,
        "(a) CE error bound calibration.",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="semibold",
    )
    clt_caption.text(
        0.5,
        0.50,
        "(b) CLT error distribution calibration.",
        ha="center",
        va="center",
        fontsize=7.9,
        fontweight="semibold",
    )

    for axis, title, config in zip(ce_axes, columns, ce_configs):
        op, measured_column, kappa, kappa_label = config
        series = collect_series(detailed_rows, op, measured_column, kappa)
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
            markersize=3.0,
            markerfacecolor="white",
            markeredgecolor=MEASURED,
            markeredgewidth=0.78,
            ecolor=WHISKER,
            elinewidth=0.66,
            capsize=1.7,
            capthick=0.62,
            zorder=4,
        )
        axis.plot(scales, raw, color=ANALYTIC, linewidth=0.98, linestyle=(0, (3.5, 2.0)))
        axis.plot(scales, calibrated, color=CALIBRATED, linewidth=1.16)
        all_values = np.concatenate([p05, p95, raw, calibrated])
        axis.set_ylim(all_values.min() / 2.0, all_values.max() * 2.1)
        style_axis(axis)
        axis.set_title(f"{title} ({kappa_label})", fontsize=7.2, fontweight="bold", pad=2.2)
        axis.set_xlabel(
            r"Scale bits, $\log_2 \Delta$",
            fontsize=6.5,
            fontweight="semibold",
            labelpad=1.8,
        )
        fit_ratio = float(np.mean(calibrated / means))
        axis.text(
            0.97,
            0.95,
            "Mean calibrated / SEAL\n"
            + f"{fit_ratio:.2f}"
            + r"$\times$",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=5.25,
            color="#383838",
            linespacing=1.04,
        )

    for axis, title, config in zip(clt_axes, columns, clt_configs):
        op, measured_column, kappa, kappa_label = config
        scales, measured, raw, calibrated = series_for(
            summary_rows, op, measured_column, kappa
        )
        axis.plot(scales, raw, color=ANALYTIC, linewidth=0.98, linestyle=(0, (3.5, 2.0)))
        axis.plot(scales, calibrated, color=CALIBRATED, linewidth=1.16)
        axis.plot(
            scales,
            measured,
            linestyle="none",
            marker="o",
            markersize=3.0,
            markerfacecolor="white",
            markeredgecolor=MEASURED,
            markeredgewidth=0.78,
            zorder=4,
        )
        all_values = np.concatenate([measured, raw, calibrated])
        axis.set_ylim(all_values.min() / 2.0, all_values.max() * 2.1)
        style_axis(axis)
        axis.set_title(f"{title} ({kappa_label})", fontsize=7.2, fontweight="bold", pad=2.2)
        axis.set_xlabel(
            r"Scale bits, $\log_2 \Delta$",
            fontsize=6.5,
            fontweight="semibold",
            labelpad=1.8,
        )
        raw_gap = mean_relative_gap(measured, raw)
        calibrated_gap = mean_relative_gap(measured, calibrated)
        axis.text(
            0.97,
            0.95,
            "Mean relative gap\n"
            + f"{format_percent(raw_gap)} "
            + r"$\rightarrow$"
            + f" {format_percent(calibrated_gap)}",
            transform=axis.transAxes,
            ha="right",
            va="top",
            fontsize=5.25,
            color="#383838",
            linespacing=1.04,
        )

    ce_axes[0].set_ylabel(
        "Maximum error magnitude",
        fontsize=6.7,
        fontweight="semibold",
        labelpad=2.3,
    )
    clt_axes[0].set_ylabel(
        "RMS noise magnitude",
        fontsize=6.7,
        fontweight="semibold",
        labelpad=2.3,
    )

    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=MEASURED,
                linestyle="none",
                marker="o",
                markersize=3.4,
                markerfacecolor="white",
                markeredgewidth=0.80,
                label="Measured (SEAL)",
            ),
            Line2D(
                [0],
                [0],
                color=ANALYTIC,
                linewidth=0.98,
                linestyle=(0, (3.5, 2.0)),
                label="Uncalibrated theory",
            ),
            Line2D(
                [0],
                [0],
                color=CALIBRATED,
                linewidth=1.16,
                label="Calibrated model",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.992),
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


if __name__ == "__main__":
    main()
