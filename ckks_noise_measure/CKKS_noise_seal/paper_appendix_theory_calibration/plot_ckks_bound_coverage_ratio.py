#!/usr/bin/env python3
"""Plot normalized CKKS maximum-error coverage against modeled bounds."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_ckks_bound_calibration_appendix import collect_series, configure_fonts, read_rows


RAW = "#b64a45"
CALIBRATED = "#286ca6"
GRID = "#777777"
SPINE = "#3b3b3b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--detailed-csv", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_stem.parent.mkdir(parents=True, exist_ok=True)
    configure_fonts()
    rows = read_rows(args.detailed_csv)
    configs = [
        ("encode_only", "max_abs_total", math.sqrt(2.0), r"(a) Encoding ($\kappa_B=\sqrt{2}$)"),
        ("fresh", "max_abs_total", 0.064 * 1.30, r"(b) Fresh ciphertext ($\kappa_B=0.0832$)"),
        ("rescale_extra", "max_abs_extra", 1.30, r"(c) Rescale-added ($\kappa_B=1.30$)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.40), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.993, top=0.790, bottom=0.225, wspace=0.115)

    for axis, (op, column, kappa, title) in zip(axes, configs):
        series = collect_series(rows, op, column, kappa)
        scales = np.asarray(series["scales"])
        means = np.asarray(series["means"])
        p05 = np.asarray(series["p05"])
        p95 = np.asarray(series["p95"])
        raw = np.asarray(series["raw"])
        calibrated = np.asarray(series["calibrated"])

        raw_mean = means / raw
        raw_p05 = p05 / raw
        raw_p95 = p95 / raw
        cal_mean = means / calibrated
        cal_p05 = p05 / calibrated
        cal_p95 = p95 / calibrated

        axis.fill_between(scales, raw_p05, raw_p95, color=RAW, alpha=0.08, linewidth=0)
        axis.plot(
            scales,
            raw_mean,
            color=RAW,
            linewidth=1.02,
            linestyle=(0, (3.5, 2.0)),
            marker="s",
            markersize=2.5,
            markerfacecolor="white",
            markeredgewidth=0.65,
            zorder=3,
        )
        axis.fill_between(
            scales, cal_p05, cal_p95, color=CALIBRATED, alpha=0.10, linewidth=0
        )
        axis.plot(
            scales,
            cal_mean,
            color=CALIBRATED,
            linewidth=1.20,
            marker="o",
            markersize=2.7,
            markerfacecolor="white",
            markeredgewidth=0.68,
            zorder=4,
        )
        axis.axhline(1.0, color="#4a4a4a", linewidth=0.82, linestyle=(0, (2.5, 1.8)))
        axis.text(50.4, 1.025, "bound", ha="right", va="bottom", fontsize=5.4, color="#444444")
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

        axis.set_xlim(19.0, 51.0)
        axis.set_ylim(0.0, 1.85)
        axis.set_xticks([20, 25, 30, 35, 40, 45, 50])
        axis.set_yticks([0.0, 0.5, 1.0, 1.5])
        axis.tick_params(axis="both", labelsize=6.4, width=0.62, length=2.2, pad=1.5)
        for label in [*axis.get_xticklabels(), *axis.get_yticklabels()]:
            label.set_fontweight("semibold")
        axis.grid(True, axis="y", color=GRID, linewidth=0.32, alpha=0.18, zorder=0)
        axis.grid(False, axis="x")
        for spine in axis.spines.values():
            spine.set_color(SPINE)
            spine.set_linewidth(0.72)
        axis.set_title(title, fontsize=7.4, fontweight="bold", pad=2.4)
        axis.set_xlabel(
            r"Scale bits, $\log_2 \Delta$",
            fontsize=6.7,
            fontweight="semibold",
            labelpad=2.0,
        )

    axes[0].set_ylabel(
        "Measured maximum / modeled bound",
        fontsize=6.9,
        fontweight="semibold",
        labelpad=2.5,
    )
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                color=RAW,
                linewidth=1.02,
                linestyle=(0, (3.5, 2.0)),
                marker="s",
                markersize=2.8,
                markerfacecolor="white",
                label="Uncalibrated model",
            ),
            Line2D(
                [0],
                [0],
                color=CALIBRATED,
                linewidth=1.20,
                marker="o",
                markersize=3.0,
                markerfacecolor="white",
                label="Calibrated max model",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.53, 0.985),
        ncol=2,
        frameon=False,
        fontsize=6.7,
        handlelength=2.25,
        handletextpad=0.45,
        columnspacing=1.35,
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
