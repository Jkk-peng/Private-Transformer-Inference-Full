#!/usr/bin/env python3
"""Plot CKKS analytic-noise calibration against SEAL measurements."""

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


MEASURED = "#252525"
ANALYTIC = "#b64a45"
CALIBRATED = "#286ca6"
GRID = "#777777"
SPINE = "#3b3b3b"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-csv", type=Path, required=True)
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


def series_for(
    rows: list[dict[str, str]], op: str, measured_column: str, alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    selected = sorted(
        (row for row in rows if row["op"] == op),
        key=lambda row: float(row["scale_bits"]),
    )
    if not selected:
        raise RuntimeError(f"No rows found for {op}")
    scales = np.asarray([float(row["scale_bits"]) for row in selected])
    measured = np.asarray([float(row[measured_column]) for row in selected])
    calibrated = np.asarray([float(row["theory_std_real"]) for row in selected])
    analytic = calibrated / alpha
    return scales, measured, analytic, calibrated


def mean_relative_gap(reference: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction - reference) / reference) * 100.0)


def median_ratio(reference: np.ndarray, prediction: np.ndarray) -> float:
    return float(np.median(prediction / reference))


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
    rows = read_rows(args.summary_csv)

    configs = [
        {
            "op": "encode_only",
            "measured": "avg_rms_total",
            "alpha": math.sqrt(2.0),
            "title": r"(a) Encoding ($\alpha=\sqrt{2}$)",
        },
        {
            "op": "fresh",
            "measured": "avg_rms_total",
            "alpha": 0.064,
            "title": r"(b) Fresh ciphertext ($\alpha=0.064$)",
        },
        {
            "op": "rescale_extra",
            "measured": "avg_rms_extra",
            "alpha": 1.0,
            "title": r"(c) Rescale-added ($\alpha=1.00$)",
        },
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.40))
    fig.subplots_adjust(left=0.075, right=0.993, top=0.790, bottom=0.225, wspace=0.265)

    metric_rows: list[dict[str, str]] = []
    for axis, config in zip(axes, configs):
        scales, measured, analytic, calibrated = series_for(
            rows,
            str(config["op"]),
            str(config["measured"]),
            float(config["alpha"]),
        )

        axis.plot(
            scales,
            calibrated,
            color=CALIBRATED,
            linewidth=1.20,
            solid_capstyle="round",
            zorder=2,
        )
        axis.plot(
            scales,
            analytic,
            color=ANALYTIC,
            linewidth=1.02,
            linestyle=(0, (3.5, 2.0)),
            dash_capstyle="round",
            zorder=3,
        )
        axis.plot(
            scales,
            measured,
            linestyle="none",
            marker="o",
            markersize=3.25,
            markerfacecolor="white",
            markeredgecolor=MEASURED,
            markeredgewidth=0.82,
            zorder=4,
        )

        all_values = np.concatenate([measured, analytic, calibrated])
        axis.set_ylim(all_values.min() / 2.0, all_values.max() * 2.1)
        style_axis(axis)
        axis.set_title(
            str(config["title"]),
            fontsize=7.4,
            fontweight="bold",
            pad=2.4,
        )
        axis.set_xlabel(
            r"Scale bits, $\log_2 \Delta$",
            fontsize=6.7,
            fontweight="semibold",
            labelpad=2.0,
        )

        raw_gap = mean_relative_gap(measured, analytic)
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
            fontsize=5.45,
            color="#383838",
            linespacing=1.05,
        )

        metric_rows.append(
            {
                "operation": str(config["op"]),
                "calibration_alpha": f"{float(config['alpha']):.12g}",
                "mean_relative_gap_raw_percent": f"{raw_gap:.9f}",
                "mean_relative_gap_calibrated_percent": f"{calibrated_gap:.9f}",
                "median_theory_over_measured_raw": f"{median_ratio(measured, analytic):.9f}",
                "median_theory_over_measured_calibrated": f"{median_ratio(measured, calibrated):.9f}",
                "points": str(len(scales)),
            }
        )

    axes[0].set_ylabel(
        "RMS noise magnitude",
        fontsize=6.9,
        fontweight="semibold",
        labelpad=2.5,
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=MEASURED,
            linestyle="none",
            marker="o",
            markersize=3.5,
            markerfacecolor="white",
            markeredgewidth=0.82,
            label="Measured (SEAL)",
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
            label="Calibrated theory",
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


if __name__ == "__main__":
    main()
