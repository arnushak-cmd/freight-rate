from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from freight_rate.data import TARGET, clean, daily_market_index, load
from freight_rate.features import base_features
from freight_rate.geo import state_of
from freight_rate.model import RatePipeline

INK = "#0a0a0b"
MUTED = "#6c6c74"
ACCENT = "#FF3B2E"
LINE = "#ececec"
PALETTE = {"Dry Van": "#0a0a0b", "Reefer": "#6c6c74", "Flatbed": "#FF3B2E"}


def style(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#bdbdc2")
    axis.grid(axis="y", color=LINE, linewidth=0.8)
    axis.tick_params(colors=MUTED, labelsize=9)


def quarter_end_chart(residual: pd.DataFrame, output: Path) -> None:
    frame = residual.copy()
    frame["quarter"] = frame["date"].dt.quarter
    frame["days_to_quarter_end"] = (frame["date"].dt.to_period("Q").dt.end_time.dt.normalize() - frame["date"]).dt.days
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.8), dpi=170)
    weekly = frame.groupby(frame["date"].dt.to_period("W").dt.start_time)["residual"].mean()
    axes[0].plot(weekly.index, weekly.values * 100, color=INK, linewidth=2)
    for quarter_start in pd.to_datetime(["2025-04-01", "2025-07-01", "2025-10-01"]):
        axes[0].axvline(quarter_start, color=ACCENT, linewidth=1, linestyle="--")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0].set_title("Weekly mean residual of a model without date features, %", loc="left", fontsize=10, color=INK)
    style(axes[0])
    closing = frame[(frame["quarter"] < 4) & (frame["days_to_quarter_end"] <= 45)]
    for equipment, color in PALETTE.items():
        part = closing[closing["equipment"] == equipment]
        curve = part.groupby(pd.cut(part["days_to_quarter_end"], np.arange(-1, 46, 5)), observed=True)["residual"].mean()
        axes[1].plot(np.arange(2, 46, 5)[: len(curve)], curve.values * 100, color=color, linewidth=2, marker="o", markersize=3, label=equipment)
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Days to quarter end", color=MUTED, fontsize=9)
    axes[1].set_title("Quarter-end ramp by equipment (Q1-Q3), %", loc="left", fontsize=10, color=INK)
    axes[1].legend(frameon=False, fontsize=8)
    style(axes[1])
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def city_chart(residual: pd.DataFrame, output: Path) -> None:
    effect = residual.groupby("pickup")["residual"].mean().sort_values()
    figure, axis = plt.subplots(figsize=(11, 3.6), dpi=170)
    colors = [ACCENT if state_of(c) in {"TX", "OK", "LA", "AR"} else (INK if state_of(c) in {"NY", "PA", "MI", "OH", "CT", "MA", "RI", "MD", "DC"} else "#a9a9b0") for c in effect.index]
    axis.bar(range(len(effect)), effect.values * 100, color=colors)
    axis.set_xticks(range(len(effect)))
    axis.set_xticklabels(effect.index, rotation=90, fontsize=6.5, color=MUTED)
    axis.set_title("Pickup city effect on the rate after distance, equipment, weight and market, %  (red: TX/OK/LA/AR, black: Northeast, MI, OH)", loc="left", fontsize=10, color=INK)
    style(axis)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def outlier_chart(residual: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(11, 3.2), dpi=170)
    ratio = np.exp(residual["residual"])
    axis.hist(np.log10(ratio), bins=200, color=INK)
    axis.set_yscale("log")
    for threshold in (np.exp(-0.35), np.exp(0.35)):
        axis.axvline(np.log10(threshold), color=ACCENT, linestyle="--", linewidth=1)
    axis.set_xticks(np.log10([0.2, 0.33, 0.5, 0.7, 1, 1.4, 2, 3, 5]))
    axis.set_xticklabels(["0.2x", "0.33x", "0.5x", "0.7x", "1x", "1.4x", "2x", "3x", "5x"])
    axis.set_title("Posted rate / model expectation (log scale, out-of-fold). Dashed: exclusion threshold", loc="left", fontsize=10, color=INK)
    style(axis)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def cv_chart(cv: pd.DataFrame, output: Path) -> None:
    order = ["rpm_baseline", "gbm_core", "gbm_core_time", "gbm_full_free", "gbm_full_blend"]
    table = cv.pivot_table(index="model", columns="holdout", values="clean_mape").reindex(order) * 100
    figure, axis = plt.subplots(figsize=(11, 3.2), dpi=170)
    width = 0.38
    for i, (holdout, color) in enumerate(zip(table.columns, [MUTED, INK])):
        axis.bar(np.arange(len(order)) + (i - 0.5) * width, table[holdout].values, width, color=color, label=holdout)
    axis.set_xticks(range(len(order)))
    axis.set_xticklabels(order, fontsize=9, color=MUTED)
    axis.set_title("Temporal CV: MAPE on non-corrupted labels, %", loc="left", fontsize=10, color=INK)
    axis.legend(frameon=False, fontsize=8)
    style(axis)
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory figures for the report.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()
    figures = Path(args.reports_dir) / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    train = load(Path(args.data_dir) / "train_test.csv")
    validation = load(Path(args.data_dir) / "validation.csv")
    train = clean(train, daily_market_index(train, validation))

    pipeline = RatePipeline(use_time=False, use_location=False, seeds=(7,), structures=("free",))
    log_target = np.log(train[TARGET].to_numpy())
    residual_all = pipeline._oof_base_residual(base_features(train).reset_index(drop=True), log_target)
    frame = train.assign(residual=residual_all)
    outlier_chart(frame, figures / "label_outliers.png")
    kept = frame[np.abs(frame["residual"]) < 0.35]
    quarter_end_chart(kept, figures / "quarter_end_ramp.png")
    city_chart(kept, figures / "city_effects.png")
    cv_path = Path(args.reports_dir) / "cv_results.csv"
    if cv_path.is_file():
        cv_chart(pd.read_csv(cv_path), figures / "cv_results.png")
    print(f"Figures written to {figures}")


if __name__ == "__main__":
    main()
