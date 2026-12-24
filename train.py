from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate.data import TARGET, clean, daily_market_index, load
from freight_rate.metrics import regression_report
from freight_rate.model import RatePipeline, RpmBaseline

CV_FOLDS = [
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01"),
]

VARIANTS = {
    "rpm_baseline": lambda: RpmBaseline(),
    "gbm_core": lambda: RatePipeline(use_time=False, use_location=False, seeds=(7,), structures=("free",)),
    "gbm_core_time": lambda: RatePipeline(use_location=False, seeds=(7,), structures=("free",)),
    "gbm_full_free": lambda: RatePipeline(seeds=(7,), structures=("free",)),
    "gbm_full_blend": lambda: RatePipeline(seeds=(7,)),
}


def temporal_cv(train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for start, end in CV_FOLDS:
        fit_part = train[train["date"] < start].reset_index(drop=True)
        holdout = train[(train["date"] >= start) & (train["date"] < end)].reset_index(drop=True)
        for name, build in VARIANTS.items():
            model = build().fit(fit_part)
            report = regression_report(holdout[TARGET].to_numpy(), model.predict(holdout))
            rows.append({"model": name, "train_until": start, "holdout": f"{start}..{end}", **report})
            print(f"{name:15s} holdout {start}..{end}  MAE {report['mae']:7.2f}  MAPE {report['mape']:.4f}  clean MAPE {report['clean_mape']:.4f}")
    return pd.DataFrame(rows)


def december_frame(path: Path, market_by_day: pd.Series, quote_signal: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(path)
    features = frame.copy()
    features["date"] = pd.to_datetime(features["date"])
    features["market_index"] = features["date"].map(market_by_day)
    features["quote_signal"] = quote_signal
    return frame, features


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the freight rate model and write all prediction files.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="validation_predictions.csv")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)

    train = load(data_dir / "train_test.csv")
    validation = load(data_dir / "validation.csv")
    market_by_day = daily_market_index(train, validation)
    train = clean(train, market_by_day)
    validation = clean(validation, market_by_day)

    if not args.skip_cv:
        cv = temporal_cv(train)
        cv.to_csv(reports / "cv_results.csv", index=False)
        summary = cv.groupby("model")[["mae", "rmse", "mape", "median_ape", "clean_mape", "bias_pct"]].mean()
        print(summary.round(4).to_string())

    pipeline = RatePipeline().fit(train)
    print(f"Label outliers excluded from final training: {int(pipeline.outliers_.sum())} of {len(train)}")
    importance = pipeline.feature_importance()
    importance.to_csv(reports / "feature_importance.csv", header=["gain_share"])

    template = pd.read_csv(data_dir / "validation_predictions_template.csv")
    predicted = pd.Series(pipeline.predict(validation), index=validation["load_id"])
    template["predicted_rate"] = predicted.reindex(template["load_id"]).round(2).to_numpy()
    if template["predicted_rate"].isna().any():
        raise SystemExit("missing predictions for some load_id values")
    template.to_csv(args.output, index=False)
    print(f"Wrote {len(template)} predictions to {args.output}")

    december_path = data_dir / "december_chart_inputs.csv"
    raw, features = december_frame(december_path, market_by_day, float(validation["quote_signal"].median()))
    raw["predicted_rate"] = np.round(pipeline.predict(features), 2)
    raw.to_csv(december_path, index=False)
    print(f"Filled {len(raw)} December predictions in {december_path}")

    meta = {
        "train_rows": int(len(train)),
        "label_outliers_excluded": int(pipeline.outliers_.sum()),
        "negative_weights_fixed": int(train["weight_was_negative"].sum()),
        "missing_weight": int(train["weight_missing"].sum()),
        "missing_market_index_imputed": int(train["market_index_missing"].sum()),
        "validation_unseen_cities": sorted((set(validation["pickup"]) | set(validation["delivery"])) - (set(train["pickup"]) | set(train["delivery"]))),
        "features": pipeline.features,
    }
    (reports / "run_summary.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
