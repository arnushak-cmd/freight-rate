from __future__ import annotations

import numpy as np

CORRUPTION_LOG_RATIO = 0.4


def regression_report(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    ape = np.abs(error) / actual
    clean = np.abs(np.log(actual / predicted)) < CORRUPTION_LOG_RATIO
    return {
        "n": int(len(actual)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape": float(np.mean(ape)),
        "median_ape": float(np.median(ape)),
        "bias_pct": float(np.median(predicted / actual) - 1),
        "clean_share": float(clean.mean()),
        "clean_mae": float(np.mean(np.abs(error[clean]))),
        "clean_mape": float(np.mean(ape[clean])),
    }
