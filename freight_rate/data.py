from __future__ import annotations

from pathlib import Path

import pandas as pd

EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
TARGET = "posted_rate"


def load(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    stacked = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    return stacked.groupby("date")["market_index"].mean()


def clean(frame: pd.DataFrame, market_by_day: pd.Series) -> pd.DataFrame:
    out = frame.copy()
    out["weight_was_negative"] = (out["weight"] < 0).astype(int)
    out["weight"] = out["weight"].abs()
    out["weight_missing"] = out["weight"].isna().astype(int)
    out["market_index_missing"] = out["market_index"].isna().astype(int)
    out["market_index"] = out["market_index"].fillna(out["date"].map(market_by_day))
    return out

