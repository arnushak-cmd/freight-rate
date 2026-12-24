from __future__ import annotations

import numpy as np
import pandas as pd

from .data import EQUIPMENT_CODES
from .geo import division_of, state_of

CORE_FEATURES = ["log_distance", "equipment_code", "weight", "market_index", "quote_signal"]
TIME_FEATURES = ["quarter", "days_to_quarter_end"]
LOCATION_FEATURES = ["te_pickup", "te_delivery", "te_lane"]


def base_features(frame: pd.DataFrame) -> pd.DataFrame:
    dates = frame["date"]
    quarter_end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
    return pd.DataFrame(
        {
            "log_distance": np.log(frame["distance"].astype(float)),
            "equipment_code": frame["equipment"].map(EQUIPMENT_CODES).astype(float),
            "weight": frame["weight"].astype(float),
            "market_index": frame["market_index"].astype(float),
            "quote_signal": frame["quote_signal"].astype(float),
            "quarter": dates.dt.quarter.astype(float),
            "days_to_quarter_end": (quarter_end - dates).dt.days.astype(float),
        },
        index=frame.index,
    )


def location_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "pickup": frame["pickup"],
            "delivery": frame["delivery"],
            "pickup_state": frame["pickup"].map(state_of),
            "delivery_state": frame["delivery"].map(state_of),
            "pickup_division": frame["pickup"].map(division_of),
            "delivery_division": frame["delivery"].map(division_of),
            "lane": frame["pickup"] + "|" + frame["delivery"],
        },
        index=frame.index,
    )


class LocationEncoder:
    def __init__(self, city_prior: float = 30.0, state_prior: float = 60.0, division_prior: float = 100.0, lane_prior: float = 25.0):
        self.city_prior = city_prior
        self.state_prior = state_prior
        self.division_prior = division_prior
        self.lane_prior = lane_prior

    @staticmethod
    def _shrunk(keys: pd.Series, values: np.ndarray, prior: float, parent: pd.Series) -> pd.Series:
        stats = pd.DataFrame({"k": keys.values, "v": values}).groupby("k")["v"].agg(["sum", "count"])
        parent_by_key = pd.DataFrame({"k": keys.values, "p": parent.values}).groupby("k")["p"].first()
        return (stats["sum"] + prior * parent_by_key) / (stats["count"] + prior)

    def _role_tables(self, keys: pd.DataFrame, residual: np.ndarray, role: str) -> dict:
        division_stats = pd.DataFrame({"k": keys[f"{role}_division"].values, "v": residual}).groupby("k")["v"].agg(["sum", "count"])
        division = division_stats["sum"] / (division_stats["count"] + self.division_prior)
        state = self._shrunk(keys[f"{role}_state"], residual, self.state_prior, keys[f"{role}_division"].map(division).fillna(0.0))
        city = self._shrunk(keys[role], residual, self.city_prior, keys[f"{role}_state"].map(state).fillna(0.0))
        return {"division": division, "state": state, "city": city}

    def fit(self, keys: pd.DataFrame, residual: np.ndarray) -> "LocationEncoder":
        self.tables_ = {role: self._role_tables(keys, residual, role) for role in ("pickup", "delivery")}
        role_sum = self._role_values(keys, "pickup") + self._role_values(keys, "delivery")
        lane_stats = pd.DataFrame({"k": keys["lane"].values, "v": residual - role_sum}).groupby("k")["v"].agg(["sum", "count"])
        self.lane_ = lane_stats["sum"] / (lane_stats["count"] + self.lane_prior)
        return self

    def _role_values(self, keys: pd.DataFrame, role: str) -> np.ndarray:
        tables = self.tables_[role]
        division = keys[f"{role}_division"].map(tables["division"]).fillna(0.0)
        state = keys[f"{role}_state"].map(tables["state"])
        state = state.fillna(division)
        city = keys[role].map(tables["city"])
        return city.fillna(state).to_numpy(dtype=float)

    def transform(self, keys: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "te_pickup": self._role_values(keys, "pickup"),
                "te_delivery": self._role_values(keys, "delivery"),
                "te_lane": keys["lane"].map(self.lane_).fillna(0.0).to_numpy(dtype=float),
            },
            index=keys.index,
        )
