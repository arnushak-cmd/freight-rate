from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import TARGET
from .features import CORE_FEATURES, LOCATION_FEATURES, TIME_FEATURES, LocationEncoder, base_features, location_keys

DEFAULT_GBM = dict(
    objective="l1",
    n_estimators=2500,
    learning_rate=0.02,
    num_leaves=15,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=1.0,
    reg_lambda=1.0,
    verbose=-1,
)


def kfold_indices(n: int, k: int, seed: int) -> list[np.ndarray]:
    order = np.random.default_rng(seed).permutation(n)
    return np.array_split(order, k)


@dataclass
class RatePipeline:
    use_time: bool = True
    use_location: bool = True
    gbm_params: dict = field(default_factory=lambda: dict(DEFAULT_GBM))
    base_estimators: int = 800
    folds: int = 5
    residual_clip: float = 0.25
    outlier_threshold: float = 0.35
    drop_outliers: bool = True
    seeds: tuple = (7, 11, 23)
    structures: tuple = ("free", "seasonal")

    @property
    def features(self) -> list[str]:
        cols = list(CORE_FEATURES)
        if self.use_time:
            cols += TIME_FEATURES
        if self.use_location:
            cols += LOCATION_FEATURES
        return cols

    def _base_columns(self) -> list[str]:
        return CORE_FEATURES + (TIME_FEATURES if self.use_time else [])

    def _gbm(self, seed: int, **overrides) -> lgb.LGBMRegressor:
        return lgb.LGBMRegressor(**{**self.gbm_params, "random_state": seed, **overrides})

    def _oof_base_residual(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        cols = self._base_columns()
        oof = np.zeros(len(y))
        for idx in kfold_indices(len(y), self.folds, self.seeds[0]):
            mask = np.ones(len(y), dtype=bool)
            mask[idx] = False
            model = self._gbm(self.seeds[0], objective="l1", n_estimators=self.base_estimators)
            model.fit(X.iloc[mask][cols], y[mask])
            oof[idx] = model.predict(X.iloc[idx][cols])
        return y - oof

    def fit(self, frame: pd.DataFrame) -> "RatePipeline":
        X = base_features(frame).reset_index(drop=True)
        y = np.log(frame[TARGET].to_numpy(dtype=float))
        residual = self._oof_base_residual(X, y)
        self.outliers_ = np.abs(residual) > self.outlier_threshold
        keep = ~self.outliers_ if self.drop_outliers else np.ones(len(y), dtype=bool)
        if self.use_location:
            keys = location_keys(frame).reset_index(drop=True)
            target = np.clip(residual, -self.residual_clip, self.residual_clip)
            oof_location = pd.DataFrame(index=X.index, columns=LOCATION_FEATURES, dtype=float)
            for idx in kfold_indices(len(y), self.folds, self.seeds[0] + 1):
                mask = keep.copy()
                mask[idx] = False
                encoder = LocationEncoder().fit(keys[mask], target[mask])
                oof_location.iloc[idx] = encoder.transform(keys.iloc[idx]).to_numpy()
            X = pd.concat([X, oof_location], axis=1)
            self.encoder_ = LocationEncoder().fit(keys[keep], target[keep])
        self.models_ = [
            self._gbm(seed, **self._structure_params(structure)).fit(X.loc[keep, self.features], y[keep])
            for structure in self.structures
            for seed in self.seeds
        ]
        return self

    def _structure_params(self, structure: str) -> dict:
        if structure == "free" or not self.use_time:
            return {}
        groups = [
            [c for c in self.features if c != "days_to_quarter_end"],
            ["days_to_quarter_end", "equipment_code", "log_distance"],
        ]
        return {"interaction_constraints": [[self.features.index(c) for c in g] for g in groups]}

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = base_features(frame)
        if self.use_location:
            X = pd.concat([X, self.encoder_.transform(location_keys(frame))], axis=1)
        return X[self.features]

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        X = self.transform(frame)
        return np.exp(np.mean([m.predict(X) for m in self.models_], axis=0))

    def feature_importance(self) -> pd.Series:
        gains = np.mean([m.booster_.feature_importance("gain") for m in self.models_], axis=0)
        return pd.Series(gains / gains.sum(), index=self.features).sort_values(ascending=False)


class RpmBaseline:
    def fit(self, frame: pd.DataFrame) -> "RpmBaseline":
        rpm = frame[TARGET] / frame["distance"]
        self.bins_ = np.quantile(frame["distance"], np.linspace(0, 1, 11))
        self.bins_[0], self.bins_[-1] = -np.inf, np.inf
        groups = pd.DataFrame({"eq": frame["equipment"], "b": pd.cut(frame["distance"], self.bins_, labels=False), "rpm": rpm})
        self.table_ = groups.groupby(["eq", "b"])["rpm"].median()
        self.fallback_ = float(rpm.median())
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([frame["equipment"], pd.cut(frame["distance"], self.bins_, labels=False)])
        rpm = self.table_.reindex(idx).fillna(self.fallback_).to_numpy()
        return rpm * frame["distance"].to_numpy()
