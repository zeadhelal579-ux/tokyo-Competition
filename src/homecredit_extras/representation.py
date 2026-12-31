# Fit robust numerical representations for anomaly detection on training rows only.
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler


def cleaned_numeric(raw: pd.DataFrame) -> pd.DataFrame:
    frame = raw.select_dtypes(include="number").drop(columns=["SK_ID_CURR", "TARGET", "FLAG_MOBIL"], errors="ignore").copy()
    employed = frame.DAYS_EMPLOYED
    frame["EMPLOYMENT_SENTINEL"] = (employed == 365243).astype(float)
    frame["DAYS_EMPLOYED"] = employed.mask(employed == 365243)
    for name in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE", "OWN_CAR_AGE"):
        frame[name] = np.log1p(frame[name].clip(lower=0))
    for name in frame:
        if name.startswith("AMT_REQ_CREDIT_BUREAU_"):
            frame[name] = np.log1p(frame[name].clip(lower=0))
    return frame.replace([np.inf, -np.inf], np.nan)


class DistanceRepresentation:
    def __init__(self) -> None:
        self.columns: list[str] = []
        self.indicators: list[str] = []
        self.lower = pd.Series(dtype=float)
        self.upper = pd.Series(dtype=float)
        self.pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), RobustScaler())

    def fit(self, raw: pd.DataFrame) -> DistanceRepresentation:
        frame = cleaned_numeric(raw)
        self.columns = [name for name in frame if frame[name].nunique() > 1]
        frame = frame[self.columns]
        self.lower, self.upper = frame.quantile(.005), frame.quantile(.995)
        seen_masks = set()
        for name in self.columns:
            missing = frame[name].isna().to_numpy()
            key = missing.tobytes()
            if missing.any() and not missing.all() and key not in seen_masks:
                self.indicators.append(name)
                seen_masks.add(key)
        self.pipeline.fit(frame.clip(self.lower, self.upper, axis=1))
        return self

    def transform(self, raw: pd.DataFrame) -> np.ndarray:
        frame = cleaned_numeric(raw)[self.columns]
        continuous = self.pipeline.transform(frame.clip(self.lower, self.upper, axis=1))
        # Binary missingness stays unscaled so rare indicators cannot dominate distance.
        result = np.column_stack([np.clip(continuous, -10, 10), frame[self.indicators].isna().to_numpy(float)])
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite anomaly representation")
        return result.astype(np.float32)
