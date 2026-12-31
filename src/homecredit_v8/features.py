# Reproduce context/age features with persisted, training-only statistics.
from __future__ import annotations

import numpy as np
import pandas as pd

MISSING = "__MISSING__"
GROUPS = {
    "INCOME": ["NAME_INCOME_TYPE"],
    "EDUCATION": ["NAME_EDUCATION_TYPE"],
    "OCCUPATION": ["OCCUPATION_TYPE"],
    "ORGANIZATION": ["ORGANIZATION_TYPE"],
    "OCCUPATION_ORG": ["OCCUPATION_TYPE", "ORGANIZATION_TYPE"],
}


def group_key(raw: pd.DataFrame, columns: list[str]) -> pd.Series:
    values = raw[columns].astype("string").fillna(MISSING)
    if len(columns) == 1:
        return values.iloc[:, 0]
    return values.agg("|".join, axis=1)


def product_values(raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "CREDIT_TERM": raw.AMT_CREDIT / raw.AMT_ANNUITY.replace(0, np.nan),
        "GOODS_TERM": raw.AMT_GOODS_PRICE / raw.AMT_ANNUITY.replace(0, np.nan),
        "CREDIT_GOODS_RATIO": raw.AMT_CREDIT / raw.AMT_GOODS_PRICE.replace(0, np.nan),
        "ANNUITY_INCOME_RATIO": raw.AMT_ANNUITY / raw.AMT_INCOME_TOTAL.replace(0, np.nan),
    }).replace([np.inf, -np.inf], np.nan)


def rounded_key(values: pd.Series, digits: int) -> pd.Series:
    return values.round(digits).map(
        lambda value: MISSING if pd.isna(value) else f"{value:.{digits}f}"
    ).astype(str)


def deterministic_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    frame = raw.drop(columns=["TARGET", "SK_ID_CURR", "ORGANIZATION_TYPE"], errors="ignore").copy()
    products = product_values(raw)
    for name in ("CREDIT_TERM", "GOODS_TERM"):
        frame[name] = products[name]
    for name in ("CREDIT_TERM", "GOODS_TERM"):
        frame[name + "_ROUND"] = frame[name].round()
        frame[name + "_FRACTION"] = frame[name] - np.floor(frame[name])
    frame["ANNUITY_TO_CREDIT"] = raw.AMT_ANNUITY / raw.AMT_CREDIT.replace(0, np.nan)
    frequency_names = {}
    for name in ("CREDIT_TERM", "GOODS_TERM"):
        for digits in (1, 2):
            category = f"{name}_ROUND_{digits}DP_CAT"
            frame[category] = rounded_key(products[name], digits)
            frequency_names[category] = f"{name}_FREQ_{digits}DP_LOG"
            frame[frequency_names[category]] = 0.0
    for name in ("REGION_POPULATION_RELATIVE", "REGION_RATING_CLIENT"):
        frame[name + "_CAT"] = raw[name].astype("string").fillna(MISSING).astype(str)
    frame["CREDIT_GOODS_RATIO"] = products.CREDIT_GOODS_RATIO
    frame["CREDIT_GOODS_GAP"] = raw.AMT_CREDIT - raw.AMT_GOODS_PRICE
    frame["CREDIT_GOODS_GAP_SHARE"] = 1 - 1 / products.CREDIT_GOODS_RATIO
    identities = {
        "CREDIT_GOODS_RATIO_2DP_CAT": rounded_key(products.CREDIT_GOODS_RATIO, 2),
        "CREDIT_GOODS_RATIO_3DP_CAT": rounded_key(products.CREDIT_GOODS_RATIO, 3),
        "CREDIT_TERM_0DP_CAT": rounded_key(products.CREDIT_TERM, 0),
        "GOODS_TERM_0DP_CAT": rounded_key(products.GOODS_TERM, 0),
        "TERM_PRODUCT_PAIR_CAT": rounded_key(products.CREDIT_TERM, 0) + "|" + rounded_key(products.GOODS_TERM, 0),
    }
    for name, values in identities.items():
        frame[name] = values
        frequency_names[name] = name + "_FREQ_LOG"
        frame[frequency_names[name]] = 0.0
    return frame.replace([np.inf, -np.inf], np.nan), frequency_names


def add_age(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    age = frame.DAYS_BIRTH.abs() / 365.25
    employed = (-frame.DAYS_EMPLOYED / 365.25).where(frame.DAYS_EMPLOYED < 100000)
    frame["AGE_AT_JOB_START"] = age - employed
    # Preserve the historical algebra without claiming that CREDIT_TERM is months.
    frame["AGE_PLUS_TERM_INDEX"] = age + frame.CREDIT_TERM / 12.0
    frame["AGE_AT_ID_PUBLISH"] = (frame.DAYS_BIRTH.abs() - frame.DAYS_ID_PUBLISH.abs()) / 365.25
    frame["AGE_AT_REGISTRATION"] = (frame.DAYS_BIRTH.abs() - frame.DAYS_REGISTRATION.abs()) / 365.25
    return frame


class ContextFeatures:
    def __init__(self, *, stable_peers: bool = False, smoothing: float = 30.0) -> None:
        self.stable_peers = stable_peers
        self.smoothing = smoothing
        self.state: dict = {}

    def fit(self, raw: pd.DataFrame) -> ContextFeatures:
        raw = raw.reset_index(drop=True)
        frame, frequencies = deterministic_features(raw)
        products = product_values(raw)
        self.state = {
            "stable_peers": self.stable_peers, "smoothing": self.smoothing,
            "rows": len(raw), "vocab": {}, "frequencies": {}, "groups": {}, "global": {},
        }
        for column in frame.select_dtypes(exclude="number"):
            self.state["vocab"][column] = frame[column].astype("string").fillna(MISSING).unique().tolist()
        for column, name in frequencies.items():
            self.state["frequencies"][column] = {"name": name, "counts": frame[column].value_counts().to_dict()}
        for name, value in products.items():
            observed = value.dropna()
            self.state["global"][name] = [len(observed), float(observed.sum()), float((observed ** 2).sum())]
        for group, columns in GROUPS.items():
            keys = group_key(raw, columns)
            group_state = {"counts": keys.value_counts().to_dict(), "values": {}, "legacy": {}}
            for name, value in products.items():
                stats = pd.DataFrame({"key": keys, "v": value, "square": value ** 2}).groupby("key")
                moments = pd.DataFrame({"n": stats.v.count(), "sum": stats.v.sum(), "square": stats.square.sum()})
                group_state["values"][name] = moments.T.to_dict("list")
                legacy = pd.DataFrame({"mean": stats.v.mean(), "std": stats.v.std()})
                group_state["legacy"][name] = {
                    key: [float(item) if np.isfinite(item) else None for item in row]
                    for key, row in zip(legacy.index, legacy.to_numpy())
                }
            self.state["groups"][group] = group_state
        return self

    def fit_transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        self.fit(raw)
        return self._transform(raw, training_rows=True)

    def transform(self, raw: pd.DataFrame) -> pd.DataFrame:
        return self._transform(raw, training_rows=False)

    def _transform(self, raw: pd.DataFrame, *, training_rows: bool) -> pd.DataFrame:
        if not self.state:
            raise RuntimeError("Fit the transformer before prediction")
        raw = raw.reset_index(drop=True)
        frame, _ = deterministic_features(raw)
        for column, record in self.state["frequencies"].items():
            frame[record["name"]] = np.log1p(frame[column].map(record["counts"]).fillna(0).astype(float))
        for column, vocabulary in self.state["vocab"].items():
            values = frame[column].astype("string").fillna(MISSING)
            frame[column] = values.where(values.isin(vocabulary), MISSING).astype(str)
        peers = self._peer_features(raw, training_rows=training_rows)
        return add_age(pd.concat([frame, peers], axis=1)).replace([np.inf, -np.inf], np.nan)

    def _peer_features(self, raw: pd.DataFrame, *, training_rows: bool) -> pd.DataFrame:
        result = {}
        for group, columns in GROUPS.items():
            keys = group_key(raw, columns)
            state = self.state["groups"][group]
            counts = keys.map(state["counts"]).fillna(0).to_numpy(float)
            result[f"PRODUCT_PEER_LOG_COUNT_{group}"] = np.log1p(np.maximum(counts - int(training_rows), 0))
            for name, values in product_values(raw).items():
                mapped = [state["values"][name].get(key, [0., 0., 0.]) for key in keys]
                moments = np.asarray(mapped, dtype=float)
                value = values.to_numpy(float)
                if self.stable_peers:
                    mean, std = self._stable_stats(moments, value, name, training_rows)
                else:
                    legacy = np.asarray([state["legacy"][name].get(key, [None, None]) for key in keys], dtype=float)
                    mean, std = legacy.T
                    std = std + 1e-6
                prefix = f"PRODUCT_PEER_{group}_{name}"
                difference = value - mean
                zscore = difference / std
                result[prefix + "_MEAN"] = mean
                result[prefix + "_DIFF"] = difference
                result[prefix + "_ZSCORE"] = np.clip(zscore, -20, 20) if self.stable_peers else zscore
        return pd.DataFrame(result)

    def _stable_stats(self, moments: np.ndarray, value: np.ndarray, name: str, training: bool) -> tuple[np.ndarray, np.ndarray]:
        count, total, square = moments.T.copy()
        global_count, global_total, global_square = self.state["global"][name]
        observed = np.isfinite(value).astype(float) if training else np.zeros(len(value))
        own = np.nan_to_num(value) if training else np.zeros(len(value))
        count -= observed
        total -= own
        square -= own ** 2
        prior_count = np.maximum(global_count - observed, 1)
        prior_mean = (global_total - own) / prior_count
        prior_second = (global_square - own ** 2) / prior_count
        prior_variance = np.maximum(prior_second - prior_mean ** 2, 1e-12)
        denominator = count + self.smoothing
        mean = (total + self.smoothing * prior_mean) / denominator
        second = (square + self.smoothing * prior_second) / denominator
        variance = np.maximum(second - mean ** 2, prior_variance * .05 ** 2)
        return mean, np.sqrt(variance)
