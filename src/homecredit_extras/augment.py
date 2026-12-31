# Apply individually named feature hypotheses on top of the unchanged context/age control.
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .crossfit import anomaly_features, learned_regression
from homecredit_v8.artifacts import write_json

VARIANTS = (
    "clean_values", "isolation", "group_isolation", "ocsvm", "autoencoder", "kmeans",
    "ext_impute", "credit_residual", "ext_interactions", "family_bureau", "similarity",
    "ablate_age", "ablate_peers", "ablate_term_index", "ablate_product_identity", "catboost_slow",
)


def deterministic_extra(raw: pd.DataFrame, variant: str) -> pd.DataFrame:
    raw = raw.reset_index(drop=True)
    result = pd.DataFrame(index=raw.index)
    if variant == "clean_values":
        age_days = raw.DAYS_BIRTH.abs().replace(0, np.nan)
        sentinel = raw.DAYS_EMPLOYED == 365243
        result["EMPLOYMENT_SENTINEL"] = sentinel.astype(np.int8)
        result["EMPLOYED_VALID_YEARS"] = (-raw.DAYS_EMPLOYED / 365.25).mask(sentinel)
        result["EMPLOYMENT_VALID_TO_AGE"] = (-raw.DAYS_EMPLOYED / age_days).mask(sentinel)
        for source in ("DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE"):
            result[source + "_TO_AGE"] = raw[source].abs() / age_days
            result[source + "_BEFORE_BIRTH"] = (raw[source].abs() > age_days).astype(np.int8)
        result["CAR_AGE_MISSING"] = raw.OWN_CAR_AGE.isna().astype(np.int8)
        result["CAR_AGE_OVER_60"] = (raw.OWN_CAR_AGE > 60).astype(np.int8)
        result["BUREAU_SOURCE_MISSING"] = raw.AMT_REQ_CREDIT_BUREAU_HOUR.isna().astype(np.int8)
    elif variant == "ext_interactions":
        ext = raw[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
        result["EXT_AVAILABLE"] = ext.notna().sum(axis=1)
        result["EXT_PATTERN"] = ext.notna().astype(int).astype(str).agg("".join, axis=1)
        result["EXT_PATTERN_CONTRACT"] = result.EXT_PATTERN + "|" + raw.NAME_CONTRACT_TYPE.astype(str)
        for statistic in ("mean", "std", "min", "max"):
            result["EXT_" + statistic.upper()] = getattr(ext, statistic)(axis=1)
        result["EXT_RANGE"] = result.EXT_MAX - result.EXT_MIN
        burden = raw.AMT_ANNUITY / raw.AMT_INCOME_TOTAL.replace(0, np.nan)
        result["EXT_ANNUITY_BURDEN"] = result.EXT_MEAN * burden
        result["EXT_AGE"] = result.EXT_MEAN * raw.DAYS_BIRTH.abs() / 365.25
        for first, second in ((1, 2), (1, 3), (2, 3)):
            result[f"EXT_DIFF_{first}_{second}"] = ext[f"EXT_SOURCE_{first}"] - ext[f"EXT_SOURCE_{second}"]
    elif variant == "family_bureau":
        family = raw.CNT_FAM_MEMBERS.replace(0, np.nan)
        result["INCOME_PER_PERSON"] = raw.AMT_INCOME_TOTAL / family
        result["CHILDREN_RATIO"] = raw.CNT_CHILDREN / family
        result["ADULT_COUNT"] = raw.CNT_FAM_MEMBERS - raw.CNT_CHILDREN
        result["ANNUITY_INCOME_PER_PERSON"] = raw.AMT_ANNUITY / result.INCOME_PER_PERSON.replace(0, np.nan)
        inquiries = raw.filter(regex="^AMT_REQ_CREDIT_BUREAU_")
        result["BUREAU_SOURCE_MISSING"] = inquiries.isna().all(axis=1).astype(np.int8)
        result["BUREAU_AVAILABLE_WINDOW_SUM"] = inquiries.sum(axis=1, min_count=1)
        result["BUREAU_AVAILABLE_WINDOW_MAX"] = inquiries.max(axis=1)
        result["BUREAU_MON_YEAR_RATIO"] = raw.AMT_REQ_CREDIT_BUREAU_MON / (raw.AMT_REQ_CREDIT_BUREAU_YEAR + 1)
    return result.replace([np.inf, -np.inf], np.nan)


def augment(train: pd.DataFrame, query: pd.DataFrame, train_x: pd.DataFrame, query_x: pd.DataFrame,
            variant: str, folder: Path, root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown extra hypothesis {variant}")
    if variant in {"isolation", "group_isolation", "ocsvm", "autoencoder", "kmeans"}:
        extra_train, extra_query = anomaly_features(train, query, variant, folder, root)
    elif variant in {"ext_impute", "credit_residual"}:
        targets = ["EXT_SOURCE_1", "EXT_SOURCE_3"] if variant == "ext_impute" else ["AMT_CREDIT"]
        extra_train, extra_query = learned_regression(train, query, targets, folder)
    elif variant == "similarity":
        columns = ["DAYS_BIRTH", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH"]
        train_key = train[columns].astype("string").fillna("__MISSING__").agg("|".join, axis=1)
        query_key = query[columns].astype("string").fillna("__MISSING__").agg("|".join, axis=1)
        counts = train_key.value_counts()
        extra_train = pd.DataFrame({"SIMILAR_CLIENTS": train_key.map(counts).to_numpy() - 1})
        extra_query = pd.DataFrame({"SIMILAR_CLIENTS": query_key.map(counts).fillna(0).to_numpy()})
        write_json(folder / "similarity_counts.json", counts.to_dict())
    else:
        extra_train, extra_query = deterministic_extra(train, variant), deterministic_extra(query, variant)
    vocabularies = {}
    for column in extra_train.select_dtypes(exclude="number"):
        vocabulary = set(extra_train[column].astype(str))
        vocabularies[column] = sorted(vocabulary)
        extra_query[column] = extra_query[column].where(extra_query[column].isin(vocabulary), "__MISSING__")
    write_json(folder / "extra_vocabulary.json", vocabularies)
    train_x = pd.concat([train_x.reset_index(drop=True), extra_train], axis=1)
    query_x = pd.concat([query_x.reset_index(drop=True), extra_query], axis=1)
    if variant == "clean_values":
        train_x["DAYS_EMPLOYED"] = train_x.DAYS_EMPLOYED.mask(train_x.DAYS_EMPLOYED == 365243)
        query_x["DAYS_EMPLOYED"] = query_x.DAYS_EMPLOYED.mask(query_x.DAYS_EMPLOYED == 365243)
    drops = []
    if variant == "ablate_age":
        drops = [name for name in train_x if name.startswith("AGE_AT_") or name == "AGE_PLUS_TERM_INDEX"]
    elif variant == "ablate_peers":
        drops = [name for name in train_x if name.startswith("PRODUCT_PEER_")]
    elif variant == "ablate_term_index":
        drops = ["AGE_PLUS_TERM_INDEX"]
    elif variant == "ablate_product_identity":
        prefixes = ("CREDIT_TERM_ROUND_", "CREDIT_TERM_FREQ_", "GOODS_TERM_ROUND_", "GOODS_TERM_FREQ_",
                    "CREDIT_GOODS_RATIO_2DP", "CREDIT_GOODS_RATIO_3DP", "CREDIT_TERM_0DP", "GOODS_TERM_0DP", "TERM_PRODUCT_PAIR_")
        drops = [name for name in train_x if name.startswith(prefixes)]
    return train_x.drop(columns=drops), query_x.drop(columns=drops)
