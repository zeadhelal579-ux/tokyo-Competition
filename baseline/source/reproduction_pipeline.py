"""Train the complete selected prediction stack from the packaged competition tables."""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from catboost.utils import get_gpu_device_count
from sklearn.model_selection import StratifiedKFold


PEER_GROUPS = {
    "OCCUPATION": ["OCCUPATION_TYPE"],
    "ORGANIZATION": ["ORGANIZATION_TYPE"],
    "EDUCATION": ["NAME_EDUCATION_TYPE"],
    "REGION_RATING": ["REGION_RATING_CLIENT"],
    "OCCUPATION_ORG": ["OCCUPATION_TYPE", "ORGANIZATION_TYPE"],
}
PEER_VALUES = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_GOODS_PRICE", "AMT_ANNUITY", "EXT_SOURCE_2"]
FULL_TRAIN_CATEGORY_VOCAB_MODES = {
    # These selected historical stages built raw categorical vocabularies from
    # the complete official training table before their fold models were fit.
    # No validation targets or test rows are used to build these vocabularies.
    "base", "delta4", "age_employment_relations", "credit_bureau_inquiries",
    "occupation_org", "onehot32", "cb_base",
}
FIRST_SEEN_CATEGORY_ORDER_MODES = {
    # The original multi-feature candidate assigned pandas category codes in
    # first-appearance order (Series.unique), rather than pandas' sorted order.
    "age_employment_relations", "credit_bureau_inquiries", "occupation_org",
}
TUNED_XGB = {
    "max_depth": 5,
    "min_child_weight": 0.7655300101726129,
    "subsample": 0.9814495695477705,
    "colsample_bytree": 0.3118931807488266,
    "colsample_bynode": 0.9211464227929264,
    "reg_lambda": 5.40014094685685,
    "reg_alpha": 3.6769637793723082,
    "gamma": 0.6665293184642445,
    "max_bin": 1024,
}


def detect_gpu() -> bool:
    try:
        return bool(xgb.build_info().get("USE_CUDA")) and get_gpu_device_count() > 0
    except Exception:
        return False


def base_features(raw: pd.DataFrame, keep_organization: bool = False) -> pd.DataFrame:
    drop = [name for name in ("SK_ID_CURR", "TARGET") if name in raw.columns]
    features = raw.drop(columns=drop).copy().reset_index(drop=True)
    features["CREDIT_TERM"] = features["AMT_CREDIT"] / features["AMT_ANNUITY"].replace(0, np.nan)
    features["GOODS_TERM"] = features["AMT_GOODS_PRICE"] / features["AMT_ANNUITY"].replace(0, np.nan)
    for name in ("CREDIT_TERM", "GOODS_TERM"):
        features[name + "_ROUND"] = features[name].round()
        features[name + "_FRACTION"] = features[name] - np.floor(features[name])
    features["ANNUITY_TO_CREDIT"] = features["AMT_ANNUITY"] / features["AMT_CREDIT"].replace(0, np.nan)
    if not keep_organization:
        features = features.drop(columns=["ORGANIZATION_TYPE"], errors="ignore")
    return features


def add_relationship_block(frame: pd.DataFrame, block: str) -> pd.DataFrame:
    result = frame.copy()
    if block == "age_employment_relations":
        age_days = result["DAYS_BIRTH"].abs().replace(0, np.nan)
        employed = result["DAYS_EMPLOYED"]
        sentinel = employed >= 100000
        result["AGE_YEARS_DERIVED"] = age_days / 365.25
        result["EMPLOYMENT_SENTINEL"] = sentinel.astype("int8")
        result["EMPLOYMENT_TO_AGE"] = employed.abs() / age_days
        result["REGISTRATION_TO_AGE"] = result["DAYS_REGISTRATION"].abs() / age_days
        result["ID_PUBLISH_TO_AGE"] = result["DAYS_ID_PUBLISH"].abs() / age_days
        result["PHONE_CHANGE_TO_AGE"] = result["DAYS_LAST_PHONE_CHANGE"].abs() / age_days
        result["CAR_AGE_TO_AGE"] = result["OWN_CAR_AGE"] / (age_days / 365.25)
        result["EMPLOYED_YEARS_CAPPED"] = (-employed / 365.25).where(~sentinel)
    elif block == "credit_bureau_inquiries":
        columns = [
            "AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_MON",
            "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR",
        ]
        values = result[columns]
        result["BUREAU_INQUIRY_TOTAL"] = values.sum(axis=1, min_count=1)
        result["BUREAU_INQUIRY_MAX"] = values.max(axis=1)
        result["BUREAU_INQUIRY_COUNT"] = values.notna().sum(axis=1).astype("int8")
        result["BUREAU_INQUIRY_PER_YEAR"] = result["BUREAU_INQUIRY_TOTAL"] / (values["AMT_REQ_CREDIT_BUREAU_YEAR"] + 1)
        result["BUREAU_INQUIRY_SHORT_LONG_GAP"] = values["AMT_REQ_CREDIT_BUREAU_MON"] - values["AMT_REQ_CREDIT_BUREAU_YEAR"]
    elif block == "age_event_timing":
        age = result["DAYS_BIRTH"].abs() / 365.25
        employed = (-result["DAYS_EMPLOYED"] / 365.25).where(result["DAYS_EMPLOYED"] < 100000)
        result["AGE_AT_JOB_START"] = age - employed
        result["AGE_AT_FINAL_PAYMENT"] = age + result["CREDIT_TERM"] / 12.0
        result["AGE_AT_ID_PUBLISH"] = (result["DAYS_BIRTH"].abs() - result["DAYS_ID_PUBLISH"].abs()) / 365.25
        result["AGE_AT_REGISTRATION"] = (result["DAYS_BIRTH"].abs() - result["DAYS_REGISTRATION"].abs()) / 365.25
    else:
        raise ValueError(f"Unknown feature block: {block}")
    return result


def group_key(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    part = frame[columns].astype("string").fillna("__MISSING__")
    if len(columns) == 1:
        return part.iloc[:, 0].astype(str)
    return part.agg("|".join, axis=1)


def add_peer_features(
    train_raw: pd.DataFrame,
    prediction_raw: pd.DataFrame,
    train_x: pd.DataFrame,
    prediction_x: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    result_train = train_x.copy()
    result_prediction = prediction_x.copy()
    for group_name, columns in PEER_GROUPS.items():
        train_key = group_key(train_raw, columns)
        prediction_key = group_key(prediction_raw, columns)
        group_sizes = train_key.value_counts(dropna=False)
        train_size = train_key.map(group_sizes).to_numpy(dtype="float64") - 1.0
        prediction_size = prediction_key.map(group_sizes).fillna(0).to_numpy(dtype="float64")
        result_train[f"PEER_LOG_COUNT_{group_name}"] = np.log1p(np.maximum(train_size, 0.0))
        result_prediction[f"PEER_LOG_COUNT_{group_name}"] = np.log1p(np.maximum(prediction_size, 0.0))
        for value_name in PEER_VALUES:
            train_values = pd.to_numeric(train_raw[value_name], errors="coerce")
            prediction_values = pd.to_numeric(prediction_raw[value_name], errors="coerce")
            stats_frame = pd.DataFrame({"key": train_key.to_numpy(), "value": train_values.to_numpy(dtype="float64")})
            stats = stats_frame.groupby("key", dropna=False)["value"].agg(["sum", "count"])
            sums = train_key.map(stats["sum"]).to_numpy(dtype="float64")
            counts = train_key.map(stats["count"]).to_numpy(dtype="float64")
            observed = train_values.notna().to_numpy(dtype="float64")
            own = train_values.to_numpy(dtype="float64")
            denominator = counts - observed
            train_mean = np.divide(
                sums - np.nan_to_num(own, nan=0.0), denominator,
                out=np.full(len(own), np.nan, dtype="float64"), where=denominator > 0,
            )
            mean_map = stats["sum"] / stats["count"]
            prediction_mean = prediction_key.map(mean_map).to_numpy(dtype="float64")
            mean_name = f"PEER_MEAN_{group_name}_{value_name}"
            difference_name = f"PEER_DIFF_{group_name}_{value_name}"
            ratio_name = f"PEER_RATIO_{group_name}_{value_name}"
            result_train[mean_name] = train_mean
            result_prediction[mean_name] = prediction_mean
            result_train[difference_name] = own - train_mean
            result_prediction[difference_name] = prediction_values.to_numpy(dtype="float64") - prediction_mean
            result_train[ratio_name] = own / (np.abs(train_mean) + 1.0)
            result_prediction[ratio_name] = prediction_values.to_numpy(dtype="float64") / (np.abs(prediction_mean) + 1.0)
    return result_train, result_prediction


def rounded_term_key(values: pd.Series, digits: int) -> pd.Series:
    rounded = pd.to_numeric(values, errors="coerce").round(digits)
    fmt = f"{{:.{digits}f}}"
    return rounded.map(lambda value: "__MISSING__" if pd.isna(value) else fmt.format(value)).astype("string")


def add_term_identity(
    train_raw: pd.DataFrame,
    prediction_raw: pd.DataFrame,
    train_x: pd.DataFrame,
    prediction_x: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_x = train_x.copy()
    prediction_x = prediction_x.copy()
    train_terms = {
        "CREDIT_TERM": train_raw["AMT_CREDIT"] / train_raw["AMT_ANNUITY"].replace(0, np.nan),
        "GOODS_TERM": train_raw["AMT_GOODS_PRICE"] / train_raw["AMT_ANNUITY"].replace(0, np.nan),
    }
    prediction_terms = {
        "CREDIT_TERM": prediction_raw["AMT_CREDIT"] / prediction_raw["AMT_ANNUITY"].replace(0, np.nan),
        "GOODS_TERM": prediction_raw["AMT_GOODS_PRICE"] / prediction_raw["AMT_ANNUITY"].replace(0, np.nan),
    }
    for term_name in train_terms:
        for digits in (1, 2):
            name = f"{term_name}_ROUND_{digits}DP_CAT"
            train_key = rounded_term_key(train_terms[term_name], digits).reset_index(drop=True)
            prediction_key = rounded_term_key(prediction_terms[term_name], digits).reset_index(drop=True)
            categories = pd.Index(train_key.unique())
            train_x[name] = pd.Categorical(train_key, categories=categories)
            prediction_x[name] = pd.Categorical(prediction_key, categories=categories)
            counts = train_key.value_counts(dropna=False)
            frequency_name = f"{term_name}_FREQ_{digits}DP_LOG"
            train_x[frequency_name] = np.log1p(train_key.map(counts).to_numpy(dtype="float64"))
            prediction_x[frequency_name] = np.log1p(prediction_key.map(counts).fillna(0).to_numpy(dtype="float64"))
    for column in ("REGION_POPULATION_RELATIVE", "REGION_RATING_CLIENT"):
        train_key = train_raw[column].astype("string").fillna("__MISSING__").reset_index(drop=True)
        prediction_key = prediction_raw[column].astype("string").fillna("__MISSING__").reset_index(drop=True)
        categories = pd.Index(train_key.unique())
        feature_name = f"{column}_CAT"
        train_x[feature_name] = pd.Categorical(train_key, categories=categories)
        prediction_x[feature_name] = pd.Categorical(prediction_key, categories=categories)
    return train_x, prediction_x


def align_categories(
    train_x: pd.DataFrame,
    other_frames: list[pd.DataFrame],
    category_reference: pd.DataFrame | None = None,
    first_seen_category_order: bool = False,
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    train_x = train_x.copy()
    aligned = [frame.copy() for frame in other_frames]
    categorical_columns = train_x.select_dtypes(exclude="number").columns.tolist()
    for column in categorical_columns:
        if (
            first_seen_category_order
            and category_reference is not None
            and column in category_reference.columns
        ):
            reference_values = category_reference[column].astype("object")
            reference_values = reference_values.where(reference_values.notna(), "NA").astype(str)
            categories = pd.Index(reference_values.unique())
            for frame in [train_x, *aligned]:
                values = frame[column].astype("object")
                values = values.where(values.notna(), "NA").astype(str)
                frame[column] = pd.Categorical(values, categories=categories)
        elif isinstance(train_x[column].dtype, pd.CategoricalDtype):
            categories = pd.Index(train_x[column].cat.categories)
            train_x[column] = pd.Categorical(train_x[column], categories=categories)
            for frame in aligned:
                frame[column] = pd.Categorical(frame[column], categories=categories)
        elif category_reference is not None and column in category_reference.columns:
            categories = category_reference[column].astype("category").cat.categories
            train_x[column] = pd.Categorical(train_x[column], categories=categories)
            for frame in aligned:
                frame[column] = pd.Categorical(frame[column], categories=categories)
        else:
            categories = train_x[column].astype("category").cat.categories
            train_x[column] = pd.Categorical(train_x[column], categories=categories)
            for frame in aligned:
                frame[column] = pd.Categorical(frame[column], categories=categories)
    return train_x, aligned


def feature_matrices(
    train_raw: pd.DataFrame,
    valid_raw: pd.DataFrame,
    prediction_raw: pd.DataFrame,
    mode: str,
    category_reference: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_raw = train_raw.reset_index(drop=True)
    valid_raw = valid_raw.reset_index(drop=True)
    prediction_raw = prediction_raw.reset_index(drop=True)
    keep_organization = mode == "cb_base"
    train_x = base_features(train_raw, keep_organization=keep_organization)
    valid_x = base_features(valid_raw, keep_organization=keep_organization)
    prediction_x = base_features(prediction_raw, keep_organization=keep_organization)

    if mode in ("age_employment_relations", "credit_bureau_inquiries", "age_event_timing"):
        train_x = add_relationship_block(train_x, mode)
        valid_x = add_relationship_block(valid_x, mode)
        prediction_x = add_relationship_block(prediction_x, mode)
    elif mode == "occupation_org":
        def occupation_org_key(frame: pd.DataFrame) -> pd.Series:
            values = frame[["OCCUPATION_TYPE", "ORGANIZATION_TYPE"]].astype("object")
            values = values.where(values.notna(), "NA").astype(str)
            return values["OCCUPATION_TYPE"] + "|" + values["ORGANIZATION_TYPE"]

        train_key = occupation_org_key(train_raw)
        valid_key = occupation_org_key(valid_raw)
        prediction_key = occupation_org_key(prediction_raw)
        reference_key = occupation_org_key(category_reference) if category_reference is not None else train_key
        categories = pd.Index(reference_key.unique())
        name = "OCCUPATION_TYPE_X_ORGANIZATION_TYPE"
        train_x[name] = pd.Categorical(train_key, categories=categories)
        valid_x[name] = pd.Categorical(valid_key, categories=categories)
        prediction_x[name] = pd.Categorical(prediction_key, categories=categories)
    elif mode == "peer":
        train_x, valid_x = add_peer_features(train_raw, valid_raw, train_x, valid_x)
        _, prediction_x = add_peer_features(train_raw, prediction_raw, base_features(train_raw), prediction_x)
    elif mode in ("term_identity", "cb_term"):
        train_x, valid_x = add_term_identity(train_raw, valid_raw, train_x, valid_x)
        _, prediction_x = add_term_identity(train_raw, prediction_raw, base_features(train_raw), prediction_x)
    elif mode in ("base", "delta4", "cb_base", "onehot32"):
        pass
    else:
        raise ValueError(f"Unknown model feature recipe: {mode}")

    if train_x.columns.tolist() != valid_x.columns.tolist() or train_x.columns.tolist() != prediction_x.columns.tolist():
        raise RuntimeError(f"Feature schemas differ for {mode}")
    train_x, aligned = align_categories(
        train_x,
        [valid_x, prediction_x],
        category_reference=category_reference,
        first_seen_category_order=mode in FIRST_SEEN_CATEGORY_ORDER_MODES,
    )
    valid_x, prediction_x = aligned
    if mode.startswith("cb_"):
        # The original notebook used "NA" for its baseline CatBoost model;
        # the later term-identity CatBoost candidate used "__MISSING__".
        missing_token = "NA" if mode == "cb_base" else "__MISSING__"
        for frame in (train_x, valid_x, prediction_x):
            for column in frame.select_dtypes(exclude="number").columns:
                frame[column] = frame[column].astype("string").fillna(missing_token).astype(str)
    return train_x, valid_x, prediction_x


def xgb_parameters(component: str, seed: int, device: str) -> dict:
    params = {
        "n_estimators": 3000 if component in ("base", "delta4") else 2500,
        "learning_rate": 0.05,
        **TUNED_XGB,
        "tree_method": "hist",
        "enable_categorical": True,
        "eval_metric": "auc",
        "early_stopping_rounds": 100,
        "random_state": seed,
        "device": device,
        "n_jobs": 4,
    }
    if component == "delta4":
        params["max_delta_step"] = 4
    if component == "onehot32" or component in ("age_event_timing", "peer", "term_identity"):
        params["max_cat_to_onehot"] = 32
        params["max_cat_threshold"] = 64
    return params


def train_xgb_component(
    train: pd.DataFrame,
    prediction_rows: pd.DataFrame,
    mode: str,
    component: str,
    device: str,
    seeds: list[int],
    fold_seed: bool = False,
    fold_random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    y = train["TARGET"].to_numpy(dtype="int8")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_random_state)
    prediction = np.zeros(len(prediction_rows), dtype="float64")
    oof = np.zeros(len(train), dtype="float64")
    best_iterations: list[int] = []
    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        train_raw = train.iloc[train_idx].reset_index(drop=True)
        valid_raw = train.iloc[valid_idx].reset_index(drop=True)
        category_reference = train if mode in FULL_TRAIN_CATEGORY_VOCAB_MODES else None
        train_x, valid_x, prediction_x = feature_matrices(
            train_raw, valid_raw, prediction_rows, mode,
            category_reference=category_reference,
        )
        for seed_index, seed in enumerate(seeds):
            model_seed = fold_id + 1000 * seed_index if fold_seed else seed
            model = xgb.XGBClassifier(**xgb_parameters(component, model_seed, device))
            model.fit(
                train_x, y[train_idx], eval_set=[(valid_x, y[valid_idx])], verbose=False,
            )
            oof[valid_idx] += model.predict_proba(valid_x)[:, 1] / len(seeds)
            prediction += model.predict_proba(prediction_x)[:, 1] / (5.0 * len(seeds))
            best_iterations.append(int(model.best_iteration))
            print(f"{mode} fold {fold_id}/5, seed={model_seed} complete; best_iteration={model.best_iteration}", flush=True)
            del model
            gc.collect()
        del train_x, valid_x, prediction_x
        gc.collect()
    if not np.isfinite(prediction).all() or np.any((prediction < 0.0) | (prediction > 1.0)):
        raise RuntimeError(f"Invalid probabilities from XGBoost component {mode}")
    if not np.isfinite(oof).all() or np.any((oof < 0.0) | (oof > 1.0)):
        raise RuntimeError(f"Invalid OOF probabilities from XGBoost component {mode}")
    return prediction, oof, best_iterations


def catboost_parameters(component: str, seed: int, task_type: str) -> dict:
    params = {
        "iterations": 3000 if component == "cb_base" else 2500,
        "learning_rate": 0.05,
        "depth": 6,
        "eval_metric": "AUC",
        "od_type": "Iter",
        "od_wait": 150,
        "random_seed": seed,
        "task_type": task_type,
        "verbose": False,
        "allow_writing_files": False,
    }
    if task_type == "GPU":
        params["devices"] = "0"
    if component == "cb_term":
        params.update({"l2_leaf_reg": 5.0, "random_strength": 0.3, "border_count": 128})
    return params


def train_catboost_component(
    train: pd.DataFrame,
    prediction_rows: pd.DataFrame,
    mode: str,
    component: str,
    task_type: str,
    seeds: list[int],
    fold_seed: bool = False,
    fold_random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    y = train["TARGET"].to_numpy(dtype="int8")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_random_state)
    prediction = np.zeros(len(prediction_rows), dtype="float64")
    oof = np.zeros(len(train), dtype="float64")
    best_iterations: list[int] = []
    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        train_raw = train.iloc[train_idx].reset_index(drop=True)
        valid_raw = train.iloc[valid_idx].reset_index(drop=True)
        category_reference = train if mode in FULL_TRAIN_CATEGORY_VOCAB_MODES else None
        train_x, valid_x, prediction_x = feature_matrices(
            train_raw, valid_raw, prediction_rows, mode,
            category_reference=category_reference,
        )
        categorical = train_x.select_dtypes(exclude="number").columns.tolist()
        for seed_index, seed in enumerate(seeds):
            model_seed = 42 + fold_id + 1000 * seed_index if fold_seed else seed
            model = CatBoostClassifier(**catboost_parameters(component, model_seed, task_type), cat_features=categorical)
            model.fit(train_x, y[train_idx], eval_set=(valid_x, y[valid_idx]), use_best_model=True)
            oof[valid_idx] += model.predict_proba(valid_x)[:, 1] / len(seeds)
            prediction += model.predict_proba(prediction_x)[:, 1] / (5.0 * len(seeds))
            best_iterations.append(int(model.get_best_iteration()))
            print(f"{mode} fold {fold_id}/5, seed={model_seed} complete; best_iteration={best_iterations[-1]}", flush=True)
            del model
            gc.collect()
        del train_x, valid_x, prediction_x
        gc.collect()
    if not np.isfinite(prediction).all() or np.any((prediction < 0.0) | (prediction > 1.0)):
        raise RuntimeError(f"Invalid probabilities from CatBoost component {mode}")
    if not np.isfinite(oof).all() or np.any((oof < 0.0) | (oof > 1.0)):
        raise RuntimeError(f"Invalid OOF probabilities from CatBoost component {mode}")
    return prediction, oof, best_iterations


def train_lgb_component(
    train: pd.DataFrame,
    prediction_rows: pd.DataFrame,
    mode: str = "base",
    seeds: list[int] | None = None,
    fold_random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Train LightGBM on an existing fold-safe feature recipe."""
    import lightgbm as lgb

    if seeds is None:
        seeds = [0]
    y = train["TARGET"].to_numpy(dtype="int8")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_random_state)
    prediction = np.zeros(len(prediction_rows), dtype="float64")
    oof = np.zeros(len(train), dtype="float64")
    best_iterations: list[int] = []
    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        train_raw = train.iloc[train_idx].reset_index(drop=True)
        valid_raw = train.iloc[valid_idx].reset_index(drop=True)
        category_reference = train if mode in FULL_TRAIN_CATEGORY_VOCAB_MODES else None
        train_x, valid_x, prediction_x = feature_matrices(
            train_raw, valid_raw, prediction_rows, mode,
            category_reference=category_reference,
        )
        categorical = train_x.select_dtypes(exclude="number").columns.tolist()
        for seed in seeds:
            params = {
                "objective": "binary",
                "metric": "auc",
                "boosting_type": "gbdt",
                "n_estimators": 3000,
                "learning_rate": 0.05,
                "num_leaves": 31,
                "max_depth": -1,
                "min_child_samples": 20,
                "subsample": 0.9,
                "subsample_freq": 1,
                "colsample_bytree": 0.35,
                "reg_alpha": 3.0,
                "reg_lambda": 5.0,
                "random_state": seed,
                "n_jobs": 4,
                "verbose": -1,
            }
            model = lgb.LGBMClassifier(**params)
            fit_kwargs = {
                "eval_set": [(valid_x, y[valid_idx])],
                "callbacks": [lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)],
            }
            if categorical:
                fit_kwargs["categorical_feature"] = categorical
            model.fit(train_x, y[train_idx], **fit_kwargs)
            oof[valid_idx] += model.predict_proba(valid_x)[:, 1] / len(seeds)
            prediction += model.predict_proba(prediction_x)[:, 1] / (5.0 * len(seeds))
            best_iteration = int(getattr(model, "best_iteration_", 0) or 0)
            best_iterations.append(best_iteration)
            print(f"lgb_{mode} fold {fold_id}/5, seed={seed} complete; best_iteration={best_iteration}", flush=True)
            del model
            gc.collect()
        del train_x, valid_x, prediction_x
        gc.collect()
    if not np.isfinite(prediction).all() or np.any((prediction < 0.0) | (prediction > 1.0)):
        raise RuntimeError(f"Invalid probabilities from LightGBM component {mode}")
    if not np.isfinite(oof).all() or np.any((oof < 0.0) | (oof > 1.0)):
        raise RuntimeError(f"Invalid OOF probabilities from LightGBM component {mode}")
    return prediction, oof, best_iterations


def hierarchical_blend(components: dict[str, np.ndarray]) -> np.ndarray:
    """Rebuild the selected historical blend from named component predictions."""
    maxdelta_candidate = (
        0.75 * (0.5 * components["depthwise_xgb"] + 0.5 * components["max_delta_step_xgb"])
        + 0.25 * components["original_catboost"]
    )
    multi_candidate = (
        0.60 * maxdelta_candidate
        + 0.15 * components["age_employment_relations"]
        + 0.10 * components["credit_bureau_inquiries"]
        + 0.15 * components["occupation_org"]
    )
    onehot_candidate = 0.90 * multi_candidate + 0.10 * components["onehot32_xgb"]
    age_candidate = 0.80 * onehot_candidate + 0.20 * components["age_event_xgb"]
    peer_candidate = 0.95 * age_candidate + 0.05 * components["peer_xgb"]
    upstream_candidate = 0.70 * peer_candidate + 0.30 * components["term_identity_xgb"]
    return 0.60 * upstream_candidate + 0.40 * components["final_catboost"]


def run_full_recipe(
    train: pd.DataFrame,
    prediction_rows: pd.DataFrame,
    device: str,
    collect_oof: bool = False,
    extra_component_seeds: list[int] | None = None,
    fold_random_state: int = 0,
) -> tuple[np.ndarray, dict]:
    """Rebuild the complete historical 60/40 stack from training rows and prediction rows."""
    details: dict[str, object] = {"device": device, "components": {}}
    components: dict[str, np.ndarray] = {}
    oofs: dict[str, np.ndarray] = {}
    single_seeds = extra_component_seeds if extra_component_seeds is not None else [0]

    pred, oof, iters = train_xgb_component(
        train, prediction_rows, "base", "base", device, [0, 1, 2, 3, 4],
        fold_random_state=fold_random_state,
    )
    components["depthwise_xgb"], oofs["depthwise_xgb"], details["components"]["depthwise_xgb"] = pred, oof, iters
    cat_task_type = "GPU" if device == "cuda" else "CPU"
    pred, oof, iters = train_catboost_component(
        train, prediction_rows, "cb_base", "cb_base", cat_task_type, [0, 1],
        fold_random_state=fold_random_state,
    )
    components["original_catboost"], oofs["original_catboost"], details["components"]["original_catboost"] = pred, oof, iters
    pred, oof, iters = train_xgb_component(
        train, prediction_rows, "delta4", "delta4", device, [0, 1, 2, 3, 4],
        fold_random_state=fold_random_state,
    )
    components["max_delta_step_xgb"], oofs["max_delta_step_xgb"], details["components"]["max_delta_step_xgb"] = pred, oof, iters

    for mode in ("age_employment_relations", "credit_bureau_inquiries", "occupation_org"):
        pred, oof, iters = train_xgb_component(
            train, prediction_rows, mode, "multi", device, single_seeds,
            fold_random_state=fold_random_state,
        )
        components[mode], oofs[mode], details["components"][mode] = pred, oof, iters

    pred, oof, iters = train_xgb_component(
        train, prediction_rows, "onehot32", "onehot32", device, single_seeds,
        fold_random_state=fold_random_state,
    )
    components["onehot32_xgb"], oofs["onehot32_xgb"], details["components"]["onehot32_xgb"] = pred, oof, iters

    pred, oof, iters = train_xgb_component(
        train, prediction_rows, "age_event_timing", "age_event_timing", device, single_seeds,
        fold_seed=True, fold_random_state=fold_random_state,
    )
    components["age_event_xgb"], oofs["age_event_xgb"], details["components"]["age_event_xgb"] = pred, oof, iters

    pred, oof, iters = train_xgb_component(
        train, prediction_rows, "peer", "peer", device, single_seeds,
        fold_seed=True, fold_random_state=fold_random_state,
    )
    components["peer_xgb"], oofs["peer_xgb"], details["components"]["peer_xgb"] = pred, oof, iters

    pred, oof, iters = train_xgb_component(
        train, prediction_rows, "term_identity", "term_identity", device, single_seeds,
        fold_seed=True, fold_random_state=fold_random_state,
    )
    components["term_identity_xgb"], oofs["term_identity_xgb"], details["components"]["term_identity_xgb"] = pred, oof, iters

    pred, oof, iters = train_catboost_component(
        train, prediction_rows, "cb_term", "cb_term", cat_task_type, single_seeds,
        fold_seed=True, fold_random_state=fold_random_state,
    )
    components["final_catboost"], oofs["final_catboost"], details["components"]["final_catboost"] = pred, oof, iters
    final_prediction = hierarchical_blend(components)
    if not np.isfinite(final_prediction).all() or np.any((final_prediction < 0.0) | (final_prediction > 1.0)):
        raise RuntimeError("Full pipeline generated an invalid final probability")
    details["blend_weights"] = {
        "max_delta_candidate": {"depthwise_xgb": 0.375, "max_delta_step_xgb": 0.375, "original_catboost": 0.25},
        "multi_feature_candidate": {"max_delta_candidate": 0.60, "age_employment_relations": 0.15, "credit_bureau_inquiries": 0.10, "occupation_org": 0.15},
        "onehot32_candidate": {"multi_feature_candidate": 0.90, "onehot32_xgb": 0.10},
        "age_event_candidate": {"onehot32_candidate": 0.80, "age_event_xgb": 0.20},
        "peer_candidate": {"age_event_candidate": 0.95, "peer_xgb": 0.05},
        "term_identity_candidate": {"peer_candidate": 0.70, "term_identity_xgb": 0.30},
        "final_candidate": {"term_identity_candidate": 0.60, "final_catboost": 0.40},
    }
    if collect_oof:
        details["oof"] = oofs
        details["component_predictions"] = components
    return final_prediction, details

