"""Leakage-safe OOF screen for loan-product identity features.

This experiment never edits the raw input CSVs or either submission file.  It
builds all categories and frequency counts from each outer training fold, then
measures whether the resulting XGBoost component adds ranking information to
the current OOF blend.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from reproduction_pipeline import align_categories, base_features, xgb_parameters


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
OOF_DIR = ROOT / "output" / "oof"
REPORTS = ROOT / "reports"

CURRENT_WEIGHTS = {
    "depthwise_xgb": 0.0021218347523647113,
    "max_delta_step_xgb": 0.012147665002650564,
    "original_catboost": 0.00016816552237007833,
    "age_employment": 0.0010851674335165852,
    "bureau_inquiries": 0.0001745513059397775,
    "occupation_org": 0.05328445724764078,
    "onehot32": 2.1842241644733942e-05,
    "age_event": 0.2443294047977378,
    "peer": 0.07278745194317222,
    "term_identity": 0.17384597406372612,
    "final_catboost": 0.4400334856892366,
}
OOF_FILES = {
    "depthwise_xgb": "oof_depthwise_xgb.csv",
    "max_delta_step_xgb": "oof_max_delta_step_xgb.csv",
    "original_catboost": "oof_original_catboost.csv",
    "age_employment": "oof_age_employment.csv",
    "bureau_inquiries": "oof_bureau_inquiries.csv",
    "occupation_org": "oof_occupation_org.csv",
    "onehot32": "oof_onehot32.csv",
    "age_event": "oof_age_event.csv",
    "peer": "oof_peer.csv",
    "term_identity": "oof_term_identity.csv",
    "final_catboost": "oof_final_catboost.csv",
}


def rounded_key(values: pd.Series, digits: int) -> pd.Series:
    rounded = pd.to_numeric(values, errors="coerce").round(digits)
    return rounded.map(
        lambda value: "__MISSING__" if pd.isna(value) else f"{value:.{digits}f}"
    ).astype("string")


def add_product_identity(
    train_raw: pd.DataFrame,
    other_raw: pd.DataFrame,
    train_x: pd.DataFrame,
    other_x: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add unsupervised product identities fitted from train_raw only."""
    train_x = train_x.copy()
    other_x = other_x.copy()

    train_credit_goods = train_raw["AMT_CREDIT"] / train_raw["AMT_GOODS_PRICE"].replace(0, np.nan)
    other_credit_goods = other_raw["AMT_CREDIT"] / other_raw["AMT_GOODS_PRICE"].replace(0, np.nan)
    train_credit_term = train_raw["AMT_CREDIT"] / train_raw["AMT_ANNUITY"].replace(0, np.nan)
    other_credit_term = other_raw["AMT_CREDIT"] / other_raw["AMT_ANNUITY"].replace(0, np.nan)
    train_goods_term = train_raw["AMT_GOODS_PRICE"] / train_raw["AMT_ANNUITY"].replace(0, np.nan)
    other_goods_term = other_raw["AMT_GOODS_PRICE"] / other_raw["AMT_ANNUITY"].replace(0, np.nan)

    # Numeric financing structure: values are derived from the raw columns only.
    train_x["CREDIT_GOODS_RATIO"] = train_credit_goods
    other_x["CREDIT_GOODS_RATIO"] = other_credit_goods
    train_x["CREDIT_GOODS_GAP"] = train_raw["AMT_CREDIT"] - train_raw["AMT_GOODS_PRICE"]
    other_x["CREDIT_GOODS_GAP"] = other_raw["AMT_CREDIT"] - other_raw["AMT_GOODS_PRICE"]
    train_x["CREDIT_GOODS_GAP_SHARE"] = 1.0 - (1.0 / train_credit_goods)
    other_x["CREDIT_GOODS_GAP_SHARE"] = 1.0 - (1.0 / other_credit_goods)

    identities = {
        "CREDIT_GOODS_RATIO_2DP_CAT": (rounded_key(train_credit_goods, 2), rounded_key(other_credit_goods, 2)),
        "CREDIT_GOODS_RATIO_3DP_CAT": (rounded_key(train_credit_goods, 3), rounded_key(other_credit_goods, 3)),
        "CREDIT_TERM_0DP_CAT": (rounded_key(train_credit_term, 0), rounded_key(other_credit_term, 0)),
        "GOODS_TERM_0DP_CAT": (rounded_key(train_goods_term, 0), rounded_key(other_goods_term, 0)),
    }
    term_pair_train = (
        rounded_key(train_credit_term, 0) + "|" + rounded_key(train_goods_term, 0)
    ).astype("string")
    term_pair_other = (
        rounded_key(other_credit_term, 0) + "|" + rounded_key(other_goods_term, 0)
    ).astype("string")
    identities["TERM_PRODUCT_PAIR_CAT"] = (term_pair_train, term_pair_other)

    for name, (train_key, other_key) in identities.items():
        categories = pd.Index(train_key.unique())
        train_x[name] = pd.Categorical(train_key, categories=categories)
        other_x[name] = pd.Categorical(other_key, categories=categories)
        counts = train_key.value_counts(dropna=False)
        train_x[f"{name}_FREQ_LOG"] = np.log1p(train_key.map(counts).to_numpy(dtype="float64"))
        other_x[f"{name}_FREQ_LOG"] = np.log1p(other_key.map(counts).fillna(0).to_numpy(dtype="float64"))
    return train_x, other_x


def matrices(train_raw: pd.DataFrame, other_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_x = base_features(train_raw)
    other_x = base_features(other_raw)
    train_x, other_x = add_product_identity(train_raw, other_raw, train_x, other_x)
    train_x, [other_x] = align_categories(train_x, [other_x])
    return train_x, other_x


def current_oof() -> np.ndarray:
    prediction = None
    for name, weight in CURRENT_WEIGHTS.items():
        component = pd.read_csv(OOF_DIR / OOF_FILES[name])["oof_pred"].to_numpy(dtype="float64")
        prediction = component * weight if prediction is None else prediction + component * weight
    return prediction


def screen(train: pd.DataFrame, fold_seed: int, device: str) -> tuple[np.ndarray, list[int]]:
    y = train["TARGET"].to_numpy(dtype="int8")
    oof = np.zeros(len(train), dtype="float64")
    best_iterations: list[int] = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=fold_seed)
    for fold_id, (train_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        fit_raw = train.iloc[train_idx].reset_index(drop=True)
        valid_raw = train.iloc[valid_idx].reset_index(drop=True)
        fit_x, valid_x = matrices(fit_raw, valid_raw)
        model = xgb.XGBClassifier(**xgb_parameters("term_identity", fold_id, device))
        model.fit(fit_x, y[train_idx], eval_set=[(valid_x, y[valid_idx])], verbose=False)
        oof[valid_idx] = model.predict_proba(valid_x)[:, 1]
        best_iterations.append(int(model.best_iteration))
        print(f"payment_product fold {fold_id}/5 complete; best_iteration={model.best_iteration}", flush=True)
    return oof, best_iterations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-seed", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    started = time.time()
    train = pd.read_csv(INPUT / "train.csv")
    y = train["TARGET"].to_numpy(dtype="int8")
    baseline = current_oof()
    candidate, best_iterations = screen(train, args.fold_seed, args.device)
    baseline_auc = float(roc_auc_score(y, baseline))
    candidate_auc = float(roc_auc_score(y, candidate))
    rows = []
    for weight in np.linspace(0.0, 0.30, 31):
        blend = (1.0 - weight) * baseline + weight * candidate
        rows.append({"candidate_weight": float(weight), "auc": float(roc_auc_score(y, blend))})
    best = max(rows, key=lambda row: row["auc"])
    report = {
        "experiment": "payment_product_identity",
        "fold_seed": args.fold_seed,
        "device": args.device,
        "raw_input_modified": False,
        "submission_modified": False,
        "feature_policy": "All categories and frequencies are fitted from each outer training fold only; no labels or test rows define a feature.",
        "baseline_oof_auc": baseline_auc,
        "candidate_oof_auc": candidate_auc,
        "best_blend": best,
        "best_iteration_by_fold": best_iterations,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / f"payment_product_screen_seed{args.fold_seed}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Wrote report only: {path}", flush=True)


if __name__ == "__main__":
    main()
