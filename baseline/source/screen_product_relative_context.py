"""OOF screen for loan-product features relative to applicant peer groups.

Each peer statistic is fitted from the outer training fold's raw feature values
only.  No target aggregation, test-row fitting, raw-input writing, or
submission writing occurs in this experiment.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from reproduction_pipeline import align_categories, catboost_parameters
from screen_payment_product import CURRENT_WEIGHTS, OOF_FILES
from screen_payment_product_catboost import matrices as product_matrices


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
OOF_DIR = ROOT / "output" / "oof"
REPORTS = ROOT / "reports"
GROUPS = {
    "INCOME": ["NAME_INCOME_TYPE"],
    "EDUCATION": ["NAME_EDUCATION_TYPE"],
    "OCCUPATION": ["OCCUPATION_TYPE"],
    "ORGANIZATION": ["ORGANIZATION_TYPE"],
    "OCCUPATION_ORG": ["OCCUPATION_TYPE", "ORGANIZATION_TYPE"],
}


def current_oof() -> np.ndarray:
    output = None
    for name, weight in CURRENT_WEIGHTS.items():
        values = pd.read_csv(OOF_DIR / OOF_FILES[name])["oof_pred"].to_numpy(dtype="float64")
        output = values * weight if output is None else output + values * weight
    return output


def group_key(raw: pd.DataFrame, columns: list[str]) -> pd.Series:
    data = raw[columns].astype("string").fillna("__MISSING__")
    return data.iloc[:, 0] if len(columns) == 1 else data.agg("|".join, axis=1)


def product_values(raw: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "CREDIT_TERM": raw["AMT_CREDIT"] / raw["AMT_ANNUITY"].replace(0, np.nan),
        "GOODS_TERM": raw["AMT_GOODS_PRICE"] / raw["AMT_ANNUITY"].replace(0, np.nan),
        "CREDIT_GOODS_RATIO": raw["AMT_CREDIT"] / raw["AMT_GOODS_PRICE"].replace(0, np.nan),
        "ANNUITY_INCOME_RATIO": raw["AMT_ANNUITY"] / raw["AMT_INCOME_TOTAL"].replace(0, np.nan),
    }


def add_context(fit_raw: pd.DataFrame, other_raw: pd.DataFrame, fit_x: pd.DataFrame, other_x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_x, other_x = fit_x.copy(), other_x.copy()
    fit_values, other_values = product_values(fit_raw), product_values(other_raw)
    for group_name, columns in GROUPS.items():
        fit_key, other_key = group_key(fit_raw, columns), group_key(other_raw, columns)
        counts = fit_key.value_counts(dropna=False)
        fit_x[f"PRODUCT_PEER_LOG_COUNT_{group_name}"] = np.log1p(fit_key.map(counts).to_numpy(dtype="float64") - 1.0)
        other_x[f"PRODUCT_PEER_LOG_COUNT_{group_name}"] = np.log1p(other_key.map(counts).fillna(0).to_numpy(dtype="float64"))
        for value_name, fit_value in fit_values.items():
            other_value = other_values[value_name]
            stats = pd.DataFrame({"key": fit_key.to_numpy(), "value": fit_value.to_numpy(dtype="float64")}).groupby("key", dropna=False)["value"].agg(["mean", "std"])
            mean_fit, mean_other = fit_key.map(stats["mean"]), other_key.map(stats["mean"])
            std_fit, std_other = fit_key.map(stats["std"]), other_key.map(stats["std"])
            prefix = f"PRODUCT_PEER_{group_name}_{value_name}"
            fit_x[f"{prefix}_MEAN"] = mean_fit.to_numpy(dtype="float64")
            other_x[f"{prefix}_MEAN"] = mean_other.to_numpy(dtype="float64")
            fit_x[f"{prefix}_DIFF"] = fit_value.to_numpy(dtype="float64") - mean_fit.to_numpy(dtype="float64")
            other_x[f"{prefix}_DIFF"] = other_value.to_numpy(dtype="float64") - mean_other.to_numpy(dtype="float64")
            fit_x[f"{prefix}_ZSCORE"] = (fit_value.to_numpy(dtype="float64") - mean_fit.to_numpy(dtype="float64")) / (std_fit.to_numpy(dtype="float64") + 1e-6)
            other_x[f"{prefix}_ZSCORE"] = (other_value.to_numpy(dtype="float64") - mean_other.to_numpy(dtype="float64")) / (std_other.to_numpy(dtype="float64") + 1e-6)
    return fit_x, other_x


def matrices(fit_raw: pd.DataFrame, valid_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_x, valid_x = product_matrices(fit_raw, valid_raw)
    fit_x, valid_x = add_context(fit_raw, valid_raw, fit_x, valid_x)
    fit_x, [valid_x] = align_categories(fit_x, [valid_x])
    for frame in (fit_x, valid_x):
        for column in frame.select_dtypes(exclude="number").columns:
            frame[column] = frame[column].astype("string").fillna("__MISSING__").astype(str)
    return fit_x, valid_x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-seed", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    started = time.time()
    train = pd.read_csv(INPUT / "train.csv")
    y = train["TARGET"].to_numpy(dtype="int8")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.fold_seed)
    candidate = np.zeros(len(train), dtype="float64")
    iterations: list[int] = []
    task_type = "GPU" if args.device == "cuda" else "CPU"
    for fold_id, (fit_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        fit_x, valid_x = matrices(train.iloc[fit_idx].reset_index(drop=True), train.iloc[valid_idx].reset_index(drop=True))
        categorical = fit_x.select_dtypes(exclude="number").columns.tolist()
        model = CatBoostClassifier(**catboost_parameters("cb_term", 42 + fold_id, task_type), cat_features=categorical)
        model.fit(fit_x, y[fit_idx], eval_set=(valid_x, y[valid_idx]), use_best_model=True)
        candidate[valid_idx] = model.predict_proba(valid_x)[:, 1]
        iterations.append(int(model.get_best_iteration()))
        print(f"product_relative_context fold {fold_id}/5 complete; best_iteration={iterations[-1]}", flush=True)
    baseline = current_oof()
    sweep = [{"candidate_weight": float(w), "auc": float(roc_auc_score(y, (1-w)*baseline + w*candidate))} for w in np.linspace(0.0, 0.40, 41)]
    report = {
        "experiment": "product_relative_context_catboost",
        "fold_seed": args.fold_seed,
        "device": args.device,
        "raw_input_modified": False,
        "submission_modified": False,
        "feature_policy": "Unsupervised peer means, deviations, and z-scores fitted on the corresponding outer training fold only.",
        "baseline_oof_auc": float(roc_auc_score(y, baseline)),
        "candidate_oof_auc": float(roc_auc_score(y, candidate)),
        "best_blend": max(sweep, key=lambda row: row["auc"]),
        "best_iteration_by_fold": iterations,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    path = REPORTS / f"product_relative_context_screen_seed{args.fold_seed}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Wrote report only: {path}", flush=True)


if __name__ == "__main__":
    main()
