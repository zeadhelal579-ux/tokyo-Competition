"""OOF screen: CatBoost diversity model with loan-product identity features.

The script reads only the official train CSV and stored OOF predictions.  It
never writes raw inputs or submission files; only a JSON experiment report is
created under reports/.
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

from reproduction_pipeline import add_term_identity, align_categories, base_features, catboost_parameters
from screen_payment_product import CURRENT_WEIGHTS, OOF_FILES, add_product_identity


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
OOF_DIR = ROOT / "output" / "oof"
REPORTS = ROOT / "reports"


def current_oof() -> np.ndarray:
    prediction = None
    for name, weight in CURRENT_WEIGHTS.items():
        part = pd.read_csv(OOF_DIR / OOF_FILES[name])["oof_pred"].to_numpy(dtype="float64")
        prediction = part * weight if prediction is None else prediction + part * weight
    return prediction


def matrices(fit_raw: pd.DataFrame, other_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_x = base_features(fit_raw)
    other_x = base_features(other_raw)
    fit_x, other_x = add_term_identity(fit_raw, other_raw, fit_x, other_x)
    fit_x, other_x = add_product_identity(fit_raw, other_raw, fit_x, other_x)
    fit_x, [other_x] = align_categories(fit_x, [other_x])
    for frame in (fit_x, other_x):
        for column in frame.select_dtypes(exclude="number").columns:
            frame[column] = frame[column].astype("string").fillna("__MISSING__").astype(str)
    return fit_x, other_x


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-seed", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    started = time.time()
    train = pd.read_csv(INPUT / "train.csv")
    y = train["TARGET"].to_numpy(dtype="int8")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.fold_seed)
    oof = np.zeros(len(train), dtype="float64")
    iterations: list[int] = []
    task_type = "GPU" if args.device == "cuda" else "CPU"
    for fold_id, (fit_idx, valid_idx) in enumerate(splitter.split(np.zeros(len(y)), y), start=1):
        fit_raw = train.iloc[fit_idx].reset_index(drop=True)
        valid_raw = train.iloc[valid_idx].reset_index(drop=True)
        fit_x, valid_x = matrices(fit_raw, valid_raw)
        categorical = fit_x.select_dtypes(exclude="number").columns.tolist()
        model = CatBoostClassifier(
            **catboost_parameters("cb_term", 42 + fold_id, task_type),
            cat_features=categorical,
        )
        model.fit(fit_x, y[fit_idx], eval_set=(valid_x, y[valid_idx]), use_best_model=True)
        oof[valid_idx] = model.predict_proba(valid_x)[:, 1]
        iterations.append(int(model.get_best_iteration()))
        print(f"payment_product_catboost fold {fold_id}/5 complete; best_iteration={iterations[-1]}", flush=True)
    baseline = current_oof()
    rows = []
    for weight in np.linspace(0.0, 0.40, 41):
        blend = (1.0 - weight) * baseline + weight * oof
        rows.append({"candidate_weight": float(weight), "auc": float(roc_auc_score(y, blend))})
    report = {
        "experiment": "payment_product_identity_catboost",
        "fold_seed": args.fold_seed,
        "device": args.device,
        "raw_input_modified": False,
        "submission_modified": False,
        "baseline_oof_auc": float(roc_auc_score(y, baseline)),
        "candidate_oof_auc": float(roc_auc_score(y, oof)),
        "best_blend": max(rows, key=lambda row: row["auc"]),
        "best_iteration_by_fold": iterations,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    path = REPORTS / f"payment_product_catboost_screen_seed{args.fold_seed}.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Wrote report only: {path}", flush=True)


if __name__ == "__main__":
    main()
