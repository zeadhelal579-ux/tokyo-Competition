# Evaluate paired OOF predictions without using test data or tuning blend weights.
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    if not np.isfinite(prediction).all() or not ((prediction >= 0) & (prediction <= 1)).all():
        raise ValueError("Invalid probabilities")
    return {
        "roc_auc": float(roc_auc_score(target, prediction)),
        "average_precision": float(average_precision_score(target, prediction)),
        "log_loss": float(log_loss(target, prediction)),
        "brier": float(brier_score_loss(target, prediction)),
    }


def auc_influence(target: np.ndarray, prediction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positive, negative = prediction[target == 1], prediction[target == 0]
    ordered_positive, ordered_negative = np.sort(positive), np.sort(negative)
    left = np.searchsorted(ordered_negative, positive, side="left")
    right = np.searchsorted(ordered_negative, positive, side="right")
    positive_influence = (left + right) / (2 * len(negative))
    left = np.searchsorted(ordered_positive, negative, side="left")
    right = np.searchsorted(ordered_positive, negative, side="right")
    negative_influence = 1 - (left + right) / (2 * len(positive))
    return positive_influence, negative_influence


def paired_comparison(target: np.ndarray, control: np.ndarray, candidate: np.ndarray, folds: np.ndarray) -> dict:
    positive_control, negative_control = auc_influence(target, control)
    positive_candidate, negative_candidate = auc_influence(target, candidate)
    positive_delta = positive_candidate - positive_control
    negative_delta = negative_candidate - negative_control
    delta = float(positive_delta.mean())
    variance = positive_delta.var(ddof=1) / len(positive_delta) + negative_delta.var(ddof=1) / len(negative_delta)
    standard_error = float(np.sqrt(variance))
    fold_deltas = [float(roc_auc_score(target[folds == fold], candidate[folds == fold]) -
                         roc_auc_score(target[folds == fold], control[folds == fold])) for fold in np.unique(folds)]
    return {
        "pooled_auc_delta": delta, "fold_deltas": fold_deltas,
        "fold_wins": int(sum(value > 0 for value in fold_deltas)),
        "paired_delong_standard_error": standard_error,
        "paired_delong_95_interval": [delta - 1.95996398454 * standard_error, delta + 1.95996398454 * standard_error],
        "uncertainty_limit": "Descriptive paired DeLong interval on reused OOF rows; ignores dependence from overlapping training sets and historical selection. Split seeds are not independent datasets.",
    }


def slice_metrics(raw: pd.DataFrame, prediction: np.ndarray) -> list[dict]:
    age = raw.DAYS_BIRTH.abs() / 365.25
    groups = {
        "sex": raw.CODE_GENDER.astype(str),
        "contract": raw.NAME_CONTRACT_TYPE.astype(str),
        "age": pd.cut(age, [0, 30, 45, 60, 120]).astype(str),
        "ext_available": raw[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].notna().astype(int).astype(str).agg("".join, axis=1),
    }
    result = []
    for family, keys in groups.items():
        for key in sorted(keys.unique()):
            mask = (keys == key).to_numpy()
            target = raw.TARGET.to_numpy()[mask]
            if len(target) < 100 or min(target.sum(), (1 - target).sum()) < 10:
                continue
            result.append({"family": family, "group": key, "rows": len(target), "positive": int(target.sum()),
                           **metrics(target, prediction[mask])})
    return result
