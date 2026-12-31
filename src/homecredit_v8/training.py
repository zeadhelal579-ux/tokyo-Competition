# Select rounds on inner data, refit outer training, and checkpoint every fold.
from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path
from collections.abc import Callable

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split

from .artifacts import sha256, write_json
from .evaluation import metrics, paired_comparison, slice_metrics
from .features import ContextFeatures

LOGGER = logging.getLogger(__name__)
MatrixBuilder = Callable[[pd.DataFrame, np.ndarray, np.ndarray, str, dict, Path], tuple[pd.DataFrame, pd.DataFrame]]


def split_indices(target: np.ndarray, split_seed: int, config: dict) -> list[tuple[np.ndarray, ...]]:
    result = []
    splitter = StratifiedKFold(config["outer_folds"], shuffle=True, random_state=split_seed)
    for outer_train, outer_valid in splitter.split(np.zeros(len(target)), target):
        inner_train, inner_valid = train_test_split(
            outer_train, test_size=config["inner_fraction"], stratify=target[outer_train], random_state=config["inner_seed"]
        )
        if np.intersect1d(inner_train, inner_valid).size or np.intersect1d(outer_train, outer_valid).size:
            raise ValueError("Overlapping train/validation indices")
        result.append((outer_train, outer_valid, inner_train, inner_valid))
    return result


def model_parameters(config: dict) -> dict:
    result = {
        "iterations": config["iterations"], "learning_rate": config["learning_rate"], "depth": config["depth"],
        "loss_function": "Logloss", "eval_metric": "AUC:hints=skip_train~false",
        "random_seed": config["model_seed"], "task_type": config["device"], "l2_leaf_reg": 5.0,
        "random_strength": .3, "border_count": 128, "allow_writing_files": False,
        "verbose": False, "thread_count": 4,
    }
    if config["device"] == "GPU":
        result["devices"] = "0"
    return result


def make_matrices(raw: pd.DataFrame, train_indices: np.ndarray, valid_indices: np.ndarray,
                  variant: str, config: dict, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    transformer = ContextFeatures(stable_peers=variant == "stable_peers", smoothing=config["smoothing"])
    train_x = transformer.fit_transform(raw.iloc[train_indices])
    valid_x = transformer.transform(raw.iloc[valid_indices])
    write_json(folder / "preprocessing.json", transformer.state)
    write_json(folder / "features.json", {"names": train_x.columns.tolist(), "categorical": train_x.select_dtypes(exclude="number").columns.tolist()})
    return train_x, valid_x


def fit_fold(raw: pd.DataFrame, indices: tuple[np.ndarray, ...], variant: str,
             config: dict, folder: Path, signature: str, *, matrix_builder: MatrixBuilder = make_matrices) -> dict:
    marker = folder / "complete.json"
    if marker.exists():
        complete = json.loads(marker.read_text(encoding="utf-8"))
        if complete["signature"] != signature or any(sha256(folder / name) != digest for name, digest in complete["files"].items()):
            raise ValueError("Completed fold provenance mismatch")
        LOGGER.info("Reuse completed %s", folder.relative_to(folder.parents[2]))
        return json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    started = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    outer_train, outer_valid, inner_train, inner_valid = indices
    target = raw.TARGET.to_numpy()
    np.savez_compressed(folder / "indices.npz", train_idx=outer_train, valid_idx=outer_valid,
                        inner_train_idx=inner_train, inner_valid_idx=inner_valid,
                        train_ids=raw.SK_ID_CURR.to_numpy()[outer_train], valid_ids=raw.SK_ID_CURR.to_numpy()[outer_valid],
                        train_target=target[outer_train], valid_target=target[outer_valid])
    parameters = model_parameters(config)
    LOGGER.info("Inner selection %s", folder.relative_to(folder.parents[2]))
    inner_x, inner_z = matrix_builder(raw, inner_train, inner_valid, variant, config, folder / "inner")
    selector = CatBoostClassifier(**parameters, cat_features=inner_x.select_dtypes(exclude="number").columns.tolist())
    selector.fit(inner_x, target[inner_train], eval_set=(inner_z, target[inner_valid]),
                 early_stopping_rounds=config["patience"], use_best_model=True)
    rounds = int(selector.get_best_iteration()) + 1
    if rounds < 1:
        raise RuntimeError("No valid selected iteration")
    selector.save_model(str(folder / "inner/model.cbm"))
    write_json(folder / "inner/learning_curves.json", selector.get_evals_result())
    write_json(folder / "inner/selection.json", {"rounds": rounds, "parameters": parameters,
               "validation": metrics(target[inner_valid], selector.predict_proba(inner_z)[:, 1])})
    del selector, inner_x, inner_z
    gc.collect()
    LOGGER.info("Outer refit %s rounds=%d", folder.relative_to(folder.parents[2]), rounds)
    train_x, valid_x = matrix_builder(raw, outer_train, outer_valid, variant, config, folder / "outer")
    parameters["iterations"] = rounds
    model = CatBoostClassifier(**parameters, cat_features=train_x.select_dtypes(exclude="number").columns.tolist())
    model.fit(train_x, target[outer_train])
    prediction = model.predict_proba(valid_x)[:, 1]
    model.save_model(str(folder / "outer/model.cbm"))
    write_json(folder / "outer/learning_curves.json", model.get_evals_result())
    np.savez_compressed(folder / "predictions.npz", indices=outer_valid, ids=raw.SK_ID_CURR.to_numpy()[outer_valid],
                        target=target[outer_valid], prediction=prediction)
    report = {"metrics": metrics(target[outer_valid], prediction), "rounds": rounds,
              "seconds": time.perf_counter() - started, "features": len(train_x.columns), "parameters": parameters,
              "protocol": "inner training preprocessing + inner early stopping, fresh outer preprocessing/refit with fixed rounds; outer labels only used for reporting"}
    write_json(folder / "metrics.json", report)
    artifacts = {str(path.relative_to(folder)): sha256(path) for path in folder.rglob("*") if path.is_file()}
    write_json(marker, {"signature": signature, "files": artifacts})
    LOGGER.info("Completed %s AUC=%.8f seconds=%.1f", folder.relative_to(folder.parents[2]), report["metrics"]["roc_auc"], report["seconds"])
    del model, train_x, valid_x
    gc.collect()
    return report


def run_variant(raw: pd.DataFrame, seed: int, variant: str, config: dict, output: Path, signature: str,
                *, matrix_builder: MatrixBuilder = make_matrices) -> dict:
    target = raw.TARGET.to_numpy()
    prediction = np.full(len(raw), np.nan)
    fold_ids = np.zeros(len(raw), dtype=np.int8)
    fold_reports = []
    variant_folder = output / variant / f"split{seed}"
    for number, indices in enumerate(split_indices(target, seed, config), 1):
        folder = variant_folder / f"fold{number}"
        report = fit_fold(raw, indices, variant, config, folder, signature, matrix_builder=matrix_builder)
        with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
            if not np.array_equal(saved["indices"], indices[1]) or not np.array_equal(saved["ids"], raw.SK_ID_CURR.to_numpy()[indices[1]]):
                raise ValueError("Saved fold alignment mismatch")
            prediction[indices[1]] = saved["prediction"]
        fold_ids[indices[1]] = number
        fold_reports.append(report)
        write_json(output / "status.json", {"state": "running", "variant": variant, "split_seed": seed,
                   "completed_folds": number, "total_folds": config["outer_folds"]})
    np.savez_compressed(variant_folder / "oof.npz", ids=raw.SK_ID_CURR.to_numpy(), target=target,
                        fold=fold_ids, prediction=prediction)
    report = {"variant": variant, "split_seed": seed, "model_seed": config["model_seed"],
              "pooled": metrics(target, prediction), "mean_fold_auc": float(np.mean([item["metrics"]["roc_auc"] for item in fold_reports])),
              "folds": fold_reports, "slices": slice_metrics(raw, prediction)}
    write_json(variant_folder / "result.json", report)
    LOGGER.info("OOF %s split=%d AUC=%.9f", variant, seed, report["pooled"]["roc_auc"])
    return report


def compare_variants(root: Path, output: Path, config: dict, seed: int) -> dict:
    with np.load(output / "control" / f"split{seed}/oof.npz", allow_pickle=False) as saved:
        target, control, folds, ids = (saved[key] for key in ("target", "prediction", "fold", "ids"))
    with np.load(root / f"baseline/oof/reference_oof_seed{seed}.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["ids"], ids) or not np.array_equal(saved["target"], target):
            raise ValueError("Historical OOF alignment mismatch")
        historical = saved["reference"].copy()
    report = {}
    weight = config["historical_blend_weight"]
    for variant in config["variants"]:
        if variant == "control":
            continue
        with np.load(output / variant / f"split{seed}/oof.npz", allow_pickle=False) as saved:
            if not np.array_equal(saved["ids"], ids) or not np.array_equal(saved["fold"], folds):
                raise ValueError("Candidate OOF alignment mismatch")
            candidate = saved["prediction"].copy()
        report[variant] = {
            "paired": paired_comparison(target, control, candidate, folds),
            "historical_fixed_weight_diagnostic": {
                "weight": weight, "control_blend": metrics(target, (1 - weight) * historical + weight * control),
                "candidate_blend": metrics(target, (1 - weight) * historical + weight * candidate),
                "caveat": "Contains historical outer-early-stopped predictions and selection exposure; not a nested full-stack evaluation.",
            },
            "promotion": False,
        }
    write_json(output / f"comparison_seed{seed}.json", report)
    return report
