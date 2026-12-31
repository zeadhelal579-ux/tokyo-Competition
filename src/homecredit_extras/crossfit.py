# Generate label-free learned features using matched cross-fit routing and calibration.
from __future__ import annotations

import gc
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OrdinalEncoder
from threadpoolctl import threadpool_limits

from homecredit_v8.artifacts import write_json
from .detectors import fit_detector, score_detector
from .representation import DistanceRepresentation

LOGGER = logging.getLogger(__name__)


def query_routes(raw: pd.DataFrame, seed: int, count: int = 3) -> np.ndarray:
    # IDs select a reproducible independent routing bucket, never an estimator feature.
    hashed = pd.util.hash_pandas_object(raw.SK_ID_CURR, index=False).to_numpy(np.uint64)
    return ((hashed ^ np.uint64(seed)) % np.uint64(count)).astype(int)


def group_keys(raw: pd.DataFrame) -> np.ndarray:
    income = raw.NAME_INCOME_TYPE.astype("string").fillna("__MISSING__")
    contract = raw.NAME_CONTRACT_TYPE.astype("string").fillna("__MISSING__")
    ext = raw.EXT_SOURCE_3.isna().astype(int).astype(str)
    return (contract + "|" + income + "|EXT3_MISSING=" + ext).to_numpy(str)


def percentile(score: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return (np.searchsorted(np.sort(reference), score, side="right") + .5) / (len(reference) + 1)


def anomaly_features(train: pd.DataFrame, query: pd.DataFrame, method: str,
                     folder: Path, root: Path, seed: int = 2718) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder.mkdir(parents=True, exist_ok=True)
    train = train.reset_index(drop=True)
    query = query.reset_index(drop=True)
    train_score, query_score = np.full(len(train), np.nan), np.full(len(query), np.nan)
    train_raw_score, query_raw_score = train_score.copy(), query_score.copy()
    routes = query_routes(query, seed)
    train_routes = np.full(len(train), -1)
    for part, (donors, hold) in enumerate(KFold(3, shuffle=True, random_state=seed).split(train)):
        part_folder = folder / f"part{part}"
        part_folder.mkdir(parents=True, exist_ok=True)
        detector_fit, calibration = train_test_split(donors, test_size=.1, random_state=seed + part)
        selected_query = np.flatnonzero(routes == part)
        train_routes[hold] = part
        transformer = DistanceRepresentation().fit(train.iloc[detector_fit])
        values = transformer.transform(train.iloc[detector_fit])
        cal_values = transformer.transform(train.iloc[calibration])
        hold_values = transformer.transform(train.iloc[hold])
        query_values = transformer.transform(query.iloc[selected_query]) if len(selected_query) else np.empty((0, values.shape[1]), np.float32)
        joblib.dump(transformer, part_folder / "representation.joblib", compress=3)
        model = fit_detector(values, method, seed + part, part_folder / "global", root)
        cal_score = score_detector(model, cal_values, method)
        hold_score = score_detector(model, hold_values, method)
        external_score = score_detector(model, query_values, method)
        train_raw_score[hold], query_raw_score[selected_query] = hold_score, external_score
        train_score[hold] = percentile(hold_score, cal_score)
        query_score[selected_query] = percentile(external_score, cal_score)
        np.save(part_folder / "calibration_scores.npy", cal_score)
        group_report = []
        if method == "group_isolation":
            fit_groups, cal_groups = group_keys(train.iloc[detector_fit]), group_keys(train.iloc[calibration])
            hold_groups, external_groups = group_keys(train.iloc[hold]), group_keys(query.iloc[selected_query])
            for group in sorted(set(fit_groups)):
                fit_mask, cal_mask = fit_groups == group, cal_groups == group
                if fit_mask.sum() < 1000 or cal_mask.sum() < 30:
                    continue
                group_folder = part_folder / f"group{len(group_report)}"
                group_model = fit_detector(values[fit_mask], method, seed + part, group_folder, root)
                reference = score_detector(group_model, cal_values[cal_mask], method)
                hold_mask, query_mask = hold_groups == group, external_groups == group
                train_score[hold[hold_mask]] = percentile(score_detector(group_model, hold_values[hold_mask], method), reference)
                query_score[selected_query[query_mask]] = percentile(score_detector(group_model, query_values[query_mask], method), reference)
                np.save(group_folder / "calibration_scores.npy", reference)
                group_report.append({"group": group, "fit_rows": int(fit_mask.sum()), "calibration_rows": int(cal_mask.sum())})
                del group_model
        np.savez_compressed(part_folder / "indices.npz", detector_fit_positions=detector_fit,
                            calibration_positions=calibration, hold_positions=hold, query_positions=selected_query,
                            detector_fit_ids=train.SK_ID_CURR.to_numpy()[detector_fit], hold_ids=train.SK_ID_CURR.to_numpy()[hold])
        write_json(part_folder / "report.json", {"method": method, "groups": group_report,
                   "features": transformer.columns, "missing_indicators": transformer.indicators,
                   "target_used": False, "id_used_as_estimator_feature": False})
        LOGGER.info("Extra %s crossfit=%d/3 complete", method, part + 1)
        del model, transformer, values, hold_values, query_values, cal_values
        gc.collect()
        if method == "autoencoder":
            import torch
            torch.cuda.empty_cache()
    if not np.isfinite(train_score).all() or not np.isfinite(query_score).all():
        raise ValueError("Incomplete cross-fit anomaly scores")
    np.savez_compressed(folder / "scores.npz", train_ids=train.SK_ID_CURR.to_numpy(), query_ids=query.SK_ID_CURR.to_numpy(),
                        train=train_score, query=query_score, train_raw=train_raw_score, query_raw=query_raw_score,
                        train_routes=train_routes, query_routes=routes)
    write_json(folder / "distribution.json", {
        "routing": "Each training and query row receives exactly one held-out calibrated score; query bucket uses ID hash only for routing.",
        "train_quantiles": np.quantile(train_score, [0, .01, .25, .5, .75, .99, 1]).tolist(),
        "query_quantiles": np.quantile(query_score, [0, .01, .25, .5, .75, .99, 1]).tolist(),
        "train_std": float(train_score.std()), "query_std": float(query_score.std()),
        "calibration": "Disjoint 10% of each inner donor set; preprocessing and detector fitted on remaining 90%."})
    return pd.DataFrame({method + "_CALIBRATED": train_score}), pd.DataFrame({method + "_CALIBRATED": query_score})


def raw_regression_features(raw: pd.DataFrame, target: str) -> pd.DataFrame:
    frame = raw.drop(columns=["TARGET", "SK_ID_CURR", target]).copy()
    if "DAYS_EMPLOYED" in frame:
        frame["DAYS_EMPLOYED"] = frame.DAYS_EMPLOYED.mask(frame.DAYS_EMPLOYED == 365243)
    return frame.replace([np.inf, -np.inf], np.nan)


def learned_regression(train: pd.DataFrame, query: pd.DataFrame, targets: list[str],
                       folder: Path, seed: int = 2718) -> tuple[pd.DataFrame, pd.DataFrame]:
    folder.mkdir(parents=True, exist_ok=True)
    train, query = train.reset_index(drop=True), query.reset_index(drop=True)
    train_output, query_output = {}, {}
    routes = query_routes(query, seed)
    for target in targets:
        train_prediction, query_prediction = np.full(len(train), np.nan), np.full(len(query), np.nan)
        reports = []
        for part, (donors, hold) in enumerate(KFold(3, shuffle=True, random_state=seed).split(train)):
            observed = donors[train.iloc[donors][target].notna().to_numpy()]
            fit = raw_regression_features(train.iloc[observed], target)
            numeric = fit.select_dtypes(include="number").columns.tolist()
            categorical = fit.select_dtypes(exclude="number").columns.tolist()
            encoder = ColumnTransformer([
                ("numeric", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), numeric),
                ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                 OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)), categorical),
            ])
            estimator = make_pipeline(encoder, HistGradientBoostingRegressor(
                max_iter=150, max_leaf_nodes=15, learning_rate=.05, l2_regularization=10,
                early_stopping=False, random_state=seed + part))
            selected = np.flatnonzero(routes == part)
            with threadpool_limits(limits=4):
                estimator.fit(fit, train.iloc[observed][target])
                train_prediction[hold] = estimator.predict(raw_regression_features(train.iloc[hold], target))
                if len(selected):
                    query_prediction[selected] = estimator.predict(raw_regression_features(query.iloc[selected], target))
            part_folder = folder / target / f"part{part}"
            part_folder.mkdir(parents=True, exist_ok=True)
            joblib.dump(estimator, part_folder / "model.joblib", compress=3)
            np.savez_compressed(part_folder / "indices.npz", fit_positions=observed, hold_positions=hold,
                                query_positions=selected, fit_ids=train.SK_ID_CURR.to_numpy()[observed])
            observed_hold = train.iloc[hold][target].notna().to_numpy()
            error = train.iloc[hold][target].to_numpy()[observed_hold] - train_prediction[hold][observed_hold]
            reports.append({"fit_rows": len(observed), "observed_hold_rmse": float(np.sqrt(np.mean(error ** 2))), "target_label_used": False})
        if not np.isfinite(train_prediction).all() or not np.isfinite(query_prediction).all():
            raise ValueError("Incomplete regression features")
        for raw, prediction, output in ((train, train_prediction, train_output), (query, query_prediction, query_output)):
            output[target + "_PREDICTED"] = prediction
            if target == "AMT_CREDIT":
                output["CREDIT_RESIDUAL"] = raw[target].to_numpy() - prediction
            else:
                output[target + "_FILLED"] = np.where(raw[target].isna(), prediction, raw[target])
                output[target + "_MISSING"] = raw[target].isna().to_numpy(np.int8)
        write_json(folder / target / "report.json", reports)
        LOGGER.info("Learned feature %s completed", target)
    np.savez_compressed(folder / "features.npz", train_ids=train.SK_ID_CURR.to_numpy(), query_ids=query.SK_ID_CURR.to_numpy(),
                        train=pd.DataFrame(train_output).to_numpy(), query=pd.DataFrame(query_output).to_numpy(),
                        names=np.asarray(list(train_output), dtype=str))
    return pd.DataFrame(train_output), pd.DataFrame(query_output)
