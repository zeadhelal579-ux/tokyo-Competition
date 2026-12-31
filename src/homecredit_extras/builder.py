# Connect extended hypotheses to the common inner/outer training boundary.
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from homecredit_v8.artifacts import write_json
from homecredit_v8.training import make_matrices
from .augment import augment


def make_extended_matrices(raw: pd.DataFrame, train_indices: np.ndarray, valid_indices: np.ndarray,
                           variant: str, config: dict, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if variant in {"control", "stable_peers"}:
        return make_matrices(raw, train_indices, valid_indices, variant, config, folder)
    train_x, valid_x = make_matrices(raw, train_indices, valid_indices, "control", config, folder)
    root = Path(__file__).resolve().parents[2]
    train_x, valid_x = augment(raw.iloc[train_indices], raw.iloc[valid_indices], train_x, valid_x,
                               variant, folder / "extra", root)
    write_json(folder / "features.json", {"names": train_x.columns.tolist(),
               "categorical": train_x.select_dtypes(exclude="number").columns.tolist(), "variant": variant})
    return train_x, valid_x
