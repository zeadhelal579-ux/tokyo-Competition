# Validate local data and write atomic, hash-bound experiment artifacts.
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_training(root: Path) -> pd.DataFrame:
    expected = json.loads((root / "baseline/recipe.json").read_text(encoding="utf-8"))["input_hashes"]["train.csv"]
    if sha256(root / "input/train.csv") != expected:
        raise ValueError("Official train hash mismatch")
    frame = pd.read_csv(root / "input/train.csv")
    if frame.shape != (171202, 34) or frame.SK_ID_CURR.duplicated().any():
        raise ValueError("Unexpected training shape or duplicate IDs")
    if not frame.TARGET.isin([0, 1]).all() or int(frame.TARGET.sum()) != 13821:
        raise ValueError("Unexpected official labels")
    numeric = frame.select_dtypes(include="number").to_numpy()
    if np.isinf(numeric).any():
        raise ValueError("Infinite raw feature")
    return frame


def environment() -> dict:
    names = ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "joblib")
    return {"python": platform.python_version(), "packages": {name: importlib.metadata.version(name) for name in names}}
