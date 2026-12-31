# Train anomaly detectors and score held-out rows with persisted models.
from __future__ import annotations

import gc
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

from homecredit_v8.artifacts import write_json


def fit_detector(values: np.ndarray, method: str, seed: int, folder: Path, root: Path) -> object:
    folder.mkdir(parents=True, exist_ok=True)
    if method == "autoencoder":
        return fit_autoencoder(values, seed, folder, root)
    if method in {"isolation", "group_isolation"}:
        model = IsolationForest(n_estimators=300, max_samples=min(2048, len(values)), random_state=seed, n_jobs=4)
    elif method == "ocsvm":
        subset = np.random.default_rng(seed).choice(len(values), min(8000, len(values)), replace=False)
        np.save(folder / "subsample_positions.npy", subset)
        values = values[subset]
        model = OneClassSVM(nu=.05, kernel="rbf", gamma="scale", cache_size=512)
    elif method == "kmeans":
        model = MiniBatchKMeans(n_clusters=8, batch_size=2048, n_init=3, random_state=seed)
    else:
        raise ValueError(f"Unknown detector: {method}")
    with threadpool_limits(limits=4):
        model.fit(values)
    if method == "kmeans":
        labels = model.predict(values)
        distance = np.linalg.norm(values - model.cluster_centers_[labels], axis=1)
        scale = np.asarray([max(float(np.median(distance[labels == group])), 1e-6) if (labels == group).any() else 1. for group in range(8)])
        model = (model, scale)
    joblib.dump(model, folder / "detector.joblib", compress=3)
    return model


def score_detector(model: object, values: np.ndarray, method: str) -> np.ndarray:
    if not len(values):
        return np.empty(0)
    if method == "autoencoder":
        return score_autoencoder(model, values)
    with threadpool_limits(limits=4):
        if method == "kmeans":
            estimator, scale = model
            labels = estimator.predict(values)
            return np.linalg.norm(values - estimator.cluster_centers_[labels], axis=1) / scale[labels]
        return -model.score_samples(values)


def fit_autoencoder(values: np.ndarray, seed: int, folder: Path, root: Path) -> object:
    runtime = root / "runtime/torch_gpu"
    if str(runtime) not in sys.path:
        sys.path.insert(0, str(runtime))
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.nn.Sequential(torch.nn.Linear(values.shape[1], 32), torch.nn.ReLU(),
                                torch.nn.Linear(32, 8), torch.nn.ReLU(), torch.nn.Linear(8, 32),
                                torch.nn.ReLU(), torch.nn.Linear(32, values.shape[1])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    data = torch.tensor(values, dtype=torch.float32, device=device)
    curves = []
    for epoch in range(25):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(values))
        losses = []
        for start in range(0, len(order), 1024):
            batch = data[order[start:start + 1024]]
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch) - batch).square().mean()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
        curves.append(float(torch.stack(losses).mean().cpu()))
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": 25,
                "seed": seed, "features": values.shape[1], "loss": curves[-1]}, folder / "autoencoder.pt")
    write_json(folder / "training.json", {"epochs": 25, "epoch_selection": "fixed before ROC-AUC evaluation",
               "loss": curves, "device": device, "torch": torch.__version__})
    model.eval()
    del data, optimizer
    gc.collect()
    return model


def score_autoencoder(model: object, values: np.ndarray) -> np.ndarray:
    import torch

    device = next(model.parameters()).device
    result = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(values), 4096):
            batch = torch.tensor(values[start:start + 4096], dtype=torch.float32, device=device)
            result.append((model(batch) - batch).square().mean(dim=1).cpu().numpy())
    return np.concatenate(result).astype(float)
