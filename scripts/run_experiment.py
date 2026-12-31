# Run a resumable v8 comparison with a frozen configuration and source provenance.
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "4")

from homecredit_v8.artifacts import environment, load_training, sha256, write_json
from homecredit_v8.training import compare_variants, run_variant


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/p1.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = (ROOT / "runs" / config["experiment_id"]).resolve()
    if not output.is_relative_to(ROOT / "runs") or output == ROOT / "runs":
        raise ValueError("Experiment output must be a child of runs")
    if config["outer_folds"] != 5 or config["variants"][0] != "control":
        raise ValueError("Campaign requires five folds and a control first")
    if set(config["variants"]) - {"control", "stable_peers"}:
        raise ValueError("Unknown feature variant")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "training.log", encoding="utf-8")])
    source_paths = [Path(__file__), *sorted((ROOT / "src/homecredit_v8").glob("*.py"))]
    manifest = {"config": config, "environment": environment(), "train_sha256": sha256(ROOT / "input/train.csv"),
                "sources": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
                "test_features_used": False}
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Configuration/source/environment changed: choose a new experiment_id")
    write_json(manifest_path, manifest)
    for path in source_paths:
        destination = output / "source" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(path, destination)
    raw = load_training(ROOT)
    try:
        for seed in config["split_seeds"]:
            for variant in config["variants"]:
                run_variant(raw, seed, variant, config, output, signature)
            compare_variants(ROOT, output, config, seed)
        write_json(output / "status.json", {"state": "complete", "split_seeds": config["split_seeds"],
                   "variants": config["variants"], "promotion": False})
    except BaseException as error:
        write_json(output / "status.json", {"state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                   "error_type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
