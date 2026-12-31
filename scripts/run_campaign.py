# Execute ordered v8 hypotheses sequentially and preserve complete experiment coverage.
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

import numpy as np
from homecredit_v8.artifacts import environment, load_training, sha256, write_json
from homecredit_v8.evaluation import metrics, paired_comparison
from homecredit_v8.training import run_variant
from homecredit_extras.augment import VARIANTS
from homecredit_extras.builder import make_extended_matrices

LOGGER = logging.getLogger(__name__)


def verified_p1(config: dict) -> Path:
    folder = (ROOT / config["p1_run"]).resolve()
    if not folder.is_relative_to(ROOT / "runs"):
        raise ValueError("P1 reference must be local to runs")
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if status["state"] != "complete":
        raise ValueError("Complete P1 before starting the expanded campaign")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    keys = ("outer_folds", "inner_seed", "inner_fraction", "model_seed", "iterations", "patience", "learning_rate", "depth", "device", "smoothing")
    if any(config[key] != manifest["config"][key] for key in keys):
        raise ValueError("P1 control settings differ")
    if manifest["sources"]["src\\homecredit_v8\\features.py"] != sha256(ROOT / "src/homecredit_v8/features.py"):
        raise ValueError("Control preprocessing changed")
    if manifest["train_sha256"] != sha256(ROOT / "input/train.csv") or manifest["environment"] != environment():
        raise ValueError("P1 data/environment differs")
    for marker in folder.glob("*/split0/fold*/complete.json"):
        record = json.loads(marker.read_text(encoding="utf-8"))
        for name, digest in record["files"].items():
            if sha256(marker.parent / name) != digest:
                raise ValueError("P1 artifact hash mismatch")
    return folder


def load_oof(folder: Path) -> dict[str, np.ndarray]:
    with np.load(folder / "oof.npz", allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def compare(root: Path, control_folder: Path, candidate_folder: Path, seed: int, weight: float) -> dict:
    control, candidate = load_oof(control_folder), load_oof(candidate_folder)
    for key in ("ids", "target", "fold"):
        if not np.array_equal(control[key], candidate[key]):
            raise ValueError("Paired OOF alignment mismatch")
    with np.load(root / f"baseline/oof/reference_oof_seed{seed}.npz", allow_pickle=False) as saved:
        if not np.array_equal(saved["ids"], control["ids"]):
            raise ValueError("Historical OOF alignment mismatch")
        historical = saved["reference"].copy()
    target = control["target"]
    return {
        "control": metrics(target, control["prediction"]), "candidate": metrics(target, candidate["prediction"]),
        "paired": paired_comparison(target, control["prediction"], candidate["prediction"], control["fold"]),
        "historical_diagnostic": {
            "weight": weight, "control_blend": metrics(target, (1 - weight) * historical + weight * control["prediction"]),
            "candidate_blend": metrics(target, (1 - weight) * historical + weight * candidate["prediction"]),
            "fully_nested_stack": False,
        }, "promotion": False,
    }


def prepare_manifest(config: dict, output: Path, p1: Path) -> str:
    source_paths = [Path(__file__), *sorted((ROOT / "src/homecredit_v8").glob("*.py")),
                    *sorted((ROOT / "src/homecredit_extras").glob("*.py"))]
    manifest = {"config": config, "environment": environment(), "train_sha256": sha256(ROOT / "input/train.csv"),
                "sources": {str(path.relative_to(ROOT)): sha256(path) for path in source_paths},
                "p1_manifest_sha256": sha256(p1 / "manifest.json"),
                "p1_oof": {f"{variant}/split0": sha256(p1 / variant / "split0/oof.npz") for variant in ("control", "stable_peers")},
                "test_features_used": False}
    path = output / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Source/config/environment changed; choose a fresh experiment_id")
    write_json(path, manifest)
    for source in source_paths:
        destination = output / "source" / source.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(source, destination)
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def write_summary(output: Path, results: dict, *, complete: bool) -> None:
    lines = ["# v8 campaign results", "", "Primary metric: ROC-AUC. Historical selection exposure remains.", "",
             "| Hypothesis | Split | Control AUC | Candidate AUC | Paired delta | Fold wins |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for variant, by_seed in results.items():
        for seed, report in by_seed.items():
            lines.append(f"| {variant} | {seed} | {report['control']['roc_auc']:.9f} | {report['candidate']['roc_auc']:.9f} | {report['paired']['pooled_auc_delta']:+.9f} | {report['paired']['fold_wins']}/5 |")
    lines += ["", f"Campaign complete: {complete}. Reference promotion: false.",
              "A promising component still needs repeat/full-recipe comparison before replacing the historical submission."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "results.json", results)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/expanded.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["outer_folds"] != 5 or config["split_seeds"] != [0, 2029, 2027]:
        raise ValueError("Expected full five-fold priority campaign with three prescribed split seeds")
    if set(config["variants"]) - (set(VARIANTS) | {"stable_peers"}):
        raise ValueError("Unknown campaign hypothesis")
    p1 = verified_p1(config)
    output = (ROOT / "runs" / config["experiment_id"]).resolve()
    if not output.is_relative_to(ROOT / "runs") or output == ROOT / "runs":
        raise ValueError("Campaign output must be inside runs")
    output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output / "training.log", encoding="utf-8")])
    signature = prepare_manifest(config, output, p1)
    raw = load_training(ROOT)
    results: dict = {}
    try:
        for seed in config["split_seeds"]:
            control_folder = p1 / "control/split0" if seed == 0 else output / "control" / f"split{seed}"
            if seed != 0:
                run_variant(raw, seed, "control", config, output, signature, matrix_builder=make_extended_matrices)
            selected = config["variants"] if seed == 0 else [variant for variant in config["variants"]
                       if variant in config["mandatory_three_splits"] or results[variant]["0"]["paired"]["pooled_auc_delta"] > 0]
            for variant in selected:
                candidate_folder = output / variant / f"split{seed}"
                if variant == "stable_peers" and seed == 0:
                    candidate_folder = p1 / "stable_peers/split0"
                else:
                    settings = dict(config)
                    if variant == "catboost_slow":
                        settings.update(iterations=4000, learning_rate=.025)
                    run_variant(raw, seed, variant, settings, output, signature, matrix_builder=make_extended_matrices)
                report = compare(ROOT, control_folder, candidate_folder, seed, config["historical_blend_weight"])
                results.setdefault(variant, {})[str(seed)] = report
                write_json(output / variant / f"comparison_seed{seed}.json", report)
                write_summary(output, results, complete=False)
                LOGGER.info("COMPARISON %s split=%d paired_delta=%+.9f", variant, seed, report["paired"]["pooled_auc_delta"])
        gate_passes = [variant for variant, values in results.items() if len(values) == 3
                       and all(item["paired"]["pooled_auc_delta"] > 0 for item in values.values())
                       and values["0"]["paired"]["paired_delong_95_interval"][0] > 0]
        write_summary(output, results, complete=True)
        write_json(output / "status.json", {"state": "complete", "promotion": False, "component_gate_passes": gate_passes,
                   "next": "Repeat promising component fits and reevaluate the full recipe if any pass; otherwise retain baseline."})
    except BaseException as error:
        write_json(output / "status.json", {"state": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                   "error_type": type(error).__name__, "message": str(error)})
        raise


if __name__ == "__main__":
    main()
