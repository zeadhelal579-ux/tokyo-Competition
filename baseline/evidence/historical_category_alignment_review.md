# Category Alignment and Reproduction Review

## Issue found

The earlier consolidated training pipeline did not preserve the historical category-code order for three XGBoost stages. Their source builder used first appearance in the full official training table (`Series.unique`) and represented missing categories with the `NA` token. The consolidated pipeline initially used pandas-sorted category order. The feature labels looked alike, but the native XGBoost category codes differed, which changed early-stopping iterations.

Affected stages: `age_employment_relations`, `credit_bureau_inquiries`, and `occupation_org`.

## Correction and audit

`reproduction_pipeline.py` now follows the historical first-appearance order and missing token for those three stages. A training-free compatibility checker compares feature values, category labels, category order, and integer codes across train, validation, and test matrices for all five folds. It also checks the selected final CatBoost feature matrices and settings. All comparisons pass; see `reference_feature_compatibility.json`.

The complete selected recipe was retrained in the pinned runtime: Python 3.11.9, NumPy 2.4.6, pandas 3.1.0, scikit-learn 1.9.1, XGBoost 3.2.0, CatBoost 1.2.10, with CUDA available. All nine XGBoost components now select the same best iterations as their historical references. The corrected run trained 100 fits in 1,356.48 seconds. Its reconstructed candidate has Spearman correlation 0.999959 and mean absolute probability difference 0.000544 compared with the saved upload; maximum difference is 0.017866. The candidate is not byte-identical and is retained separately.

## GPU repeatability limit

A second isolated run of the final CatBoost GPU component used the same pinned environment, data, folds, seeds, and parameters. Its best iterations were `[997, 1607, 1083, 718, 1002]`, compared with `[997, 1231, 1114, 718, 1002]` in the full reconstruction. Folds 2 and 3 differed, directly demonstrating GPU training nondeterminism. This evidence does not isolate the CatBoost component's exact contribution to full-stack prediction differences. Details are in `catboost_gpu_repeatability.json`. The package records seeds and exact dependency versions but does not claim bit-identical GPU predictions.

## Data and submission protection

The package's official `train.csv`, `test.csv`, and `sample_submission.csv` hashes remain equal to the recorded originals. The authoritative `submission.csv` and its byte-identical `output/submission.csv` copy remain unchanged. Retraining and compatibility checks wrote only separate candidate, report, or audit files; no competition input table was modified.

## Validation limitation

The local OOF evidence reuses the same labeled training table, and the fixed holdout is a post-selection diagnostic because earlier model exploration used cross-validation over those rows. Neither is an external estimate. Hidden test labels and the official ranking remain unavailable locally.
