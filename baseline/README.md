# Current reference reproduction package

Reference: user-reported Public ROC-AUC 0.77262. The official score is not verified by this package. The authoritative file is submission.csv, whose SHA-256 is recorded in recipe.json. This package describes the selected three-model-seed age ensemble, including its preceding direct-weight base and context stage.

## Replay saved models

From the baseline directory, use Python 3.11.9 and requirements.txt. Supply the three official CSV files in an existing input directory. The program opens them for reading and validates their hashes. Choose a NEW output directory outside input.

```powershell
python -B reproduce.py --data-dir ../input --output-dir ../runs/release_replay --mode replay
```

This reconstructs the context addition and three age seeds from 20 saved CatBoost models and the explicitly preserved base_prediction.csv. It requires that base artifact. Input row order, feature order, versions, package hashes and predicted probabilities are checked. The replay must agree with submission.csv within 1e-6. The output is a separate comparison file.

## Full retraining

```powershell
python -B reproduce.py --data-dir ../input --output-dir ../runs/release_full_retrain --mode full-retrain
```

This trains the upstream 11-component recipe with its historical seed counts, applies the fixed direct weights, and trains the 5 context and 15 age models. It does not use base_prediction.csv as model input in this mode; that file is read only for comparing the rebuilt upstream predictions. Full retraining is more expensive and uses CUDA. GPU reruns may differ; exact byte-for-byte reproduction is not promised. Full retraining of this new portable entry point has not yet been executed. Earlier project rebuilds are historical evidence only.

## Validation and provenance

Local pooled OOF AUC of the selected reference: 0.768896588 (split 0), 0.768952956 (2029), 0.768379738 (2027). All reuse training labels previously used in model selection; outer validation was also used for early stopping. These are not untouched test estimates. Evidence files describe earlier development and limitations. Files prefixed historical_ describe prior stages, not a claim that the old package matches the current submission.

All training uses supplied TARGET labels only. Applicant ID is excluded from features. Fold-level mappings use training rows; historical baseline category policies are preserved in source/reproduction_pipeline.py. No external training dataset, pseudo-labeling, or manual test prediction is used. Test rows are used for prediction only. Original implementation sources and method references are preserved in evidence/historical_code_provenance.md and evidence/historical_research.md. Package assembly and the portable runner were written in this Codex work session.

No official input CSV is bundled here. Keep input outside this package and read-only. The final scoring uses the last uploaded CSV; this package performs no upload. Export verification is recorded beside the archive after checking a clean extracted copy.
