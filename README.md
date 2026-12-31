# Home Credit · Machine-learning research
Original feature engineering, training, evaluation and reference replay code for the GCI Global 2026 competition. The historical public result is user-reported 0.77262. The original reference is retained; the external-score imputation campaign is promising and requires full-recipe confirmation.

## Setup and reproduction
- Use Python 3.11.9 and pinned requirements. Place the original authorized competition CSV files in input/ and restore the local baseline model files, submission, base predictions and OOF archives from your private project copy. The provenance and package manifests identify their checksums.
- Run `bash run-local.sh` to verify the original assets, submission ordering, and three OOF result sets.
- `uv run --no-project --python 3.11.9 --with-requirements requirements.txt python -B -m unittest discover -s tests -v` runs the source tests.
- Use scripts/run_experiment.py and scripts/run_campaign.py with configs/p1.json and configs/expanded.json for new experiments. Training uses the configured GPU and fixed split protocol; write new outputs to runs/.
- baseline/reproduce.py restores the historical reference with the original local model artifacts. See baseline/README.md.
- Run scripts/export_showcase.py with the authorized local assets to regenerate aggregate dashboard data. Nothing from that script exposes individual applicants, IDs or predictions.

The original project explicitly excludes the 426 MB model bundle, raw rows, prediction CSVs and OOF files from version control. These assets remain intact in the private local workspace. The branch includes the model recipe, checksums, source and completed aggregate results. Historical outer validation and selection exposure mean these are not independent test estimates.

The frontend-deploy branch provides the standalone evaluation dashboard.
