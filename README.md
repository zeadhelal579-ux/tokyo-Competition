# Tokyo Competition | Home Credit Default Risk

A machine-learning research project for the GCI Global 2026 competition. The objective is to rank historical credit default outcomes using a CatBoost-based ensemble and engineered context and age features, evaluated with ROC-AUC.

## Highlights

- 171,202 labeled training rows, 61,500 submission rows, and 32 raw predictive features.
- Twenty saved CatBoost models in the original context and age ensemble; recorded direct weights and reproducibility checksums.
- Three split seeds and five outer folds per split with a separate inner validation protocol for v8.
- Public score **0.77262** (user-reported); reference local OOF ROC-AUC **0.768953** on split seed 2029.
- 36 completed paired comparisons of feature/model variants, including repeat comparison of external-score imputation. The historical submission remains the selected reference.
- Complete interactive research dashboard showing aggregate ROC curves, fold results, experiment filters, ranking capacity, missingness, pipeline and CSV export.

## Branches

| Branch | Contents |
|---|---|
| [frontend](../../tree/frontend) | Research dashboard source and aggregate data |
| [frontend-deploy](../../tree/frontend-deploy) | Complete static client showcase for Vercel |
| [ai](../../tree/ai) | Original Python model code, training and reproduction pipelines, configurations, aggregate evaluation reports and artifact checksums |

The original project is a standalone Python research pipeline. It does not require a web API for the dashboard.

## Deploy on Vercel

Import the repository and choose **frontend-deploy**, framework **Other**, root **.**, output **public**. Leave build/install commands and environment variables empty. Explore the Overview, Experiments, Validation explorer and Dataset & pipeline views.

## Local research workflow

Use Python 3.11.9 and uv. Restore your authorized competition inputs and original local model/OOF artifacts, then run `bash run-local.sh` in the AI branch. This verifies the assets and OOF without retraining. Read the AI branch instructions for running new experiments or replaying the historical reference.

Private competition rows, identifiers, individual predictions, and the original locally stored model bundles are excluded by the project's version-control settings. The dashboard exports only aggregate metrics. Public score and historical OOF are research results, with prior selection exposure.
