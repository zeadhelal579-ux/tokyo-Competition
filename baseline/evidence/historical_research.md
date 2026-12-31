# Competition Research and Method Notes

## Local data boundary

The package contains the three competition-provided files: `train.csv`, `test.csv`, and `sample_submission.csv`. The richer original Home Credit Default Risk data historically included bureau, previous-application, and payment-history tables, but those tables are not part of this competition package. No external tables were downloaded or joined.

Historical high-ranking solutions to the original Kaggle competition used many models and relational tables. Their scores are not comparable to this course competition's local OOF measurements or its available feature set. The public Kaggle result is cited as historical context only.

## Current selected candidate

The saved selected candidate was built as a 60% upstream term-identity prediction artifact plus 40% five-fold CatBoost predictions. The package now includes code to rebuild every selected stage of that stack from the official labeled training table; the historical probability artifact is retained only for comparison. Across two stratified five-fold split seeds, the selected blend achieved mean OOF ROC-AUC 0.768265, with improvements of +0.000864 and +0.000971 over the corresponding prior candidates and all five folds improved on each split. This is training-data validation, not a hidden-test or leaderboard result. The previous 75/25 XGBoost/CatBoost package recipe and its 0.765676 validation score have been superseded.

Term identity and frequency features were useful because ratios such as amount divided by annuity express loan duration and can expose product structure to the model. Term frequencies and the final term-identity categories are fit only from each training fold. Earlier baseline and multi-feature stages use categorical vocabularies from the official training table, matching the recorded builders; those vocabularies never use test rows or target-derived statistics. CatBoost adds a complementary ranking signal to the stronger upstream artifact, even though its standalone OOF result is lower. The complete measured comparison and caveats are in `final_candidate_evidence.md`; `experiments_log_en.csv` contains the broader experiment ledger.

## Model families considered

- **XGBoost and CatBoost:** Boosted trees were the strongest practical model family in the recorded project runs. The latest selected blend uses CatBoost as a complementary component.
- **LightGBM:** Screened as an alternative; the recorded comparison did not justify replacing the current candidate.
- **WOE logistic scorecard:** Evaluated as a transparent credit-scoring baseline. It was useful as a model comparison but its tested blends did not improve OOF AUC.
- **KNN, TabM-mini, and pairwise XGBoost ranking:** Screened as sources of model diversity or direct-ranking optimization. The performed checks did not justify promotion. The TabM result was one-fold only, with no completed same-fold baseline comparison and a CPU-only PyTorch environment.
- **Ensembling:** OOF-aligned blend weights were checked on two different stratified split seeds. A fixed 40% CatBoost weight was chosen from those training-only comparisons. No test labels or leaderboard feedback informed the weight.

## Validation and leakage safeguards

The selected blend was evaluated with five-fold stratified cross-validation on split seeds 0 and 2029. Validation labels are used for fold evaluation and early stopping, but not to build fold-specific term-frequency or peer-statistic features. Those features are calculated from the corresponding training portion and applied to validation and prediction rows. Supervised encodings and peer-statistic ideas were screened with cross-fitting or training-fold-only calculations; only the recorded selected feature blocks are included in the complete recipe.

No external data, pseudo-labeling, manual test labels, or test-fitted group statistics are used. The test table is only transformed and scored after fitting each fold model. The reproduction script checks the packaged official input hashes before training. A fixed 20% training-row holdout diagnostic is available, but it is post-selection because earlier feature and recipe exploration used cross-validation over the same training table.

## Competition and course notes

The course competition evaluates predicted probabilities with ROC-AUC; the numeric score does not depend on a fixed 0.5 threshold. Keep rows in sample-submission order. The final leaderboard uses hidden outcomes, so local OOF scores are estimates only. The course materials request reproducible code for submitted predictions; this package includes the selected CSV, notebook, complete training stack, a fixed safe-output reproduction script, and a separate holdout diagnostic command.

## Sources consulted

- Original Home Credit competition leaderboard: https://www.kaggle.com/competitions/home-credit-default-risk/leaderboard
- Historical solution repository: https://github.com/js-aguiar/home-credit-default-competition
- Official TabM implementation: https://github.com/yandex-research/tabm
- TabM paper (ICLR 2025): https://openreview.net/pdf?id=Sd4wYYOhmY
- Original competition data description: https://www.kaggle.com/c/home-credit-default-risk/data

These sources informed model and feature hypotheses. The selected result and all experiment decisions are based on the local competition files and recorded validation runs, not on the cited external scores.
