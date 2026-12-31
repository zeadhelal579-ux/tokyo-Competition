# Code and Method Provenance

## Project implementation

The executable training, feature-building, validation, package-release, integrity-checking, and EDA code in `reproduce_submission.py`, `reproduction_pipeline.py`, `build_release.py`, `reports/reference_compatibility_check.py`, and `reports/create_eda.py` was created for this project with AI coding assistance. It calls standard APIs from pandas, scikit-learn, XGBoost, CatBoost, and Matplotlib. No third-party notebook or source-code block is intentionally copied into the selected reproduction path.

The archived screening scripts in this folder were project experiment code from the virtual-testing work. They are retained as historical records, not imported by the production training runner. Their result files and scope are catalogued in `reports/README.md`.

## References consulted

The project research notes record the competition and modeling references that informed method selection. The sources informed hypotheses and API use; they are not presented as sources of copied implementation code.

- Competition instructions: the official course competition README supplied with the project workspace.
- XGBoost Python API: <https://xgboost.readthedocs.io/en/stable/python/python_api.html>
- CatBoost classifier documentation: <https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier>
- Scikit-learn model-selection and ROC-AUC documentation: <https://scikit-learn.org/stable/model_selection.html> and <https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html>
- Additional research references and context: `research.md`.

## Citation statement

No verbatim third-party model-training code is identified in the selected production path. The course lecture notes say a chat-history link is not required for the competition; the implementation itself is included for review. If an external implementation is added later, its exact source URL and the affected file or section must be recorded here before delivery.
