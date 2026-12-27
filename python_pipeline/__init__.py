"""Modular Python translation of both Titanic notebooks.

Notebooks covered:
- ``Titanic.ipynb`` -> EDA, basic preprocessing, KNN grid search, decision
  tree, random forest, SVC, and logistic regression (:mod:`eda`,
  :mod:`preprocessing_basic`, :mod:`baseline_models`).
- ``Notebook/enhanced.ipynb`` -> advanced feature engineering, KNN imputation,
  XGBoost/LightGBM/CatBoost/scikit-learn models, voting/stacking ensembles,
  ROC/threshold analysis, and submission tables (:mod:`enhanced_features`,
  :mod:`enhanced_models`).

Existing notebooks and output files are never modified; new files are written
only when an explicit ``--output-dir`` is passed.
"""

__all__ = [
    "config",
    "data_loading",
    "preprocessing_basic",
    "eda",
    "baseline_models",
    "enhanced_features",
    "enhanced_models",
    "pipeline",
]
