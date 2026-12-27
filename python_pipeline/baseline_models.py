"""Baseline scikit-learn models from ``Titanic.ipynb``."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .config import RANDOM_STATE
from .preprocessing_basic import BasicSplit


def classification_metrics(y_true: Any, y_pred: Any) -> dict[str, float]:
    """Compute accuracy, precision, recall, and F1 with safe zero-division."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def run_baseline_suite(
    split: BasicSplit,
    *,
    quick: bool = False,
    random_state: int = RANDOM_STATE,
    tune_knn: bool = True,
) -> dict[str, Any]:
    """Run KNN, tuned KNN, decision tree, random forest, SVC, and logistic regression."""
    X_train, X_test = split.X_train, split.X_test
    y_train, y_test = split.y_train, split.y_test

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    knn_pred = knn.predict(X_test)

    if tune_knn:
        param_grid = {
            "n_neighbors": [3, 5, 7] if quick else [1, 3, 5, 7, 9],
            "weights": ["uniform", "distance"],
        }
        grid_search = GridSearchCV(
            KNeighborsClassifier(),
            param_grid,
            scoring="accuracy",
            cv=3 if quick else 5,
            n_jobs=1,
        )
        grid_search.fit(X_train, y_train)
        tuned_knn = grid_search.best_estimator_
        best_params = grid_search.best_params_
        best_cv_score = float(grid_search.best_score_)
    else:
        tuned_knn = knn
        best_params = {"n_neighbors": 5, "weights": "uniform"}
        best_cv_score = float("nan")
    tuned_pred = tuned_knn.predict(X_test)

    candidate_models: dict[str, Any] = {
        "DecisionTree": DecisionTreeClassifier(random_state=random_state),
        "RandomForest": RandomForestClassifier(random_state=random_state),
        "SVC": SVC(random_state=random_state),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state),
    }

    model_results: dict[str, dict[str, Any]] = {}
    comparison_rows: list[dict[str, Any]] = []

    def add_result(name: str, model: Any, pred: Any, *, extra: dict[str, Any] | None = None) -> None:
        metrics = classification_metrics(y_test, pred)
        entry: dict[str, Any] = {
            "model": model,
            "predictions": pred,
            "metrics": metrics,
        }
        if extra:
            entry.update(extra)
        model_results[name] = entry
        comparison_rows.append({"Model": name, **metrics})

    add_result("KNN (k=5)", knn, knn_pred)
    add_result(
        "KNN (tuned)",
        tuned_knn,
        tuned_pred,
        extra={"best_params": best_params, "best_cv_score": best_cv_score},
    )

    for name, model in candidate_models.items():
        model.fit(X_train, y_train)
        add_result(name, model, model.predict(X_test))

    comparison = (
        pd.DataFrame(comparison_rows)
        .sort_values("accuracy", ascending=False)
        .reset_index(drop=True)
    )
    return {
        "split": split,
        "models": model_results,
        "comparison": comparison,
        "knn_baseline": model_results["KNN (k=5)"],
        "tuned_knn": model_results["KNN (tuned)"],
        "best_params": best_params,
        "best_cv_score": best_cv_score,
        "confusion_matrices": {
            name: pd.crosstab(
                pd.Series(y_test.to_numpy(), name="actual"),
                pd.Series(entry["predictions"], name="predicted"),
            )
            for name, entry in model_results.items()
        },
    }
