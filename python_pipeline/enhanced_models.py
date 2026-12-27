"""Advanced models and ensembles from ``Notebook/enhanced.ipynb``."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
)

from .baseline_models import classification_metrics
from .config import RANDOM_STATE
from .eda import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_curves,
)
from .enhanced_features import EnhancedDataset


def _try_import(module_name: str):
    try:
        return importlib.import_module(module_name)
    except ImportError:
        return None


def _positive_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        raise TypeError(f"{type(model).__name__} does not expose predict_proba().")
    probabilities = np.asarray(model.predict_proba(X))
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("predict_proba() must return two columns for binary survival.")
    return probabilities[:, 1]


def _fit_with_fallback(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    eval_set: Optional[tuple[pd.DataFrame, pd.Series]] = None,
    fit_kwargs: Optional[dict[str, Any]] = None,
) -> Any:
    """Fit a booster, tolerating version-specific eval_set arguments."""
    kwargs = dict(fit_kwargs or {})
    if eval_set is not None:
        kwargs["eval_set"] = [eval_set]
    try:
        model.fit(X_train, y_train, **kwargs)
    except Exception:
        # CatBoost/XGBoost/LightGBM versions differ on eval_set/verbose kwargs.
        model.fit(X_train, y_train)
    return model


def build_and_evaluate_models(
    dataset: EnhancedDataset,
    *,
    quick: bool = False,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Train the notebook's validation models and soft-voting ensemble."""
    X_train, y_train = dataset.X_train, dataset.y_train
    X_val, y_val = dataset.X_val, dataset.y_val
    models: dict[str, Any] = {}

    xgb = _try_import("xgboost")
    if xgb is not None:
        xgb_model = xgb.XGBClassifier(
            n_estimators=100 if quick else 300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            eval_metric="logloss",
        )
        models["XGBoost"] = _fit_with_fallback(
            xgb_model,
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            fit_kwargs={"verbose": False},
        )

    lgb = _try_import("lightgbm")
    if lgb is not None:
        lgb_model = lgb.LGBMClassifier(
            n_estimators=100 if quick else 300,
            max_depth=7,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )
        models["LightGBM"] = _fit_with_fallback(
            lgb_model, X_train, y_train, eval_set=(X_val, y_val)
        )

    catboost = _try_import("catboost")
    if catboost is not None:
        cat_model = catboost.CatBoostClassifier(
            iterations=100 if quick else 300,
            depth=6,
            learning_rate=0.05,
            random_state=random_state,
            verbose=False,
            allow_writing_files=False,
        )
        models["CatBoost"] = _fit_with_fallback(
            cat_model, X_train, y_train, eval_set=(X_val, y_val)
        )

    gb_model = GradientBoostingClassifier(
        n_estimators=100 if quick else 200,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        random_state=random_state,
    )
    gb_model.fit(X_train, y_train)
    models["GradientBoosting"] = gb_model

    rf_model = RandomForestClassifier(
        n_estimators=100 if quick else 200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    models["RandomForest"] = rf_model

    if len(models) >= 2:
        ensemble = VotingClassifier(
            estimators=list(models.items()), voting="soft"
        )
        ensemble.fit(X_train, y_train)
    else:  # pragma: no cover - sklearn models above always populate >=2
        ensemble = next(iter(models.values()))

    validation: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for name, model in [*models.items(), ("Voting Ensemble", ensemble)]:
        pred = np.asarray(model.predict(X_val)).astype(int)
        proba = _positive_proba(model, X_val)
        metrics = classification_metrics(y_val, pred)
        validation[name] = {
            "model": model,
            "predictions": pred,
            "probabilities": proba,
            **metrics,
        }
        rows.append({"Model": name, **metrics})

    comparison = pd.DataFrame(rows).sort_values("accuracy", ascending=False).reset_index(drop=True)
    return {"models": models, "ensemble": ensemble, "validation": validation, "comparison": comparison}


def cross_validate_models(
    models: dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    *,
    quick: bool = False,
    random_state: int = RANDOM_STATE,
) -> dict[str, list[float]]:
    """Run stratified k-fold cross-validation and return scores by model."""
    cv = StratifiedKFold(
        n_splits=3 if quick else 5, shuffle=True, random_state=random_state
    )
    results: dict[str, list[float]] = {}
    for name, model in models.items():
        try:
            scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=1)
            results[name] = [float(score) for score in scores]
        except Exception as exc:  # version-specific estimator clone/fit failures
            results[name] = []
            print(f"Cross-validation skipped for {name}: {exc}")
    return results


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    quick: bool = False,
    random_state: int = RANDOM_STATE,
):
    """Grid-search XGBoost hyperparameters if xgboost is installed."""
    xgb = _try_import("xgboost")
    if xgb is None:
        return None
    if quick:
        param_grid = {
            "max_depth": [4, 5],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.8, 0.9],
            "colsample_bytree": [0.8],
        }
    else:
        param_grid = {
            "max_depth": [4, 5, 6],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
        }
    grid_search = GridSearchCV(
        xgb.XGBClassifier(
            n_estimators=100 if quick else 300,
            random_state=random_state,
            eval_metric="logloss",
        ),
        param_grid,
        cv=3 if quick else 5,
        scoring="accuracy",
        n_jobs=1,
    )
    grid_search.fit(X_train, y_train)
    return grid_search


def retrain_final_models(
    dataset: EnhancedDataset,
    *,
    best_xgb_params: Optional[dict[str, Any]] = None,
    quick: bool = False,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Retrain final boosters/fallback models on all labeled data."""
    X_full, y_full = dataset.X_full, dataset.y_full
    finals: dict[str, Any] = {}

    xgb = _try_import("xgboost")
    if xgb is not None:
        params = dict(best_xgb_params or {})
        params.setdefault("max_depth", 5)
        params.setdefault("learning_rate", 0.05)
        params.setdefault("subsample", 0.8)
        params.setdefault("colsample_bytree", 0.8)
        params.setdefault("n_estimators", 150 if quick else 400)
        params.setdefault("random_state", random_state)
        params.setdefault("eval_metric", "logloss")
        model = xgb.XGBClassifier(n_jobs=-1, **params)
        model.fit(X_full, y_full)
        finals["XGBoost"] = model

    lgb = _try_import("lightgbm")
    if lgb is not None:
        model = lgb.LGBMClassifier(
            n_estimators=150 if quick else 400,
            max_depth=7,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(X_full, y_full)
        finals["LightGBM"] = model

    catboost = _try_import("catboost")
    if catboost is not None:
        model = catboost.CatBoostClassifier(
            iterations=150 if quick else 400,
            depth=6,
            learning_rate=0.05,
            random_state=random_state,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(X_full, y_full)
        finals["CatBoost"] = model

    if not finals:
        gb_model = GradientBoostingClassifier(
            n_estimators=100 if quick else 200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            random_state=random_state,
        ).fit(X_full, y_full)
        rf_model = RandomForestClassifier(
            n_estimators=100 if quick else 200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1,
        ).fit(X_full, y_full)
        finals["GradientBoosting"] = gb_model
        finals["RandomForest"] = rf_model
    return finals


def ensemble_probability(models: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Average positive-class probabilities over final models."""
    if not models:
        raise ValueError("No final models are available for ensemble prediction.")
    return np.mean([_positive_proba(model, X) for model in models.values()], axis=0)


def _stacking_ensemble(
    final_models: dict[str, Any],
    dataset: EnhancedDataset,
    *,
    quick: bool = False,
    random_state: int = RANDOM_STATE,
) -> Optional[dict[str, Any]]:
    if len(final_models) < 2:
        return None
    cv = StratifiedKFold(
        n_splits=3 if quick else 5, shuffle=True, random_state=random_state
    )
    names = list(final_models.keys())
    meta_train = np.zeros((len(dataset.X_full), len(names)))
    meta_test = np.zeros((len(dataset.X_test), len(names)))
    try:
        for idx, name in enumerate(names):
            model = final_models[name]
            meta_train[:, idx] = cross_val_predict(
                model,
                dataset.X_full,
                dataset.y_full,
                cv=cv,
                method="predict_proba",
                n_jobs=1,
            )[:, 1]
            meta_test[:, idx] = _positive_proba(model, dataset.X_test)
    except Exception as exc:
        print(f"Stacking ensemble skipped: {exc}")
        return None

    meta_learner = LogisticRegression(random_state=random_state, max_iter=1000)
    meta_learner.fit(meta_train, dataset.y_full)
    stacking_proba = meta_learner.predict_proba(meta_test)[:, 1]
    stacking_pred = (stacking_proba > 0.5).astype(int)
    return {
        "base_names": names,
        "meta_learner": meta_learner,
        "probabilities": stacking_proba,
        "predictions": stacking_pred,
    }


def _permutation_importance(
    model: Any,
    dataset: EnhancedDataset,
    *,
    quick: bool = False,
    random_state: int = RANDOM_STATE,
) -> Optional[pd.DataFrame]:
    try:
        result = permutation_importance(
            model,
            dataset.X_val,
            dataset.y_val,
            n_repeats=5 if quick else 10,
            random_state=random_state,
            n_jobs=1,
        )
    except Exception as exc:
        print(f"Permutation importance skipped: {exc}")
        return None
    return (
        pd.DataFrame(
            {
                "Feature": dataset.feature_names,
                "Importance": result.importances_mean,
                "Std": result.importances_std,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def _threshold_tuning(
    final_models: dict[str, Any],
    dataset: EnhancedDataset,
) -> dict[str, Any]:
    probabilities = ensemble_probability(final_models, dataset.X_val)
    thresholds = np.arange(0.3, 0.7, 0.05)
    f1_scores: list[float] = []
    accuracies: list[float] = []
    for threshold in thresholds:
        predictions = (probabilities > threshold).astype(int)
        f1_scores.append(float(f1_score(dataset.y_val, predictions, zero_division=0)))
        accuracies.append(float(accuracy_score(dataset.y_val, predictions)))
    best_index = int(np.argmax(f1_scores))
    return {
        "thresholds": thresholds.tolist(),
        "f1_scores": f1_scores,
        "accuracies": accuracies,
        "best_threshold": float(thresholds[best_index]),
        "best_f1": f1_scores[best_index],
    }


def _roc_analysis(
    final_models: dict[str, Any],
    dataset: EnhancedDataset,
) -> dict[str, dict[str, Any]]:
    curves: dict[str, Any] = {}
    for name, model in final_models.items():
        proba = _positive_proba(model, dataset.X_val)
        curves[name] = {
            "y_true": dataset.y_val.to_numpy(),
            "probabilities": proba,
            "auc": float(roc_auc_score(dataset.y_val, proba)),
        }
    ensemble_proba_val = ensemble_probability(final_models, dataset.X_val)
    curves["Ensemble"] = {
        "y_true": dataset.y_val.to_numpy(),
        "probabilities": ensemble_proba_val,
        "auc": float(roc_auc_score(dataset.y_val, ensemble_proba_val)),
    }
    return curves


def run_enhanced_pipeline(
    dataset: EnhancedDataset,
    *,
    quick: bool = False,
    random_state: int = RANDOM_STATE,
    show_plots: bool = False,
    output_dir: Optional[Union[str, Path]] = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    """Run the enhanced notebook workflow end to end."""
    fitted = build_and_evaluate_models(dataset, quick=quick, random_state=random_state)
    models = fitted["models"]
    ensemble = fitted["ensemble"]

    cv_inputs: dict[str, Any] = {
        name: model
        for name, model in models.items()
        if name in {"XGBoost", "LightGBM", "CatBoost"}
    }
    if not cv_inputs:
        cv_inputs = {name: model for name, model in models.items() if name in {"GradientBoosting", "RandomForest"}}
    cv_inputs["Voting"] = ensemble
    cv_results = cross_validate_models(
        cv_inputs, dataset.X_full, dataset.y_full, quick=quick, random_state=random_state
    )

    grid_search = tune_xgboost(
        dataset.X_train, dataset.y_train, quick=quick, random_state=random_state
    )
    best_params = dict(grid_search.best_params_) if grid_search is not None else {}
    best_cv_score = float(grid_search.best_score_) if grid_search is not None else float("nan")

    final_models = retrain_final_models(
        dataset,
        best_xgb_params=best_params,
        quick=quick,
        random_state=random_state,
    )
    test_predictions: dict[str, np.ndarray] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    for name, model in final_models.items():
        test_probabilities[name] = _positive_proba(model, dataset.X_test)
        test_predictions[name] = (test_probabilities[name] >= 0.5).astype(int)

    ensemble_proba_test = ensemble_probability(final_models, dataset.X_test)
    ensemble_pred_test = (ensemble_proba_test >= 0.5).astype(int)
    test_predictions["Ensemble"] = ensemble_pred_test
    test_probabilities["Ensemble"] = ensemble_proba_test
    confidence = np.maximum(ensemble_proba_test, 1.0 - ensemble_proba_test)

    stacking = _stacking_ensemble(
        final_models, dataset, quick=quick, random_state=random_state
    )

    submissions: dict[str, pd.DataFrame] = {}
    for name, predictions in test_predictions.items():
        submissions[name] = pd.DataFrame(
            {"PassengerId": dataset.test_ids.to_numpy(), "Survived": predictions}
        )
    if stacking is not None:
        submissions["Stacking"] = pd.DataFrame(
            {
                "PassengerId": dataset.test_ids.to_numpy(),
                "Survived": stacking["predictions"],
            }
        )

    primary_name = "XGBoost" if "XGBoost" in final_models else next(iter(final_models))
    primary_model = final_models[primary_name]
    feature_importance = None
    if hasattr(primary_model, "feature_importances_"):
        feature_importance = (
            pd.DataFrame(
                {
                    "Feature": dataset.feature_names,
                    "Importance": np.asarray(primary_model.feature_importances_, dtype=float),
                }
            )
            .sort_values("Importance", ascending=False)
            .reset_index(drop=True)
        )

    permutation = _permutation_importance(
        primary_model, dataset, quick=quick, random_state=random_state
    )
    roc = _roc_analysis(final_models, dataset)
    threshold = _threshold_tuning(final_models, dataset)

    figures: dict[str, Any] = {}
    saved_paths: dict[str, Any] = {"submissions": []}
    if show_plots or output_dir is not None:
        out = Path(output_dir) if output_dir is not None else None
        if feature_importance is not None:
            figures["feature_importance"] = plot_feature_importance(
                feature_importance,
                title=f"Top 15 Feature Importance ({primary_name})",
                show=show_plots,
                save_path=(out / "enhanced_feature_importance.png") if out else None,
            )
        figures["model_comparison"] = plot_model_comparison(
            fitted["comparison"],
            title="Enhanced model comparison (validation)",
            show=show_plots,
            save_path=(out / "enhanced_model_comparison.png") if out else None,
        )
        figures["confusion_matrix"] = plot_confusion_matrix(
            dataset.y_val,
            fitted["validation"]["Voting Ensemble"]["predictions"],
            title="Voting ensemble validation confusion matrix",
            show=show_plots,
            save_path=(out / "enhanced_confusion_matrix.png") if out else None,
        )
        roc_plot_data = {
            name: (data["y_true"], data["probabilities"], data["auc"])
            for name, data in roc.items()
        }
        figures["roc"] = plot_roc_curves(
            roc_plot_data,
            show=show_plots,
            save_path=(out / "enhanced_roc_curves.png") if out else None,
        )
        if out is not None:
            saved_paths["submissions"] = _save_submissions(submissions, out)

    return {
        "dataset": dataset,
        "validation": fitted["validation"],
        "comparison": fitted["comparison"],
        "ensemble": ensemble,
        "cv_results": cv_results,
        "best_params": best_params,
        "best_cv_score": best_cv_score,
        "final_models": final_models,
        "test_predictions": test_predictions,
        "test_probabilities": test_probabilities,
        "confidence": {
            "mean": float(confidence.mean()),
            "min": float(confidence.min()),
            "max": float(confidence.max()),
            "near_boundary_count": int(np.sum((ensemble_proba_test >= 0.45) & (ensemble_proba_test <= 0.55))),
        },
        "stacking": stacking,
        "submissions": submissions,
        "feature_importance": feature_importance,
        "permutation_importance": permutation,
        "roc": roc,
        "threshold_tuning": threshold,
        "figures": figures,
        "saved_paths": saved_paths,
    }


def _save_submissions(
    submissions: dict[str, pd.DataFrame], output_dir: Union[str, Path]
) -> list[str]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    for name, frame in submissions.items():
        filename = "submission_" + name.lower().replace(" ", "_") + ".csv"
        path = directory / filename
        frame.to_csv(path, index=False)
        paths.append(str(path))
    return paths
