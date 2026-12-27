"""EDA summaries and shared matplotlib visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for plotting.") from exc
    return plt


def _finish(fig, *, show: bool, save_path: Optional[Union[str, Path]]) -> Any:
    plt = _pyplot()
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def eda_summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute the main descriptive statistics from ``Titanic.ipynb``."""
    summary: dict[str, Any] = {
        "shape": tuple(frame.shape),
        "columns": list(frame.columns),
        "missing": {k: int(v) for k, v in frame.isna().sum().items()},
    }
    if "survived" in frame.columns:
        counts = frame["survived"].value_counts().sort_index()
        summary["survived_counts"] = {int(k): int(v) for k, v in counts.items()}
        summary["survival_rate"] = float(frame["survived"].mean())
        if "sex" in frame.columns:
            summary["survival_by_sex"] = frame.groupby("sex")["survived"].mean().to_dict()
        if "pclass" in frame.columns:
            summary["survival_by_pclass"] = frame.groupby("pclass")["survived"].mean().to_dict()
    if "age" in frame.columns:
        summary["age_describe"] = frame["age"].describe().to_dict()
    if "fare" in frame.columns:
        summary["fare_describe"] = frame["fare"].describe().to_dict()
    return summary


def plot_eda(
    frame: pd.DataFrame,
    *,
    show: bool = False,
    output_dir: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Create the notebook's main EDA charts, optionally saving new files."""
    plt = _pyplot()
    figures: dict[str, Any] = {}
    out = Path(output_dir) if output_dir is not None else None

    if "survived" in frame.columns:
        counts = frame["survived"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(counts.index.astype(str), counts.values)
        ax.set_xlabel("Survived (0 = No, 1 = Yes)")
        ax.set_ylabel("Passenger count")
        ax.set_title("Survival counts")
        figures["survived_counts"] = _finish(
            fig, show=show, save_path=(out / "survived_counts.png") if out else None
        )

        if "sex" in frame.columns:
            rates = frame.groupby("sex")["survived"].mean()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(rates.index.astype(str), rates.values)
            ax.set_ylabel("Survival probability")
            ax.set_title("Survival probability by sex")
            figures["survival_by_sex"] = _finish(
                fig, show=show, save_path=(out / "survival_by_sex.png") if out else None
            )
        if "pclass" in frame.columns:
            rates = frame.groupby("pclass")["survived"].mean()
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(rates.index.astype(str), rates.values)
            ax.set_xlabel("Pclass")
            ax.set_ylabel("Survival probability")
            ax.set_title("Survival probability by passenger class")
            figures["survival_by_pclass"] = _finish(
                fig, show=show, save_path=(out / "survival_by_pclass.png") if out else None
            )

    for column, xlabel, title in [
        ("age", "Age", "Age distribution"),
        ("fare", "Fare", "Fare distribution"),
    ]:
        if column in frame.columns:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(frame[column].dropna(), bins=30, alpha=0.7, edgecolor="black")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Frequency")
            ax.set_title(title)
            figures[f"{column}_distribution"] = _finish(
                fig,
                show=show,
                save_path=(out / f"{column}_distribution.png") if out else None,
            )
    return figures


def plot_confusion_matrix(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    title: str = "Confusion matrix",
    show: bool = False,
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot a 2x2 confusion matrix for binary survival predictions."""
    plt = _pyplot()
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    labels = ["Not Survived", "Survived"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predictions")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center", color="black")
    fig.tight_layout()
    return _finish(fig, show=show, save_path=save_path)


def plot_model_comparison(
    comparison: Union[pd.DataFrame, Mapping[str, float]],
    *,
    title: str = "Model comparison",
    show: bool = False,
    save_path: Optional[Union[str, Path]] = None,
):
    """Horizontal/vertical bar chart of accuracy by model name."""
    plt = _pyplot()
    if isinstance(comparison, pd.DataFrame):
        if "Model" in comparison.columns:
            names = comparison["Model"].astype(str).tolist()
        else:
            names = [str(i) for i in comparison.index]
        metric_col = None
        for candidate in ("Accuracy", "accuracy", "F1", "f1", "ROC AUC", "roc_auc"):
            if candidate in comparison.columns:
                metric_col = candidate
                break
        if metric_col is None:
            numeric_cols = list(comparison.select_dtypes(include="number").columns)
            if not numeric_cols:
                raise ValueError("Comparison table has no numeric metric column to plot.")
            metric_col = numeric_cols[0]
        values = (
            pd.to_numeric(comparison[metric_col], errors="coerce")
            .fillna(0.0)
            .astype(float)
            .tolist()
        )
    else:
        names = list(comparison.keys())
        values = [float(v) for v in comparison.values()]
    fig, ax = plt.subplots(figsize=(9, 5))
    order = np.argsort(values)
    ax.barh([names[i] for i in order], [values[i] for i in order])
    ax.set_xlabel("Accuracy")
    ax.set_title(title)
    ax.set_xlim(0, 1.05)
    for idx, value in enumerate([values[i] for i in order]):
        ax.text(value + 0.01, idx, f"{value:.3f}", va="center")
    fig.tight_layout()
    return _finish(fig, show=show, save_path=save_path)


def plot_feature_importance(
    importance: pd.DataFrame,
    *,
    title: str = "Top 15 Feature Importance",
    show: bool = False,
    save_path: Optional[Union[str, Path]] = None,
):
    """Horizontal bar chart from a DataFrame with Feature and Importance."""
    plt = _pyplot()
    if importance is None or importance.empty:
        raise ValueError("No feature importance data to plot.")
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["Feature"].astype(str), top["Importance"].astype(float))
    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()
    return _finish(fig, show=show, save_path=save_path)


def plot_roc_curves(
    curves: Mapping[str, tuple[Sequence[int], Sequence[float], float]],
    *,
    show: bool = False,
    save_path: Optional[Union[str, Path]] = None,
):
    """Plot ROC curves from ``{name: (y_true, probability, auc)}`` entries."""
    plt = _pyplot()
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (y_true, proba, auc_value) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc_value:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curves")
    ax.legend()
    fig.tight_layout()
    return _finish(fig, show=show, save_path=save_path)
