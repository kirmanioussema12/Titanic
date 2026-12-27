"""Command-line pipeline for both Titanic notebooks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from python_pipeline.baseline_models import run_baseline_suite
    from python_pipeline.config import BASIC_RANDOM_STATE, RANDOM_STATE, TEST_SIZE
    from python_pipeline.data_loading import load_baseline_dataset, load_enhanced_bundle
    from python_pipeline.eda import (
        eda_summary,
        plot_confusion_matrix,
        plot_eda,
        plot_model_comparison,
    )
    from python_pipeline.enhanced_features import build_enhanced_dataset
    from python_pipeline.enhanced_models import run_enhanced_pipeline
    from python_pipeline.preprocessing_basic import prepare_basic_split
else:
    from .baseline_models import run_baseline_suite
    from .config import BASIC_RANDOM_STATE, RANDOM_STATE, TEST_SIZE
    from .data_loading import load_baseline_dataset, load_enhanced_bundle
    from .eda import (
        eda_summary,
        plot_confusion_matrix,
        plot_eda,
        plot_model_comparison,
    )
    from .enhanced_features import build_enhanced_dataset
    from .enhanced_models import run_enhanced_pipeline
    from .preprocessing_basic import prepare_basic_split


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Modular translation of Titanic.ipynb and Notebook/enhanced.ipynb: "
            "EDA, baseline models, advanced feature engineering, boosting, "
            "voting/stacking ensembles, ROC/threshold analysis, and optional "
            "new submissions."
        )
    )
    parser.add_argument(
        "--task",
        nargs="+",
        choices=["eda", "baseline", "enhanced", "all"],
        default=["all"],
        help="Task(s) to run (default: all).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Single labeled CSV (e.g. titanic.csv) for EDA/baseline or enhanced 80/20 split.",
    )
    parser.add_argument("--train", type=Path, default=None, help="Train CSV for enhanced workflow.")
    parser.add_argument("--test", type=Path, default=None, help="Test CSV for enhanced workflow.")
    parser.add_argument("--quick", action="store_true", help="Use smaller grids/cv for a faster run.")
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--show-plots", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional NEW directory for generated plots/submissions; existing files are untouched.",
    )
    return parser


def _run_eda(args: argparse.Namespace) -> None:
    print("=" * 70)
    print("TITANIC EDA")
    print("=" * 70)
    frame, source = load_baseline_dataset(args.data)
    print(f"Loaded {len(frame)} rows from {source}")
    summary = eda_summary(frame)
    print(f"Shape: {summary['shape']}")
    print(f"Missing values: {summary['missing']}")
    if "survived_counts" in summary:
        print(f"Survived counts: {summary['survived_counts']}")
        print(f"Overall survival rate: {summary['survival_rate']:.4f}")
    for key in ("survival_by_sex", "survival_by_pclass"):
        if key in summary:
            print(f"{key}: {summary[key]}")
    if args.show_plots or args.output_dir is not None:
        out = (args.output_dir / "eda") if args.output_dir is not None else None
        plot_eda(frame, show=args.show_plots, output_dir=out)
        if out is not None:
            print(f"EDA plots written under {out}")


def _run_baseline(args: argparse.Namespace) -> None:
    print("\n" + "=" * 70)
    print("BASIC TITANIC MODELS (Titanic.ipynb)")
    print("=" * 70)
    frame, source = load_baseline_dataset(args.data)
    split = prepare_basic_split(
        frame, test_size=TEST_SIZE, random_state=BASIC_RANDOM_STATE
    )
    results = run_baseline_suite(split, quick=args.quick, random_state=args.random_state)
    print(f"Loaded {len(frame)} rows from {source}")
    print(f"Train/test sizes: {len(split.X_train)}/{len(split.X_test)}")
    print(f"Best KNN grid parameters: {results['best_params']}")
    print(f"Best KNN CV accuracy: {results['best_cv_score']:.4f}")
    print("\nModel comparison:")
    print(results["comparison"].to_string(index=False))

    if args.show_plots or args.output_dir is not None:
        out = (args.output_dir / "baseline") if args.output_dir is not None else None
        plot_model_comparison(
            results["comparison"],
            title="Baseline model comparison",
            show=args.show_plots,
            save_path=(out / "model_comparison.png") if out else None,
        )
        best_name = str(results["comparison"].iloc[0]["Model"])
        best_model_entry = results["models"][best_name]
        plot_confusion_matrix(
            split.y_test,
            best_model_entry["predictions"],
            title=f"Confusion matrix: {best_name}",
            show=args.show_plots,
            save_path=(out / "best_confusion_matrix.png") if out else None,
        )
        if out is not None:
            print(f"Baseline plots written under {out}")


def _run_enhanced(args: argparse.Namespace) -> None:
    print("\n" + "=" * 70)
    print("ENHANCED TITANIC MODELS (Notebook/enhanced.ipynb)")
    print("=" * 70)
    bundle = load_enhanced_bundle(
        train_path=args.train,
        test_path=args.test,
        data_path=args.data,
        random_state=args.random_state,
    )
    print(f"Loaded data: {bundle.source_description}")
    dataset = build_enhanced_dataset(
        bundle.train_df,
        bundle.test_df,
        random_state=args.random_state,
    )
    out = (args.output_dir / "enhanced") if args.output_dir is not None else None
    results = run_enhanced_pipeline(
        dataset,
        quick=args.quick,
        random_state=args.random_state,
        show_plots=args.show_plots,
        output_dir=out,
        save_outputs=True,
    )
    print(f"Feature count: {len(dataset.feature_names)}")
    print(f"Train/validation/test sizes: {len(dataset.X_train)}/{len(dataset.X_val)}/{len(dataset.X_test)}")
    print("\nBoosting model comparison (validation):")
    print(results["comparison"].to_string(index=False))
    print("\nCross-validation results:")
    for name, scores in results["cv_results"].items():
        if scores:
            import numpy as np

            arr = np.asarray(scores, dtype=float)
            print(f"  {name:15s}: {arr.mean():.4f} (+/- {arr.std():.4f})")
        else:
            print(f"  {name:15s}: not available")
    if results["best_params"]:
        print(f"\nBest XGBoost parameters: {results['best_params']}")
        print(f"XGBoost CV accuracy: {results['best_cv_score']:.4f}")
    else:
        print("\nXGBoost is not installed; tuned Hyperparameter search skipped.")
    print(f"Final models: {', '.join(results['final_models'].keys())}")
    print("\nROC AUC (validation):")
    for name, data in results["roc"].items():
        print(f"  {name:15s}: {data['auc']:.4f}")
    tuning = results["threshold_tuning"]
    print(
        f"Best validation F1 threshold: {tuning['best_threshold']:.2f} "
        f"(F1={tuning['best_f1']:.4f})"
    )
    confidence = results["confidence"]
    print(
        "Prediction confidence: "
        f"mean={confidence['mean']:.4f}, min={confidence['min']:.4f}, "
        f"max={confidence['max']:.4f}, near-boundary={confidence['near_boundary_count']}"
    )
    for name, frame in results["submissions"].items():
        print(f"Submission {name}: {len(frame)} rows, predicted survivors={int(frame['Survived'].sum())}")
    if results["saved_paths"]["submissions"]:
        print("Saved new submission files:")
        for path in results["saved_paths"]["submissions"]:
            print(f"  {path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    tasks = ["eda", "baseline", "enhanced"] if "all" in args.task else args.task
    failed: list[str] = []
    for task in tasks:
        try:
            if task == "eda":
                _run_eda(args)
            elif task == "baseline":
                _run_baseline(args)
            elif task == "enhanced":
                _run_enhanced(args)
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            print(f"Task '{task}' failed: {exc}")
            failed.append(task)
    if failed:
        print(f"\nFailed task(s): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
