"""Dataset discovery, column normalization, and train/test bundle loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    CANDIDATE_SINGLE_PATHS,
    CANDIDATE_TEST_PATHS,
    CANDIDATE_TRAIN_PATHS,
    COLUMN_ALIASES,
    RANDOM_STATE,
    TEST_SIZE,
)


@dataclass
class TitanicBundle:
    """Training/test frames and optional held-out labels for test rows."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    test_survived: Optional[pd.Series]
    source_description: str


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename Kaggle-style columns to the lowercase names used by the package."""
    renamed = frame.copy()
    rename_map: dict[str, str] = {}
    for column in renamed.columns:
        if column in COLUMN_ALIASES:
            rename_map[column] = COLUMN_ALIASES[column]
        elif column.lower() in COLUMN_ALIASES.values():
            rename_map[column] = column.lower()
    return renamed.rename(columns=rename_map)


def read_titanic_csv(path: Union[str, Path]) -> pd.DataFrame:
    """Read and normalize one Titanic CSV."""
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Could not find Titanic CSV {resolved}.")
    return normalize_columns(pd.read_csv(resolved))


def _first_existing(paths: list[Path]) -> Optional[Path]:
    for path in paths:
        if path.exists():
            return path
    return None


def load_baseline_dataset(
    data_path: Optional[Union[str, Path]] = None,
) -> tuple[pd.DataFrame, Path]:
    """Load a single labeled Titanic dataframe for EDA/baseline modeling."""
    if data_path is not None:
        resolved = Path(data_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Could not find Titanic CSV {resolved}.")
    else:
        resolved = _first_existing(CANDIDATE_SINGLE_PATHS)
        if resolved is None:
            raise FileNotFoundError(
                "Could not find titanic.csv, Data/train.csv, or train.csv in "
                f"{CANDIDATE_SINGLE_PATHS[0].parent}. The original notebook "
                "expected titanic.csv beside the notebook; pass --data."
            )
    frame = read_titanic_csv(resolved)
    if "survived" not in frame.columns:
        raise ValueError(
            f"{resolved} must contain a 'Survived'/'survived' column for baseline analysis."
        )
    return frame, resolved


def _split_single_frame(
    frame: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> TitanicBundle:
    if "survived" not in frame.columns:
        raise ValueError("A labeled dataset with 'Survived' is required.")
    train_df, test_with_labels = train_test_split(
        frame,
        test_size=test_size,
        random_state=random_state,
        stratify=frame["survived"],
    )
    test_ids = test_with_labels["passengerid"].reset_index(drop=True) if "passengerid" in test_with_labels.columns else pd.Series(range(1, len(test_with_labels) + 1))
    test_survived = test_with_labels["survived"].reset_index(drop=True)
    test_df = test_with_labels.drop(columns=["survived"]).copy()
    test_df = test_df.reset_index(drop=True)
    if "passengerid" not in test_df.columns:
        test_df["passengerid"] = test_ids
    return TitanicBundle(
        train_df=train_df.reset_index(drop=True),
        test_df=test_df,
        test_survived=test_survived,
        source_description="single CSV split into stratified train/test",
    )


def load_enhanced_bundle(
    *,
    train_path: Optional[Union[str, Path]] = None,
    test_path: Optional[Union[str, Path]] = None,
    data_path: Optional[Union[str, Path]] = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> TitanicBundle:
    """Load train/test frames for the enhanced notebook.

    Resolution order:
    1. ``data_path``: split one labeled CSV 80/20 (stratified).
    2. Explicit ``train_path``/``test_path`` (both must exist).
    3. Auto-detected ``Data/train.csv`` + ``Data/test.csv`` (or data/train.csv).
    4. Auto-detected single ``titanic.csv`` split 80/20.

    The notebook hard-coded ``C:\\Users\\MSI\\Desktop\\Titanic\\Data\\...``;
    these configurable paths replace that Windows-only coupling.
    """
    if data_path is not None:
        frame = read_titanic_csv(data_path)
        return _split_single_frame(frame, test_size=test_size, random_state=random_state)

    if train_path is not None or test_path is not None:
        if train_path is None or test_path is None:
            raise ValueError("Pass both --train and --test, or pass --data for a single CSV.")
        train_resolved = Path(train_path)
        test_resolved = Path(test_path)
        if not train_resolved.exists():
            raise FileNotFoundError(f"Could not find training CSV {train_resolved}.")
        if not test_resolved.exists():
            raise FileNotFoundError(f"Could not find test CSV {test_resolved}.")
        train_df = read_titanic_csv(train_resolved)
        test_df = read_titanic_csv(test_resolved)
        if "survived" not in train_df.columns:
            raise ValueError(f"{train_resolved} must contain a 'Survived' column.")
        test_survived = (
            test_df["survived"].reset_index(drop=True)
            if "survived" in test_df.columns
            else None
        )
        if "survived" in test_df.columns:
            test_df = test_df.drop(columns=["survived"])
        return TitanicBundle(
            train_df=train_df,
            test_df=test_df.reset_index(drop=True),
            test_survived=test_survived,
            source_description=f"train={train_resolved}, test={test_resolved}",
        )

    train_candidate = _first_existing(CANDIDATE_TRAIN_PATHS)
    test_candidate = _first_existing(CANDIDATE_TEST_PATHS)
    if train_candidate is not None and test_candidate is not None:
        train_df = read_titanic_csv(train_candidate)
        test_df = read_titanic_csv(test_candidate)
        if "survived" not in train_df.columns:
            raise ValueError(f"{train_candidate} must contain a 'Survived' column.")
        test_survived = (
            test_df["survived"].reset_index(drop=True)
            if "survived" in test_df.columns
            else None
        )
        if "survived" in test_df.columns:
            test_df = test_df.drop(columns=["survived"])
        return TitanicBundle(
            train_df=train_df.reset_index(drop=True),
            test_df=test_df.reset_index(drop=True),
            test_survived=test_survived,
            source_description=f"train={train_candidate}, test={test_candidate}",
        )

    single_candidate = _first_existing(CANDIDATE_SINGLE_PATHS)
    if single_candidate is not None:
        frame = read_titanic_csv(single_candidate)
        bundle = _split_single_frame(
            frame, test_size=test_size, random_state=random_state
        )
        bundle.source_description = f"{single_candidate} split 80/20"
        return bundle

    raise FileNotFoundError(
        "Could not find Titanic data. Provide --data titanic.csv, or place "
        "Data/train.csv and Data/test.csv in the repository, or pass --train/--test."
    )
