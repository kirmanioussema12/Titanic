"""Preprocessing and train/test split for ``Titanic.ipynb``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    BASIC_FEATURES,
    BASIC_RANDOM_STATE,
    BASIC_TITLE_REPLACE_OTHERS,
    TEST_SIZE,
)


@dataclass
class BasicSplit:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    processed: pd.DataFrame


def preprocess_basic_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the cleaning/encoding steps from the French Titanic notebook.

    The workflow follows cells 47-99: map sex/embarked, extract/group title,
    fill age/embarked/fare, drop name/cabin/ticket, and add familysize.
    """
    from .data_loading import normalize_columns

    data = normalize_columns(frame).copy()
    if "survived" not in data.columns:
        raise ValueError("Baseline preprocessing requires a 'survived' column.")
    required = {"pclass", "sex", "age", "sibsp", "parch", "fare", "embarked", "name"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Titanic data is missing required columns: {missing}")

    if not pd.api.types.is_numeric_dtype(data["sex"]):
        data["sex"] = data["sex"].map({"male": 0, "female": 1})
    if not pd.api.types.is_numeric_dtype(data["embarked"]):
        data["embarked"] = data["embarked"].map({"C": 0, "Q": 1, "S": 2})

    data["title"] = data["name"].astype(str).str.extract(r" ([A-Za-z]+)\.", expand=False)
    data["title"] = data["title"].replace(BASIC_TITLE_REPLACE_OTHERS, "Others")
    data["title"] = data["title"].replace(
        {"Ms": "Miss", "Mme": "Mrs", "Mlle": "Miss"}
    )
    data["title"] = data["title"].map(
        {"Master": 0, "Miss": 1, "Mr": 2, "Mrs": 3, "Others": 4}
    )
    if data["title"].isna().any():
        # The notebook's mapping can leave NaN for unknown titles; treat as Other.
        data["title"] = data["title"].fillna(4)
    data["title"] = data["title"].astype(int)

    data = data.drop(columns=["name", "cabin", "ticket"], errors="ignore")
    data["embarked"] = data["embarked"].fillna(2)
    data["age"] = data["age"].fillna(data["age"].median())
    data["fare"] = data["fare"].fillna(data["fare"].mean())
    data["familysize"] = data["sibsp"] + data["parch"] + 1
    return data


def prepare_basic_split(
    frame: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = BASIC_RANDOM_STATE,
) -> BasicSplit:
    """Preprocess and split into the notebook's baseline train/test sets."""
    processed = preprocess_basic_frame(frame)
    X = processed[BASIC_FEATURES]
    y = processed["survived"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return BasicSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        processed=processed,
    )
