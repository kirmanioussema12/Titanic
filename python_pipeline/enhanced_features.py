"""Advanced feature engineering and leakage-safe preprocessing (``enhanced.ipynb``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .config import RANDOM_STATE, TEST_SIZE, TITLE_MAPPING
from .data_loading import normalize_columns


@dataclass
class EnhancedDataset:
    """Processed train/validation/test matrices and fitted preprocessors."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_full: pd.DataFrame
    y_full: pd.Series
    X_test: pd.DataFrame
    test_ids: pd.Series
    scaler: StandardScaler
    imputer: KNNImputer
    label_encoders: dict[str, LabelEncoder]
    feature_names: list[str]
    engineered_train: pd.DataFrame
    engineered_test: pd.DataFrame
    raw_feature_frames: dict[str, pd.DataFrame]


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Apply cell 1 feature engineering using normalized lowercase columns."""
    frame = normalize_columns(data).copy()
    if "cabin" not in frame.columns:
        frame["cabin"] = np.nan
    required = {"name", "sibsp", "parch", "age", "fare", "pclass", "sex", "embarked"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Titanic data is missing required columns: {missing}")

    frame["Title"] = (
        frame["name"].astype(str).str.extract(r" ([A-Za-z]+)\.", expand=False)
    )
    frame["Title"] = frame["Title"].map(TITLE_MAPPING).fillna("Mr")

    frame["FamilySize"] = frame["sibsp"] + frame["parch"] + 1
    frame["IsAlone"] = (frame["FamilySize"] == 1).astype(int)
    frame["LargeFamilySize"] = (frame["FamilySize"] >= 4).astype(int)

    frame["CabinLetter"] = frame["cabin"].astype("string").str[0]
    frame["HasCabin"] = frame["cabin"].notna().astype(int)

    frame["AgeGroup"] = pd.cut(
        frame["age"],
        bins=[0, 5, 12, 18, 25, 35, 50, 65, 100],
        labels=[
            "Infant",
            "Child",
            "Young",
            "Student",
            "Young_Adult",
            "Adult",
            "Senior",
            "Elderly",
        ],
    )

    frame["Fare"] = frame["fare"].fillna(frame["fare"].median())
    if frame["Fare"].isna().all():
        frame["Fare"] = 0.0
    frame["FarePerPerson"] = frame["Fare"] / frame["FamilySize"]
    try:
        frame["FareBin"] = pd.qcut(
            frame["Fare"], q=4, labels=False, duplicates="drop"
        )
    except Exception:
        try:
            frame["FareBin"] = pd.qcut(
                frame["Fare"], q=3, labels=False, duplicates="drop"
            )
        except Exception:
            frame["FareBin"] = 0
    frame["FareBin"] = frame["FareBin"].fillna(0).astype(int)
    frame["IsExpensiveTicket"] = (
        frame["Fare"] > frame["Fare"].quantile(0.75)
    ).astype(int)

    frame["Pclass_Sex"] = frame["pclass"].astype(str) + "_" + frame["sex"].astype(str)
    frame["Age_Pclass"] = frame["age"] * frame["pclass"]
    frame["Fare_Pclass"] = frame["Fare"] / (frame["pclass"] * 10)
    frame["AloneWithHighFare"] = frame["IsAlone"] * frame["IsExpensiveTicket"]
    return frame


def _fit_label_encoder(values: pd.Series, fallback: str) -> tuple[LabelEncoder, str]:
    filled = values.astype("object").where(values.notna(), fallback)
    non_null = filled[filled.notna()]
    mode = str(non_null.mode().iloc[0]) if not non_null.empty else fallback
    filled = filled.where(filled.notna(), mode).astype(str)
    encoder = LabelEncoder()
    # Include Unknown so unseen validation/test categories can be mapped safely.
    encoder.fit(np.append(np.unique(filled.to_numpy()), "Unknown"))
    return encoder, mode


def _transform_categorical(
    values: pd.Series,
    encoder: LabelEncoder,
    fallback: str,
) -> np.ndarray:
    filled = values.astype("object").where(values.notna(), fallback).astype(str)
    known = set(encoder.classes_.tolist())
    safe = filled.where(filled.isin(known), "Unknown")
    return encoder.transform(safe)


def build_enhanced_dataset(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> EnhancedDataset:
    """Engineer features and fit KNN imputer/encoders/scaler on train only.

    The notebook fitted preprocessing on the full labeled frame before splitting
    off validation rows and had a bug where a passed scaler was not applied to
    the test set.  This function splits first and always transforms validation
    and test with training-fitted objects.
    """
    train_norm = normalize_columns(train_df).copy()
    test_norm = normalize_columns(test_df).copy()
    if "survived" not in train_norm.columns:
        raise ValueError("Enhanced training data must contain a 'Survived' column.")
    test_ids = (
        test_norm["passengerid"].reset_index(drop=True)
        if "passengerid" in test_norm.columns
        else pd.Series(range(1, len(test_norm) + 1), name="passengerid")
    )

    engineered_train = engineer_features(train_norm)
    engineered_test = engineer_features(test_norm)
    y_full_series = engineered_train["survived"].astype(int).reset_index(drop=True)
    train_features_all = engineered_train.drop(columns=["survived"]).reset_index(drop=True)

    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        train_features_all,
        y_full_series,
        test_size=test_size,
        random_state=random_state,
        stratify=y_full_series,
    )
    X_train_raw = X_train_raw.reset_index(drop=True)
    X_val_raw = X_val_raw.reset_index(drop=True)
    y_train = pd.Series(y_train.to_numpy(), name="survived").reset_index(drop=True)
    y_val = pd.Series(y_val.to_numpy(), name="survived").reset_index(drop=True)
    X_test_raw = engineered_test.copy()

    drop_columns = ["passengerid", "name", "ticket", "cabin", "survived"]
    X_train_raw = X_train_raw.drop(columns=[c for c in drop_columns if c in X_train_raw.columns])
    X_val_raw = X_val_raw.drop(columns=[c for c in drop_columns if c in X_val_raw.columns])
    X_test_raw = X_test_raw.drop(columns=[c for c in drop_columns if c in X_test_raw.columns])
    # Keep training column order for all splits.
    X_test_raw = X_test_raw.reindex(columns=X_train_raw.columns)
    X_val_raw = X_val_raw.reindex(columns=X_train_raw.columns)

    numerical_features = list(X_train_raw.select_dtypes(include=[np.number]).columns)
    categorical_features = [c for c in X_train_raw.columns if c not in numerical_features]

    imputer = KNNImputer(n_neighbors=5)
    train_numeric = pd.DataFrame(
        imputer.fit_transform(X_train_raw[numerical_features]),
        columns=numerical_features,
        index=X_train_raw.index,
    )
    val_numeric = pd.DataFrame(
        imputer.transform(X_val_raw[numerical_features]),
        columns=numerical_features,
        index=X_val_raw.index,
    )
    test_numeric = pd.DataFrame(
        imputer.transform(X_test_raw[numerical_features]),
        columns=numerical_features,
        index=X_test_raw.index,
    )

    label_encoders: dict[str, LabelEncoder] = {}
    fallbacks: dict[str, str] = {}
    cat_train: dict[str, np.ndarray] = {}
    cat_val: dict[str, np.ndarray] = {}
    cat_test: dict[str, np.ndarray] = {}
    for column in categorical_features:
        encoder, fallback = _fit_label_encoder(X_train_raw[column], "Unknown")
        label_encoders[column] = encoder
        fallbacks[column] = fallback
        cat_train[column] = _transform_categorical(X_train_raw[column], encoder, fallback)
        cat_val[column] = _transform_categorical(X_val_raw[column], encoder, fallback)
        cat_test[column] = _transform_categorical(X_test_raw[column], encoder, fallback)

    def assemble(numeric: pd.DataFrame, categorical: dict[str, np.ndarray], index: pd.Index) -> pd.DataFrame:
        processed = pd.DataFrame(index=index)
        for column in X_train_raw.columns:
            if column in numerical_features:
                processed[column] = numeric[column].to_numpy()
            else:
                processed[column] = categorical[column]
        return processed

    train_processed = assemble(train_numeric, cat_train, X_train_raw.index)
    val_processed = assemble(val_numeric, cat_val, X_val_raw.index)
    test_processed = assemble(test_numeric, cat_test, X_test_raw.index)

    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(train_processed),
        columns=X_train_raw.columns,
        index=train_processed.index,
    )
    X_val = pd.DataFrame(
        scaler.transform(val_processed),
        columns=X_train_raw.columns,
        index=val_processed.index,
    )
    X_test = pd.DataFrame(
        scaler.transform(test_processed),
        columns=X_train_raw.columns,
        index=test_processed.index,
    )

    X_full = pd.concat([X_train, X_val], axis=0, ignore_index=True)
    y_full = pd.concat([y_train, y_val], axis=0, ignore_index=True)

    return EnhancedDataset(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train,
        X_val=X_val.reset_index(drop=True),
        y_val=y_val,
        X_full=X_full,
        y_full=y_full,
        X_test=X_test.reset_index(drop=True),
        test_ids=test_ids,
        scaler=scaler,
        imputer=imputer,
        label_encoders=label_encoders,
        feature_names=list(X_train_raw.columns),
        engineered_train=engineered_train,
        engineered_test=engineered_test,
        raw_feature_frames={
            "train": train_processed,
            "val": val_processed,
            "test": test_processed,
        },
    )
