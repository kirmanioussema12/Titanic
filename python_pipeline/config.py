"""Shared paths and model settings for both Titanic notebooks."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SINGLE_PATH = REPO_ROOT / "titanic.csv"
CANDIDATE_SINGLE_PATHS = [
    REPO_ROOT / "titanic.csv",
    REPO_ROOT / "Titanic.csv",
    REPO_ROOT / "Data" / "train.csv",
    REPO_ROOT / "data" / "train.csv",
    REPO_ROOT / "train.csv",
]
CANDIDATE_TRAIN_PATHS = [
    REPO_ROOT / "Data" / "train.csv",
    REPO_ROOT / "data" / "train.csv",
    REPO_ROOT / "train.csv",
    REPO_ROOT / "titanic.csv",
]
CANDIDATE_TEST_PATHS = [
    REPO_ROOT / "Data" / "test.csv",
    REPO_ROOT / "data" / "test.csv",
    REPO_ROOT / "test.csv",
]

RANDOM_STATE = 42
BASIC_RANDOM_STATE = 5
TEST_SIZE = 0.2

BASIC_FEATURES = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
    "title",
    "familysize",
]

TITLE_MAPPING = {
    "Mr": "Mr",
    "Mrs": "Mrs",
    "Miss": "Miss",
    "Master": "Master",
    "Lady": "Royalty",
    "Countess": "Royalty",
    "Capt": "Officer",
    "Col": "Officer",
    "Don": "Nobility",
    "Dr": "Officer",
    "Major": "Officer",
    "Rev": "Officer",
    "Sir": "Royalty",
    "Jonkheer": "Nobility",
    "Dona": "Nobility",
    "Mme": "Mrs",
    "Mlle": "Miss",
    "Ms": "Mrs",
}

BASIC_TITLE_REPLACE_OTHERS = [
    "Dr",
    "Rev",
    "Col",
    "Major",
    "Countess",
    "Sir",
    "Jonkheer",
    "Lady",
    "Capt",
    "Don",
    "Dona",
]

# Kaggle/test files sometimes omit Survived; enhanced preprocessing uses these.
COLUMN_ALIASES = {
    "PassengerId": "passengerid",
    "Survived": "survived",
    "Pclass": "pclass",
    "Name": "name",
    "Sex": "sex",
    "Age": "age",
    "SibSp": "sibsp",
    "Parch": "parch",
    "Ticket": "ticket",
    "Fare": "fare",
    "Cabin": "cabin",
    "Embarked": "embarked",
}
