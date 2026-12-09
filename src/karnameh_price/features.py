"""The ONE feature definition of the price model, shared by training and serving.

Nothing in here reads a file or learns anything by itself: build_features() returns
an unfitted transformer, the training job fits it on the training rows only, and the
fitted copy travels inside the saved pipeline to the serving side.
"""
from __future__ import annotations

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer,
    OneHotEncoder
)

MISSING = "unknown"


def clean_categories(frame: pd.DataFrame) -> pd.DataFrame:
    """The categorical columns of ``frame``, cleaned the same way for every row.

    Each value is stripped of surrounding spaces and lower-cased; a missing or empty
    value becomes MISSING. Works for one row as well as for thousands, whatever the
    dtype pandas guessed for a column. The input frame is left untouched.
    """
    cleaned = frame.copy()
    for column in cleaned.columns:
        cleaned[column] = (
            cleaned[column]
            .astype("string")
            .str.strip()
            .str.lower()
            .replace("", MISSING)
            .fillna(MISSING)
        )
    return cleaned
    #raise NotImplementedError("clean_categories is not implemented yet")


def build_features(feature_cfg: dict):
    """An unfitted scikit-learn transformer for the columns named in ``feature_cfg``.

    numeric columns (feature_cfg["numeric"]): median of the fitted rows for a missing
    value, then standard scaling; categorical columns (feature_cfg["categorical"]):
    clean_categories, then one-hot encoding that gives an unseen value all zeros.
    Output: a dense matrix, the numeric columns first, then the one-hot columns.
    """
    numeric = feature_cfg["numeric"]
    categorical = feature_cfg["categorical"]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("cleaner", FunctionTransformer(
            clean_categories,
            validate=False
        )),
        ("onehot", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric),
            ("categorical", categorical_pipeline, categorical)
        ],
        remainder="drop",
        sparse_threshold=0.0
    )

    return transformer
    #raise NotImplementedError("build_features is not implemented yet")
