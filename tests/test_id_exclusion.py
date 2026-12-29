"""Tests ensuring ID columns (including camelCase/concatenated like CustomerID)
are detected as id_like and excluded from training, feature engineering, and prediction forms.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.services.profiler import DatasetProfiler
from app.services.preprocessor import PreprocessingEngine
from app.services.feature_engineer import FeatureEngineer


def _make_churn_like_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    return pd.DataFrame({
        "CustomerID": np.arange(1000, 1000 + n),
        "user_id": [f"u_{i}" for i in range(n)],
        "Age": rng.randint(20, 65, size=n),
        "Income": rng.randint(25000, 120000, size=n),
        "valid": rng.choice([0, 1], size=n),
        "Churn": rng.choice([0, 1], size=n),
    })


def test_profiler_detects_customer_id_and_ignores_normal_words():
    df = _make_churn_like_df()
    profile = DatasetProfiler().profile(df)
    by_name = {cp["name"]: cp["inferred_type"] for cp in profile["column_profiles"]}

    assert by_name["CustomerID"] == "id_like"
    assert by_name["user_id"] == "id_like"
    # Normal words ending in 'id' must not be wrongly flagged as IDs
    assert by_name["valid"] != "id_like"
    assert by_name["Age"] == "numerical"
    assert by_name["Income"] == "numerical"


def test_customer_id_excluded_from_preprocessing_and_feature_engineering():
    df = _make_churn_like_df()
    profile = DatasetProfiler().profile(df)
    col_profiles = profile["column_profiles"]

    eng = FeatureEngineer().fit(df, col_profiles, "Churn")
    assert all("CustomerID" not in f for f in eng.numeric_new_features)
    assert all("user_id" not in f for f in eng.numeric_new_features)

    prep = PreprocessingEngine()
    prep.build_and_fit(
        eng.transform(df),
        "Churn",
        col_profiles,
        "classification",
        extra_numeric=eng.numeric_new_features,
        feature_engineer=eng,
    )
    assert "CustomerID" in prep.dropped_columns
    assert "user_id" in prep.dropped_columns
    assert "CustomerID" not in prep.summary["numerical_columns"]
    assert "user_id" not in prep.summary["categorical_columns"]
    assert all("CustomerID" not in c for c in prep.summary["engineered_columns"])


def test_prediction_schema_excludes_customer_id():
    from app.api.experiments import _NON_INPUT_COLUMN_TYPES

    df = _make_churn_like_df()
    profile = DatasetProfiler().profile(df)
    expected = [
        cp["name"]
        for cp in profile["column_profiles"]
        if cp["name"] != "Churn" and cp.get("inferred_type") not in _NON_INPUT_COLUMN_TYPES
    ]
    assert "CustomerID" not in expected
    assert "user_id" not in expected
    assert "Age" in expected
    assert "Income" in expected
