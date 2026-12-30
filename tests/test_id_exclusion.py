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


def test_customer_id_never_reaches_model_in_cv_train_test_or_form(tmp_path):
    """Strict end-to-end guard: fails if CustomerID appears in ANY CV fold,
    final training/test matrices, saved metadata features, or prediction form."""
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    from conftest import authenticate_test_client
    from app.core.config import settings
    from app.core import database as db_mod
    from app.services.fold_safe import FoldSafeFeaturePreprocessor
    from app.main import app

    seen_fold_features = []
    orig_record_fit = FoldSafeFeaturePreprocessor._record_fit

    def spy_record_fit(self, frame):
        seen_fold_features.append(list(self.feature_names_out_))
        return orig_record_fit(self, frame)

    saved_db = settings.DATABASE_URL
    saved_storage = settings.STORAGE_PATH
    settings.DATABASE_URL = f"sqlite:///{(tmp_path / 'custid_guard.db').as_posix()}"
    settings.STORAGE_PATH = str(tmp_path)
    db_mod._engine = None
    db_mod._SessionLocal = None
    try:
        csv_bytes = _make_churn_like_df(100).to_csv(index=False).encode("utf-8")
        with patch.object(FoldSafeFeaturePreprocessor, "_record_fit", spy_record_fit):
            with TestClient(app) as client:
                authenticate_test_client(client, "custid_guard@example.com")
                up = client.post("/api/datasets/upload", files={"file": ("c.csv", csv_bytes, "text/csv")})
                assert up.status_code == 200, up.text
                ds_id = up.json()["id"]

                exp = client.post("/api/experiments", json={
                    "dataset_id": ds_id,
                    "name": "CustomerID Guard",
                    "target_column": "Churn",
                    "problem_type": "classification",
                    "primary_metric": "f1_weighted",
                    "n_folds": 3,
                    "n_trials": 2,
                })
                assert exp.status_code == 200, exp.text
                exp_id = exp.json()["id"]

                tr = client.post(f"/api/experiments/{exp_id}/train?fast_demo=true&wait=true")
                assert tr.status_code == 200, tr.text

                # 1. Every CV fold + final fit seen by FoldSafeFeaturePreprocessor
                assert len(seen_fold_features) >= 3, "Expected CV folds to be recorded"
                for cols in seen_fold_features:
                    assert all("customerid" not in c.lower() for c in cols), f"CustomerID leaked into fold: {cols}"
                    assert all("user_id" not in c.lower() for c in cols), f"user_id leaked into fold: {cols}"

                # 2. Final preprocessing summary & saved metadata
                res = client.get(f"/api/experiments/{exp_id}/results").json()
                prep = res["preprocessing_summary"]
                assert "CustomerID" in prep["dropped_columns"]
                assert "user_id" in prep["dropped_columns"]
                used_cols = prep["numerical_columns"] + prep["categorical_columns"] + prep["text_columns"]
                assert all("customerid" not in c.lower() for c in used_cols)
                assert all("user_id" not in c.lower() for c in used_cols)

                # 3. Prediction form schema
                schema = client.get(f"/api/experiments/{exp_id}/input-schema").json()
                form_cols = [f["name"] for f in schema["fields"]]
                assert all("customerid" not in c.lower() for c in form_cols)
                assert all("user_id" not in c.lower() for c in form_cols)
                assert "Age" in form_cols and "Income" in form_cols

                # 4. Saved metadata JSON features
                meta = client.get(f"/api/experiments/{exp_id}/download-metadata").json()
                assert all("customerid" not in c.lower() for c in meta["features"])
                assert all("user_id" not in c.lower() for c in meta["features"])
    finally:
        settings.DATABASE_URL = saved_db
        settings.STORAGE_PATH = saved_storage
        db_mod._engine = None
        db_mod._SessionLocal = None
