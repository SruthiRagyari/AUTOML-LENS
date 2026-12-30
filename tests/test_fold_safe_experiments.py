"""Verify /api/experiments/{id}/train uses fold-safe CV (preprocessing fitted per fold)."""
import os
import sys
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from conftest import authenticate_test_client


def _make_df(n: int = 80) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    x1 = rng.randn(n)
    x2 = rng.uniform(0, 10, size=n)
    y = ((x1 + 0.3 * x2 + rng.randn(n) * 0.4) > 1.5).astype(int)
    return pd.DataFrame({
        "CustomerID": np.arange(1, n + 1),
        "x1": x1,
        "x2": x2,
        "cat": rng.choice(["A", "B", "C"], size=n),
        "target": y,
    })


def test_train_endpoint_enables_fold_safe_preprocessing(tmp_path):
    from app.core.config import settings
    from app.core import database as db_mod
    from app.main import app

    saved_db = settings.DATABASE_URL
    saved_storage = settings.STORAGE_PATH
    settings.DATABASE_URL = f"sqlite:///{(tmp_path / 'fold_safe_api.db').as_posix()}"
    settings.STORAGE_PATH = str(tmp_path)
    db_mod._engine = None
    db_mod._SessionLocal = None
    try:
        csv_bytes = _make_df().to_csv(index=False).encode("utf-8")
        with TestClient(app) as client:
            authenticate_test_client(client, "fold_safe@example.com")
            up = client.post("/api/datasets/upload", files={"file": ("fs.csv", csv_bytes, "text/csv")})
            assert up.status_code == 200, up.text
            ds_id = up.json()["id"]

            exp = client.post("/api/experiments", json={
                "dataset_id": ds_id,
                "name": "Fold Safe Check",
                "target_column": "target",
                "problem_type": "classification",
                "primary_metric": "f1_weighted",
                "n_folds": 3,
                "n_trials": 3,
            })
            assert exp.status_code == 200, exp.text
            exp_id = exp.json()["id"]

            tr = client.post(f"/api/experiments/{exp_id}/train?fast_demo=true&wait=true")
            assert tr.status_code == 200, tr.text

            res = client.get(f"/api/experiments/{exp_id}/results")
            assert res.status_code == 200, res.text
            data = res.json()
            completed = [m for m in data["models"] if m["status"] == "COMPLETED"]
            assert completed
            # Every optimized model must prove CV refit preprocessing per fold
            for m in completed:
                assert m["optimization"]["fold_safe_preprocessing"] is True
                assert m["selection_score"] is not None
            assert data["selection"]["holdout_used_for_selection"] is False
            assert "CustomerID" in data["preprocessing_summary"]["dropped_columns"]
    finally:
        settings.DATABASE_URL = saved_db
        settings.STORAGE_PATH = saved_storage
        db_mod._engine = None
        db_mod._SessionLocal = None
