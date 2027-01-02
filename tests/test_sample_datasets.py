"""Tests for built-in scikit-learn sample datasets."""
import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))


def _register(client: TestClient, email: str, pw: str = "StrongPass123!"):
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": pw, "display_name": email.split("@")[0]},
    )
    assert r.status_code == 200, r.text
    client.headers["X-CSRF-Token"] = r.json()["csrf_token"]
    return r.json()


def test_sample_datasets_catalog_and_idempotent_private_copy(tmp_path):
    from app import main as main_mod
    from app.core import database as db_mod
    from app.core.config import settings

    old_db = settings.DATABASE_URL
    old_storage = settings.STORAGE_PATH
    settings.DATABASE_URL = f"sqlite:///{(tmp_path / 'samples.db').as_posix()}"
    settings.STORAGE_PATH = str(tmp_path / "storage")
    os.makedirs(settings.STORAGE_PATH, exist_ok=True)
    db_mod._engine = None
    db_mod._SessionLocal = None

    try:
        with TestClient(main_mod.app) as ca, TestClient(main_mod.app) as cb:
            _register(ca, "sample_a@example.com")
            _register(cb, "sample_b@example.com")

            cat = ca.get("/api/datasets/samples")
            assert cat.status_code == 200
            samples = {s["key"]: s for s in cat.json()["samples"]}
            assert set(samples.keys()) == {"iris", "wine", "breast_cancer", "diabetes"}
            assert "not medical advice" in samples["breast_cancer"]["warning"].lower()
            assert samples["diabetes"]["problem_type"] == "regression"

            # Clicking "Use this" twice for User A must NOT create duplicates
            r1 = ca.post("/api/datasets/samples/iris/use")
            r2 = ca.post("/api/datasets/samples/iris/use")
            assert r1.status_code == 200 and r2.status_code == 200
            assert r1.json()["id"] == r2.json()["id"]
            assert r1.json()["already_existed"] is False
            assert r2.json()["already_existed"] is True
            assert r1.json()["suggested_target"] == "species"

            # User B gets their own separate private copy
            rb = cb.post("/api/datasets/samples/iris/use")
            assert rb.status_code == 200
            assert rb.json()["id"] != r1.json()["id"]
            assert cb.get(f"/api/datasets/{r1.json()['id']}").status_code == 404

            # Verify readable class names (setosa, benign/malignant) — not raw 0/1
            r_bc = ca.post("/api/datasets/samples/breast_cancer/use")
            assert r_bc.status_code == 200
            exp = ca.post("/api/experiments", json={
                "name": "IrisTest",
                "dataset_id": r1.json()["id"],
                "target_column": "species",
                "problem_type": "classification",
            })
            assert exp.status_code == 200
            eid = exp.json()["id"]
            assert ca.post(f"/api/experiments/{eid}/train?fast_demo=true&wait=true").status_code == 200
            schema = ca.get(f"/api/experiments/{eid}/input-schema").json()["fields"]
            inp = {f["name"]: f["typical_value"] for f in schema}
            rp = ca.post(f"/api/experiments/{eid}/predict", json=inp)
            assert rp.status_code == 200, rp.text
            assert rp.json()["prediction"] in ("setosa", "versicolor", "virginica")
            assert rp.json()["prediction_label_known"] is True
    finally:
        settings.DATABASE_URL = old_db
        settings.STORAGE_PATH = old_storage
        db_mod._engine = None
        db_mod._SessionLocal = None
