"""Regression tests for Phase 3 & 4 release audit fixes."""
import os
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.core.security import validate_path_safety


def _register(client: TestClient, email: str, pw: str = "StrongPass123!"):
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": pw, "display_name": email.split("@")[0]},
    )
    assert r.status_code == 200, r.text
    client.headers["X-CSRF-Token"] = r.json()["csrf_token"]
    return r.json()


def test_validate_path_safety_rejects_sibling_prefix(tmp_path):
    allowed = tmp_path / "storage"
    allowed.mkdir()
    sibling = tmp_path / "storage_evil"
    sibling.mkdir()
    bad_file = sibling / "secret.txt"
    bad_file.write_text("nope", encoding="utf-8")
    good_file = allowed / "ok.txt"
    good_file.write_text("ok", encoding="utf-8")

    assert validate_path_safety(good_file, allowed) is True
    assert validate_path_safety(bad_file, allowed) is False


def test_models_endpoint_and_chat_enforce_ownership(tmp_path, monkeypatch):
    from app import main as main_mod
    from app.core import database as db_mod
    from app.core.config import settings

    old_db = settings.DATABASE_URL
    old_storage = settings.STORAGE_PATH
    settings.DATABASE_URL = f"sqlite:///{(tmp_path / 'own.db').as_posix()}"
    settings.STORAGE_PATH = str(tmp_path / "storage")
    os.makedirs(settings.STORAGE_PATH, exist_ok=True)
    db_mod._engine = None
    db_mod._SessionLocal = None

    try:
        with TestClient(main_mod.app) as ca, TestClient(main_mod.app) as cb:
            _register(ca, "owner@example.com")
            _register(cb, "intruder@example.com")

            csv_data = "CustomerID,x1,x2,y\n" + "\n".join(
                f"{i},{i * 0.5},{i % 3},{'Yes' if i % 2 == 0 else 'No'}" for i in range(40)
            )
            ru = ca.post("/api/datasets/upload", files={"file": ("d.csv", csv_data.encode(), "text/csv")})
            assert ru.status_code == 200, ru.text
            ds_id = ru.json()["id"]

            re_ = ca.post(
                "/api/experiments",
                json={"name": "OwnerExp", "dataset_id": ds_id, "target_column": "y", "problem_type": "classification"},
            )
            assert re_.status_code == 200, re_.text
            exp_id = re_.json()["id"]

            # Owner can access /models
            assert ca.get(f"/api/experiments/{exp_id}/models").status_code == 200
            # Another user MUST get 404 on /models
            assert cb.get(f"/api/experiments/{exp_id}/models").status_code == 404
            # Another user MUST get 404 when passing owner's experiment_id to /chat
            rc = cb.post(
                "/api/chat",
                json={"message": "Tell me about this experiment", "experiment_id": exp_id, "context_mode": "project"},
            )
            assert rc.status_code == 404
    finally:
        settings.DATABASE_URL = old_db
        settings.STORAGE_PATH = old_storage
        db_mod._engine = None
        db_mod._SessionLocal = None


def test_target_validation_rejects_one_class_rare_class_and_missing(tmp_path):
    from app import main as main_mod
    from app.core import database as db_mod
    from app.core.config import settings

    old_db = settings.DATABASE_URL
    old_storage = settings.STORAGE_PATH
    settings.DATABASE_URL = f"sqlite:///{(tmp_path / 'tgt.db').as_posix()}"
    settings.STORAGE_PATH = str(tmp_path / "storage")
    os.makedirs(settings.STORAGE_PATH, exist_ok=True)
    db_mod._engine = None
    db_mod._SessionLocal = None

    try:
        with TestClient(main_mod.app) as client:
            _register(client, "val@example.com")

            one_cls = "x1,x2,target\n" + "\n".join(f"{i},{i % 3},Yes" for i in range(30))
            r1 = client.post("/api/datasets/upload", files={"file": ("one.csv", one_cls.encode(), "text/csv")})
            assert r1.status_code == 200
            ds1 = r1.json()["id"]

            bad1 = client.post(
                "/api/experiments",
                json={"name": "OneCls", "dataset_id": ds1, "target_column": "target", "problem_type": "classification"},
            )
            assert bad1.status_code == 400
            assert "only 1 unique value" in bad1.json()["detail"].lower()

            bad_missing = client.post(
                "/api/experiments",
                json={"name": "NoCol", "dataset_id": ds1, "target_column": "nope", "problem_type": "classification"},
            )
            assert bad_missing.status_code == 400
            assert "not found" in bad_missing.json()["detail"].lower()

            rare = "x1,x2,target\n" + "\n".join(f"{i},{i % 3},Yes" for i in range(29)) + "\n99,1,No"
            r2 = client.post("/api/datasets/upload", files={"file": ("rare.csv", rare.encode(), "text/csv")})
            assert r2.status_code == 200
            ds2 = r2.json()["id"]
            bad_rare = client.post(
                "/api/experiments",
                json={"name": "Rare", "dataset_id": ds2, "target_column": "target", "problem_type": "classification"},
            )
            assert bad_rare.status_code == 400
            assert "at least 2 rows" in bad_rare.json()["detail"].lower()
    finally:
        settings.DATABASE_URL = old_db
        settings.STORAGE_PATH = old_storage
        db_mod._engine = None
        db_mod._SessionLocal = None


def test_benchmarks_summary_serves_foldsafe_results():
    from app import main as main_mod

    with TestClient(main_mod.app) as client:
        r = client.get("/api/experiments/benchmarks/summary")
        assert r.status_code == 200
        data = r.json()
        wine = (data.get("datasets") or {}).get("winequality_red") or {}
        # Fold-safe benchmark runs winequality_red as classification (f1_weighted), not old RMSE
        assert wine.get("primary_metric") == "f1_weighted"


def test_predict_does_not_guess_meaning_for_numeric_classes(tmp_path):
    from app import main as main_mod
    from app.core import database as db_mod
    from app.core.config import settings

    old_db = settings.DATABASE_URL
    old_storage = settings.STORAGE_PATH
    settings.DATABASE_URL = f"sqlite:///{(tmp_path / 'pred_lbl.db').as_posix()}"
    settings.STORAGE_PATH = str(tmp_path / "storage")
    os.makedirs(settings.STORAGE_PATH, exist_ok=True)
    db_mod._engine = None
    db_mod._SessionLocal = None

    try:
        with TestClient(main_mod.app) as client:
            _register(client, "lbl@example.com")

            # Numeric 0/1 target with NO text label meanings in dataset
            num_csv = "Age,Spend,Churn\n" + "\n".join(
                f"{20 + i},{100 + i * 5},{0 if i % 2 == 0 else 1}" for i in range(40)
            )
            r_up = client.post("/api/datasets/upload", files={"file": ("num.csv", num_csv.encode(), "text/csv")})
            assert r_up.status_code == 200
            r_exp = client.post("/api/experiments", json={
                "name": "NumCls", "dataset_id": r_up.json()["id"],
                "target_column": "Churn", "problem_type": "classification",
            })
            assert r_exp.status_code == 200
            eid = r_exp.json()["id"]
            assert client.post(f"/api/experiments/{eid}/train?fast_demo=true&wait=true").status_code == 200
            rp = client.post(f"/api/experiments/{eid}/predict", json={"Age": 30, "Spend": 150})
            assert rp.status_code == 200, rp.text
            body = rp.json()
            assert body["prediction_label_known"] is False
            assert body["prediction_display"].startswith("Predicted class:")
            assert "no churn" not in body["target_column_explanation"].lower()

            # Text target ("Stay"/"Leave") directly present in dataset
            txt_csv = "Age,Spend,Churn\n" + "\n".join(
                f"{20 + i},{100 + i * 5},{'Stay' if i % 2 == 0 else 'Leave'}" for i in range(40)
            )
            r_up2 = client.post("/api/datasets/upload", files={"file": ("txt.csv", txt_csv.encode(), "text/csv")})
            assert r_up2.status_code == 200
            r_exp2 = client.post("/api/experiments", json={
                "name": "TxtCls", "dataset_id": r_up2.json()["id"],
                "target_column": "Churn", "problem_type": "classification",
            })
            assert r_exp2.status_code == 200
            eid2 = r_exp2.json()["id"]
            assert client.post(f"/api/experiments/{eid2}/train?fast_demo=true&wait=true").status_code == 200
            rp2 = client.post(f"/api/experiments/{eid2}/predict", json={"Age": 30, "Spend": 150})
            assert rp2.status_code == 200, rp2.text
            body2 = rp2.json()
            assert body2["prediction_label_known"] is True
            assert body2["prediction"] in ("Stay", "Leave")
    finally:
        settings.DATABASE_URL = old_db
        settings.STORAGE_PATH = old_storage
        db_mod._engine = None
        db_mod._SessionLocal = None
