"""Comprehensive multi-user SaaS tests: auth, CSRF, isolation, quotas, jobs, admin."""
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import pandas as pd
import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def saas_env(tmp_path):
    from app.core.config import settings
    from app.core import database as db_mod
    from app.api import experiments as exp_mod
    from app.api import chat as chat_mod

    saved = {
        "DATABASE_URL": settings.DATABASE_URL,
        "STORAGE_PATH": settings.STORAGE_PATH,
        "DEBUG": settings.DEBUG,
        "LLM_PROVIDER": settings.LLM_PROVIDER,
        "GEMINI_API_KEY": settings.GEMINI_API_KEY,
        "OPENAI_API_KEY": settings.OPENAI_API_KEY,
        "SMTP_HOST": settings.SMTP_HOST,
        "SMTP_FROM": settings.SMTP_FROM,
        "LOGIN_MAX_ATTEMPTS": settings.LOGIN_MAX_ATTEMPTS,
    }
    settings.DATABASE_URL = f"sqlite:///{(tmp_path / 'saas.db').as_posix()}"
    settings.STORAGE_PATH = str(tmp_path / "storage")
    settings.DEBUG = True
    settings.LLM_PROVIDER = "fallback"
    settings.GEMINI_API_KEY = ""
    settings.OPENAI_API_KEY = ""
    settings.SMTP_HOST = ""
    settings.SMTP_FROM = ""
    settings.LOGIN_MAX_ATTEMPTS = 5

    db_mod._engine = None
    db_mod._SessionLocal = None
    exp_mod._experiment_cache.clear()
    exp_mod.reset_predict_rate_limits()
    chat_mod.reset_chat_rate_limits()

    from app.main import app

    try:
        with TestClient(app) as _c:
            yield app, tmp_path
    finally:
        for k, v in saved.items():
            setattr(settings, k, v)
        from app.core import job_queue as jq_mod
        jq_mod.stop_worker()
        db_mod._engine = None
        db_mod._SessionLocal = None
        exp_mod._experiment_cache.clear()
        exp_mod.reset_predict_rate_limits()
        chat_mod.reset_chat_rate_limits()


def _register_client(app, email: str, password: str = "StrongPass123!", name: str = "User"):
    c = TestClient(app)
    r = c.post("/api/auth/register", json={"email": email, "password": password, "display_name": name})
    assert r.status_code == 200, r.text
    csrf = r.json()["csrf_token"]
    c.headers["X-CSRF-Token"] = csrf
    return c, r.json()["user"]


def _small_csv() -> bytes:
    df = pd.DataFrame({
        "a": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] * 3,
        "b": [10.0, 20.0, 15.0, 30.0, 12.0, 28.0, 11.0, 29.0, 14.0, 25.0, 13.0, 27.0] * 3,
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1] * 3,
    })
    return df.to_csv(index=False).encode("utf-8")


def test_unauthenticated_blocked_and_security_headers(saas_env):
    app, _ = saas_env
    c = TestClient(app)
    assert c.get("/api/datasets").status_code == 401
    assert c.get("/api/experiments").status_code == 401
    assert c.get("/api/chat/conversations").status_code == 401
    assert c.post("/api/chat", json={"message": "hi"}).status_code == 401
    assert c.get("/api/reports/report_1.html").status_code == 401
    assert c.get("/api/predictions/preds_1.csv").status_code == 401

    health = c.get("/api/health")
    assert health.status_code == 200
    assert health.headers.get("x-content-type-options") == "nosniff"
    assert health.headers.get("x-frame-options") == "DENY"
    assert "referrer-policy" in health.headers


def test_csrf_required_on_mutating_requests(saas_env):
    app, _ = saas_env
    c, _ = _register_client(app, "csrf@example.com")
    c.headers.pop("X-CSRF-Token", None)
    r = c.post("/api/chat/conversations", json={"title": "Forged"})
    assert r.status_code == 403


def test_login_rate_limit_and_password_reset_and_verify(saas_env):
    app, _ = saas_env
    from app.core.auth import create_auth_token
    from app.core.database import get_session_factory

    c, user = _register_client(app, "alice@example.com", "OldPassword1!")
    fp = c.post("/api/auth/forgot-password", json={"email": "alice@example.com"})
    assert fp.status_code == 200
    assert fp.json()["email_sent"] is False

    db = get_session_factory()()
    try:
        vtok = create_auth_token(db, user["id"], "verify_email", ttl_hours=24)
        rtok = create_auth_token(db, user["id"], "reset_password", ttl_hours=1)
    finally:
        db.close()

    assert c.post("/api/auth/verify-email", json={"token": vtok}).status_code == 200
    assert c.get("/api/auth/me").json()["user"]["email_verified"] is True

    assert c.post("/api/auth/reset-password", json={"token": rtok, "new_password": "NewPassword2!"}).status_code == 200
    assert c.post("/api/auth/reset-password", json={"token": rtok, "new_password": "ThirdPassword3!"}).status_code == 400

    anon = TestClient(app)
    for _ in range(5):
        r = anon.post("/api/auth/login", json={"email": "bob@example.com", "password": "wrong"})
        assert r.status_code == 401
    assert anon.post("/api/auth/login", json={"email": "bob@example.com", "password": "wrong"}).status_code == 429

    ok_client = TestClient(app)
    ok = ok_client.post("/api/auth/login", json={"email": "alice@example.com", "password": "NewPassword2!"})
    assert ok.status_code == 200
    assert "password_hash" not in ok.text


def test_strict_cross_user_isolation_and_delete_account(saas_env):
    app, tmp_path = saas_env
    client_a, _ = _register_client(app, "usera@example.com", name="Alice")
    client_b, _ = _register_client(app, "userb@example.com", name="Bob")

    up = client_a.post("/api/datasets/upload", files={"file": ("private.csv", io.BytesIO(_small_csv()), "text/csv")})
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]

    exp_res = client_a.post("/api/experiments", json={
        "name": "Alice Secret",
        "dataset_id": ds_id,
        "target_column": "target",
        "problem_type": "classification",
        "primary_metric": "f1_weighted",
    })
    assert exp_res.status_code == 200, exp_res.text
    exp_id = exp_res.json()["id"]

    tr = client_a.post(f"/api/experiments/{exp_id}/train?fast_demo=true&wait=true")
    assert tr.status_code == 200, tr.text

    rep = client_a.get(f"/api/experiments/{exp_id}/report")
    assert rep.status_code == 200, rep.text
    rep_url = rep.json()["report_url"]

    conv = client_a.post("/api/chat/conversations", json={"title": "Secret Chat", "experiment_id": exp_id})
    assert conv.status_code == 200
    conv_id = conv.json()["conversation"]["id"]

    assert client_b.get("/api/datasets").json() == []
    assert client_b.get(f"/api/datasets/{ds_id}").status_code == 404
    assert client_b.delete(f"/api/datasets/{ds_id}").status_code == 404
    assert client_b.get(f"/api/datasets/{ds_id}/profile").status_code == 404
    assert client_b.get("/api/experiments").json()["experiments"] == []
    assert client_b.get(f"/api/experiments/{exp_id}").status_code == 404
    assert client_b.delete(f"/api/experiments/{exp_id}").status_code == 404
    assert client_b.get(f"/api/experiments/{exp_id}/results").status_code == 404
    assert client_b.get(f"/api/experiments/{exp_id}/report").status_code == 404
    assert client_b.get(f"/api/experiments/{exp_id}/download-model").status_code == 404
    assert client_b.get(f"/api/experiments/{exp_id}/download-metadata").status_code == 404
    assert client_b.post(f"/api/experiments/{exp_id}/predict", json={"a": 1, "b": 10.0}).status_code == 404
    assert client_b.get(rep_url).status_code == 404
    assert client_b.get(f"/api/chat/conversations/{conv_id}").status_code == 404
    assert client_b.delete(f"/api/chat/conversations/{conv_id}").status_code == 404
    assert client_b.post("/api/chat/conversations", json={"title": "Spy", "experiment_id": exp_id}).status_code == 404

    assert client_a.get(rep_url).status_code == 200

    ds_dir = tmp_path / "storage" / "datasets"
    assert any(ds_dir.iterdir())
    del_res = client_a.request("DELETE", "/api/auth/account", json={"password": "StrongPass123!"})
    assert del_res.status_code == 200, del_res.text
    assert not list(ds_dir.glob("*.csv"))


def test_admin_console_hides_passwords_and_disables_accounts(saas_env):
    app, _ = saas_env
    from app.core.database import User, get_session_factory

    client_admin, u_admin = _register_client(app, "owner@example.com", name="Owner")
    client_user, u_user = _register_client(app, "member@example.com", name="Member")

    assert client_user.get("/api/auth/admin/users").status_code == 403

    db = get_session_factory()()
    try:
        u = db.query(User).filter(User.id == u_admin["id"]).first()
        u.is_admin = True
        db.commit()
    finally:
        db.close()

    res = client_admin.get("/api/auth/admin/users")
    assert res.status_code == 200
    assert "password_hash" not in res.text
    assert res.json()["total"] == 2

    dis = client_admin.patch(f"/api/auth/admin/users/{u_user['id']}", json={"is_active": False})
    assert dis.status_code == 200
    assert client_user.get("/api/datasets").status_code == 401


def test_job_queue_and_restart_recovery(saas_env):
    app, _ = saas_env
    from app.core.database import TrainingJob, get_session_factory
    from app.core.job_queue import recover_interrupted_jobs

    c, _ = _register_client(app, "jobs@example.com")
    up = c.post("/api/datasets/upload", files={"file": ("jobs.csv", io.BytesIO(_small_csv()), "text/csv")})
    exp = c.post("/api/experiments", json={"name": "Job Exp", "dataset_id": up.json()["id"], "target_column": "target"})
    exp_id = exp.json()["id"]

    queued = c.post(f"/api/experiments/{exp_id}/train?fast_demo=true")
    assert queued.status_code == 200, queued.text
    assert queued.json()["status"] == "queued"

    db = get_session_factory()()
    try:
        job = db.query(TrainingJob).filter(TrainingJob.experiment_id == exp_id).first()
        job.status = "running"
        db.commit()
    finally:
        db.close()

    assert recover_interrupted_jobs() >= 1
    status = c.get(f"/api/experiments/{exp_id}/job").json()
    assert status["job"]["status"] == "failed"
    assert "restarted" in (status["job"]["error_message"] or "").lower()
