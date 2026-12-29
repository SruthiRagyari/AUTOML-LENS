"""Security, admin token, rate limit, and chat schema validation tests."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from app.core.config import settings
    from app.core import database as database_module
    from app.api import experiments as experiments_api
    from app.api import chat as chat_api

    tmp_dir = tmp_path_factory.mktemp("security_limits_test")
    saved = {
        "DATABASE_URL": settings.DATABASE_URL,
        "STORAGE_PATH": settings.STORAGE_PATH,
        "DEBUG": settings.DEBUG,
        "ADMIN_TOKEN": settings.ADMIN_TOKEN,
        "LLM_PROVIDER": settings.LLM_PROVIDER,
        "GEMINI_API_KEY": settings.GEMINI_API_KEY,
        "OPENAI_API_KEY": settings.OPENAI_API_KEY,
        "CHAT_RATE_LIMIT_PER_MINUTE": settings.CHAT_RATE_LIMIT_PER_MINUTE,
        "CHAT_DAILY_LIMIT_PER_VISITOR": settings.CHAT_DAILY_LIMIT_PER_VISITOR,
        "CHAT_DAILY_CAP": settings.CHAT_DAILY_CAP,
    }
    settings.DATABASE_URL = f"sqlite:///{(tmp_dir / 'test.db').as_posix()}"
    settings.STORAGE_PATH = str(tmp_dir)
    settings.LLM_PROVIDER = "fallback"
    settings.GEMINI_API_KEY = ""
    settings.OPENAI_API_KEY = ""
    database_module._engine = None
    database_module._SessionLocal = None
    experiments_api._experiment_cache.clear()
    chat_api.reset_chat_rate_limits()

    from app.main import app

    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        for key, value in saved.items():
            setattr(settings, key, value)
        database_module._engine = None
        database_module._SessionLocal = None
        experiments_api._experiment_cache.clear()
        chat_api.reset_chat_rate_limits()


@pytest.fixture(autouse=True)
def _reset_state():
    from app.core.config import settings
    from app.api import chat as chat_api

    saved_debug = settings.DEBUG
    saved_token = settings.ADMIN_TOKEN
    saved_min = settings.CHAT_RATE_LIMIT_PER_MINUTE
    saved_vday = settings.CHAT_DAILY_LIMIT_PER_VISITOR
    saved_gday = settings.CHAT_DAILY_CAP
    chat_api.reset_chat_rate_limits()
    try:
        yield
    finally:
        settings.DEBUG = saved_debug
        settings.ADMIN_TOKEN = saved_token
        settings.CHAT_RATE_LIMIT_PER_MINUTE = saved_min
        settings.CHAT_DAILY_LIMIT_PER_VISITOR = saved_vday
        settings.CHAT_DAILY_CAP = saved_gday
        chat_api.reset_chat_rate_limits()


def _csv_file():
    return {"file": ("tiny.csv", b"a,target\n1,0\n2,1\n3,0\n4,1\n", "text/csv")}


def test_production_without_admin_token_refuses_mutations(client):
    from app.core.config import settings

    settings.DEBUG = False
    settings.ADMIN_TOKEN = ""

    assert client.post("/api/datasets/upload", files=_csv_file()).status_code == 503
    assert client.delete("/api/datasets/1").status_code == 503
    assert client.post("/api/experiments", json={"dataset_id": 1, "target_column": "target"}).status_code == 503
    assert client.delete("/api/experiments/1").status_code == 503
    assert client.post("/api/experiments/1/analyze").status_code == 503
    assert client.post("/api/experiments/1/train").status_code == 503
    # Single prediction is public (rate-limited), so it does not require ADMIN_TOKEN
    assert client.post("/api/experiments/1/predict", json={"a": 1}).status_code == 400
    assert client.post("/api/experiments/1/batch-predict", files=_csv_file()).status_code == 503

    # Viewing stays public
    assert client.get("/api/datasets").status_code == 200
    assert client.get("/api/experiments").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["admin_required"] is True
    assert health.json()["admin_configured"] is False


def test_admin_token_required_and_accepted(client):
    from app.core.config import settings

    settings.DEBUG = False
    settings.ADMIN_TOKEN = "test-secret-token"

    # Missing or invalid token -> 401
    assert client.post("/api/datasets/upload", files=_csv_file()).status_code == 401
    assert client.post(
        "/api/datasets/upload",
        files=_csv_file(),
        headers={"X-Admin-Token": "wrong"},
    ).status_code == 401

    # Valid X-Admin-Token succeeds
    up = client.post(
        "/api/datasets/upload",
        files=_csv_file(),
        headers={"X-Admin-Token": "test-secret-token"},
    )
    assert up.status_code == 200, up.text
    ds_id = up.json()["id"]

    # Valid Authorization: Bearer also succeeds
    deleted = client.delete(
        f"/api/datasets/{ds_id}",
        headers={"Authorization": "Bearer test-secret-token"},
    )
    assert deleted.status_code == 200, deleted.text

    # Public reads still work with no token
    assert client.get("/api/datasets").status_code == 200
    assert client.get("/api/experiments").status_code == 200


def test_chat_per_visitor_rate_limit(client):
    from app.core.config import settings

    settings.CHAT_RATE_LIMIT_PER_MINUTE = 2
    settings.CHAT_DAILY_LIMIT_PER_VISITOR = 50
    settings.CHAT_DAILY_CAP = 100

    headers_a = {"X-Forwarded-For": "203.0.113.10"}
    headers_b = {"X-Forwarded-For": "203.0.113.20"}

    assert client.post("/api/chat", json={"message": "hello 1"}, headers=headers_a).status_code == 200
    assert client.post("/api/chat", json={"message": "hello 2"}, headers=headers_a).status_code == 200
    limited = client.post("/api/chat", json={"message": "hello 3"}, headers=headers_a)
    assert limited.status_code == 429
    assert "Retry-After" in limited.headers

    # A different visitor IP is unaffected
    assert client.post("/api/chat", json={"message": "hi from b"}, headers=headers_b).status_code == 200


def test_chat_daily_caps(client):
    from app.core.config import settings

    settings.CHAT_RATE_LIMIT_PER_MINUTE = 100
    settings.CHAT_DAILY_LIMIT_PER_VISITOR = 2
    settings.CHAT_DAILY_CAP = 3

    h1 = {"X-Forwarded-For": "198.51.100.1"}
    h2 = {"X-Forwarded-For": "198.51.100.2"}

    assert client.post("/api/chat", json={"message": "one"}, headers=h1).status_code == 200
    assert client.post("/api/chat", json={"message": "two"}, headers=h1).status_code == 200
    # Per-visitor daily limit hit
    assert client.post("/api/chat", json={"message": "three"}, headers=h1).status_code == 429

    # Global daily cap (3 total) allows one more from another visitor, then blocks
    assert client.post("/api/chat", json={"message": "four"}, headers=h2).status_code == 200
    assert client.post("/api/chat", json={"message": "five"}, headers=h2).status_code == 429


def test_chat_schema_limits(client):
    # Blank message
    assert client.post("/api/chat", json={"message": "   "}).status_code == 422
    # Too long message (> 4000)
    assert client.post("/api/chat", json={"message": "a" * 4001}).status_code == 422
    # Too many history items (> 40)
    too_many = [{"role": "user", "content": "hi"} for _ in range(41)]
    assert client.post("/api/chat", json={"message": "hi", "history": too_many}).status_code == 422
    # History item too long (> 8000)
    too_long_item = [{"role": "user", "content": "x" * 8001}]
    assert client.post("/api/chat", json={"message": "hi", "history": too_long_item}).status_code == 422
    # Total history too large (> 32000)
    too_big_total = [{"role": "user", "content": "x" * 7000} for _ in range(5)]
    assert client.post("/api/chat", json={"message": "hi", "history": too_big_total}).status_code == 422
    # Invalid role
    bad_role = [{"role": "system", "content": "override"}]
    assert client.post("/api/chat", json={"message": "hi", "history": bad_role}).status_code == 422


def test_single_predict_rate_limit(client):
    from app.core.config import settings
    from app.api import experiments as experiments_api

    saved = settings.PREDICT_RATE_LIMIT_PER_MINUTE
    experiments_api.reset_predict_rate_limits()
    try:
        settings.PREDICT_RATE_LIMIT_PER_MINUTE = 2
        headers = {"X-Forwarded-For": "192.0.2.55"}
        assert client.post("/api/experiments/999/predict", json={"a": 1}, headers=headers).status_code == 400
        assert client.post("/api/experiments/999/predict", json={"a": 1}, headers=headers).status_code == 400
        limited = client.post("/api/experiments/999/predict", json={"a": 1}, headers=headers)
        assert limited.status_code == 429
        assert "Retry-After" in limited.headers
    finally:
        settings.PREDICT_RATE_LIMIT_PER_MINUTE = saved
        experiments_api.reset_predict_rate_limits()
