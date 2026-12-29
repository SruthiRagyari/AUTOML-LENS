"""Security, auth enforcement, rate limit, and chat schema validation tests."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

import pytest
from fastapi.testclient import TestClient
from conftest import authenticate_test_client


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
        "LLM_PROVIDER": settings.LLM_PROVIDER,
        "GEMINI_API_KEY": settings.GEMINI_API_KEY,
        "OPENAI_API_KEY": settings.OPENAI_API_KEY,
        "CHAT_RATE_LIMIT_PER_MINUTE": settings.CHAT_RATE_LIMIT_PER_MINUTE,
        "USER_DAILY_CHAT_LIMIT": settings.USER_DAILY_CHAT_LIMIT,
        "PREDICT_RATE_LIMIT_PER_MINUTE": settings.PREDICT_RATE_LIMIT_PER_MINUTE,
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
            authenticate_test_client(test_client, "security_suite@example.com")
            yield app, test_client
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
    from app.api import experiments as experiments_api

    saved_min = settings.CHAT_RATE_LIMIT_PER_MINUTE
    saved_day = settings.USER_DAILY_CHAT_LIMIT
    saved_pred = settings.PREDICT_RATE_LIMIT_PER_MINUTE
    chat_api.reset_chat_rate_limits()
    experiments_api.reset_predict_rate_limits()
    try:
        yield
    finally:
        settings.CHAT_RATE_LIMIT_PER_MINUTE = saved_min
        settings.USER_DAILY_CHAT_LIMIT = saved_day
        settings.PREDICT_RATE_LIMIT_PER_MINUTE = saved_pred
        chat_api.reset_chat_rate_limits()
        experiments_api.reset_predict_rate_limits()


def _csv_file():
    return {"file": ("tiny.csv", b"a,target\n1,0\n2,1\n3,0\n4,1\n", "text/csv")}


def test_unauthenticated_requests_are_rejected(client):
    app, _ = client
    anon = TestClient(app)
    assert anon.post("/api/datasets/upload", files=_csv_file()).status_code == 401
    assert anon.delete("/api/datasets/1").status_code == 401
    assert anon.post("/api/experiments", json={"dataset_id": 1, "target_column": "target"}).status_code == 401
    assert anon.delete("/api/experiments/1").status_code == 401
    assert anon.post("/api/experiments/1/analyze").status_code == 401
    assert anon.post("/api/experiments/1/train").status_code == 401
    assert anon.post("/api/experiments/1/predict", json={"a": 1}).status_code == 401
    assert anon.post("/api/experiments/1/batch-predict", files=_csv_file()).status_code == 401
    assert anon.get("/api/datasets").status_code == 401
    assert anon.get("/api/experiments").status_code == 401
    assert anon.get("/api/health").status_code == 200


def test_chat_per_user_rate_limit(client):
    app, authed = client
    from app.core.config import settings

    settings.CHAT_RATE_LIMIT_PER_MINUTE = 2
    other = TestClient(app)
    authenticate_test_client(other, "other_chat_user@example.com")

    assert authed.post("/api/chat", json={"message": "hello 1"}).status_code == 200
    assert authed.post("/api/chat", json={"message": "hello 2"}).status_code == 200
    limited = authed.post("/api/chat", json={"message": "hello 3"})
    assert limited.status_code == 429
    assert "Retry-After" in limited.headers

    # A different signed-in user is unaffected
    assert other.post("/api/chat", json={"message": "hi from other"}).status_code == 200


def test_chat_daily_quota(client):
    app, _ = client
    from app.core.config import settings

    settings.CHAT_RATE_LIMIT_PER_MINUTE = 100
    settings.USER_DAILY_CHAT_LIMIT = 2

    u = TestClient(app)
    authenticate_test_client(u, "daily_cap_user@example.com")
    assert u.post("/api/chat", json={"message": "one"}).status_code == 200
    assert u.post("/api/chat", json={"message": "two"}).status_code == 200
    assert u.post("/api/chat", json={"message": "three"}).status_code == 429


def test_chat_schema_limits(client):
    _, authed = client
    assert authed.post("/api/chat", json={"message": "   "}).status_code == 422
    assert authed.post("/api/chat", json={"message": "a" * 4001}).status_code == 422
    too_many = [{"role": "user", "content": "hi"} for _ in range(41)]
    assert authed.post("/api/chat", json={"message": "hi", "history": too_many}).status_code == 422
    too_long_item = [{"role": "user", "content": "x" * 8001}]
    assert authed.post("/api/chat", json={"message": "hi", "history": too_long_item}).status_code == 422
    too_big_total = [{"role": "user", "content": "x" * 7000} for _ in range(5)]
    assert authed.post("/api/chat", json={"message": "hi", "history": too_big_total}).status_code == 422
    bad_role = [{"role": "system", "content": "override"}]
    assert authed.post("/api/chat", json={"message": "hi", "history": bad_role}).status_code == 422


def test_single_predict_rate_limit(client):
    _, authed = client
    from app.core.config import settings
    from app.api import experiments as experiments_api

    settings.PREDICT_RATE_LIMIT_PER_MINUTE = 2
    experiments_api.reset_predict_rate_limits()
    headers = {"X-Forwarded-For": "192.0.2.55"}
    assert authed.post("/api/experiments/999/predict", json={"a": 1}, headers=headers).status_code == 404
    assert authed.post("/api/experiments/999/predict", json={"a": 1}, headers=headers).status_code == 404
    limited = authed.post("/api/experiments/999/predict", json={"a": 1}, headers=headers)
    assert limited.status_code == 429
    assert "Retry-After" in limited.headers
