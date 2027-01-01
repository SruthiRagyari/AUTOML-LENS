"""Tests for SSE chat streaming, history deduplication, and strict failure handling."""
from conftest import authenticate_test_client
import json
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

    tmp_dir = tmp_path_factory.mktemp("chat_stream_test")
    saved = {
        "DATABASE_URL": settings.DATABASE_URL,
        "STORAGE_PATH": settings.STORAGE_PATH,
        "LLM_PROVIDER": settings.LLM_PROVIDER,
        "GEMINI_API_KEY": settings.GEMINI_API_KEY,
        "OPENAI_API_KEY": settings.OPENAI_API_KEY,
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
            authenticate_test_client(test_client, 'test_chat_streaming_py@example.com')
            yield test_client
    finally:
        for key, value in saved.items():
            setattr(settings, key, value)
        database_module._engine = None
        database_module._SessionLocal = None
        experiments_api._experiment_cache.clear()
        chat_api.reset_chat_rate_limits()


@pytest.fixture(autouse=True)
def _reset_limits():
    from app.api import chat as chat_api
    chat_api.reset_chat_rate_limits()
    yield
    chat_api.reset_chat_rate_limits()


def _parse_sse(raw_text: str) -> list[dict]:
    events = []
    for block in raw_text.split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    events.append(json.loads(payload))
    return events


def test_gemini_history_normalization_dedupes_and_alternates():
    from app.llm.gemini import _dedupe_and_normalize_history

    raw = [
        {"role": "assistant", "content": "Welcome!"},
        {"role": "user", "content": "Hello"},
        {"role": "user", "content": "How are you?"},
        {"role": "assistant", "content": "I am well."},
        {"role": "user", "content": "Explain gravity"},
    ]
    normalized = _dedupe_and_normalize_history(raw, "Explain gravity")
    assert normalized == [
        {"role": "user", "content": "Hello\n\nHow are you?"},
        {"role": "model", "content": "I am well."},
    ]


def test_chat_stream_sse_headers_and_events(client):
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "What is machine learning?", "context_mode": "general", "history": []},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        assert resp.headers.get("x-accel-buffering") == "no"
        assert "no-cache" in resp.headers.get("cache-control", "")
        body = "".join(resp.iter_text())

    events = _parse_sse(body)
    assert events[0]["type"] == "meta"
    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert "".join(deltas).strip()
    assert events[-1]["type"] == "done"


def test_chat_clean_history_removes_duplicate_current_message():
    from app.api.chat import _clean_history

    history = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "second"},
    ]
    cleaned = _clean_history(history, "second")
    assert cleaned == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
    ]


def test_real_provider_failure_returns_ai_unavailable_without_fallback(client, monkeypatch):
    from app.api import chat as chat_api
    from app.llm.manager import LLMManager

    failing_manager = LLMManager({"LLM_PROVIDER": "gemini", "GEMINI_API_KEY": ""})
    monkeypatch.setattr(chat_api, "_get_llm_manager", lambda: failing_manager)

    resp = client.post("/api/chat", json={"message": "hello"})
    assert resp.status_code == 503
    assert resp.json()["detail"] == "AI unavailable, try again"

    with client.stream("POST", "/api/chat/stream", json={"message": "hello"}) as stream_resp:
        assert stream_resp.status_code == 200
        events = _parse_sse("".join(stream_resp.iter_text()))
    assert any(e.get("type") == "error" and e.get("error") == "AI unavailable, try again" for e in events)
    assert not any(e.get("type") == "delta" for e in events)


def test_search_grounding_helpers_detect_live_queries_and_extract_sources():
    from types import SimpleNamespace
    from app.llm.gemini import (
        _needs_web_search,
        _extract_grounding_sources,
        _format_sources_markdown,
    )

    assert _needs_web_search("What is the weather in Tirupati today?")
    assert _needs_web_search("latest AI news")
    assert not _needs_web_search("Write a Python function to reverse a string")

    fake_resp = SimpleNamespace(
        candidates=[
            SimpleNamespace(
                grounding_metadata=SimpleNamespace(
                    grounding_chunks=[
                        SimpleNamespace(web=SimpleNamespace(title="IMD Weather", uri="https://mausam.imd.gov.in")),
                        SimpleNamespace(web=SimpleNamespace(title="IMD Dup", uri="https://mausam.imd.gov.in")),
                        SimpleNamespace(web=SimpleNamespace(title="Weather.com", uri="https://weather.com")),
                    ]
                )
            )
        ]
    )
    sources = _extract_grounding_sources(fake_resp)
    assert len(sources) == 2
    assert sources[0] == {"title": "IMD Weather", "url": "https://mausam.imd.gov.in"}
    md = _format_sources_markdown(sources)
    assert "**Sources**" in md
    assert "[IMD Weather](https://mausam.imd.gov.in)" in md


def test_job_queue_get_queue_info_reports_position(tmp_path):
    from app.core.config import settings
    from app.core import database as db_mod
    from app.core.job_queue import get_queue_info, _utcnow
    from app.core.database import Dataset, Experiment, TrainingJob, User

    saved_db = settings.DATABASE_URL
    settings.DATABASE_URL = f"sqlite:///{(tmp_path / 'q.db').as_posix()}"
    db_mod._engine = None
    db_mod._SessionLocal = None
    try:
        db_mod.init_db()
        db = db_mod.get_session_factory()()
        try:
            u = User(email="q@example.com", password_hash="x", display_name="Q")
            db.add(u)
            db.flush()
            d = Dataset(owner_id=u.id, filename="a.csv", original_filename="a.csv", file_path="/tmp/a.csv")
            db.add(d)
            db.flush()
            e1 = Experiment(owner_id=u.id, dataset_id=d.id, name="E1", status="training")
            e2 = Experiment(owner_id=u.id, dataset_id=d.id, name="E2", status="queued")
            db.add_all([e1, e2])
            db.flush()
            db.add(TrainingJob(owner_id=u.id, experiment_id=e1.id, status="running", created_at=_utcnow()))
            db.add(TrainingJob(owner_id=u.id, experiment_id=e2.id, status="queued", created_at=_utcnow()))
            db.commit()
            info = get_queue_info(db, e2.id)
            assert info["job_status"] == "queued"
            assert info["jobs_ahead"] == 1
            assert info["queue_position"] == 2
        finally:
            db.close()
    finally:
        settings.DATABASE_URL = saved_db
        db_mod._engine = None
        db_mod._SessionLocal = None
