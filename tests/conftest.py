"""pytest configuration."""
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

# ---------------------------------------------------------------------------
# Production (live) state baseline.
#
# A few isolation tests assert that the test suite never writes to the live
# ``backend/automl_lens.db`` or ``backend/storage``. Those paths are a running,
# user-mutable application store -- a user can legitimately upload a dataset
# from the UI between test runs -- so the expected state is captured once here,
# before any test executes, instead of being hard-coded as a magic number.
# ---------------------------------------------------------------------------
PRODUCTION_DB_PATH = "backend/automl_lens.db"
PRODUCTION_STORAGE_PATH = "backend/storage"


def snapshot_production_state():
    """Read-only fingerprint of the live DB row counts and storage files."""
    counts = {"experiments": None, "datasets": None}
    if os.path.exists(PRODUCTION_DB_PATH):
        conn = sqlite3.connect(PRODUCTION_DB_PATH)
        try:
            cur = conn.cursor()
            counts["experiments"] = cur.execute(
                "SELECT COUNT(*) FROM experiments"
            ).fetchone()[0]
            counts["datasets"] = cur.execute(
                "SELECT COUNT(*) FROM datasets"
            ).fetchone()[0]
        finally:
            conn.close()
    files = sorted(
        os.path.join(root, name)
        for root, _, names in os.walk(PRODUCTION_STORAGE_PATH)
        for name in names
    )
    return {"counts": counts, "files": files}


# Captured at import time (pytest imports conftest before running any test).
PRODUCTION_BASELINE = snapshot_production_state()


@pytest.fixture(scope="session")
def production_baseline():
    """The live DB/storage fingerprint taken before the suite started."""
    return PRODUCTION_BASELINE


def authenticate_test_client(client, email: str = "suite_user@example.com", password: str = "TestSuitePass123!"):
    """Register (or sign in) a real test user and attach its CSRF header.

    Every dataset, experiment, report, and chat route requires a real logged-in
    session and CSRF token. Using this helper keeps legacy ML/pipeline tests
    running strictly through the real authentication stack with zero backdoors.
    """
    r = client.post(
        "/api/auth/register",
        json={"email": email, "password": password, "display_name": "Test User"},
    )
    if r.status_code == 409:
        r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, f"Test auth failed: {r.status_code} {r.text}"
    csrf = r.json().get("csrf_token", "")
    if csrf:
        client.headers["X-CSRF-Token"] = csrf
    return client
