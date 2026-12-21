"""Shared test setup: make sure the generated dataset exists (no AWS, no LLM)."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from app.config import DB_PATH, INJECTED_ISSUES_PATH, PROJECT_ROOT, get_settings


@pytest.fixture(scope="session", autouse=True)
def generated_data() -> None:
    """Build data/bank.duckdb once if it's missing (e.g. on a fresh clone or in CI)."""
    if not (DB_PATH.exists() and INJECTED_ISSUES_PATH.exists()):
        subprocess.run([sys.executable, "scripts/generate_data.py"], cwd=PROJECT_ROOT, check=True)


@pytest.fixture(scope="session")
def issues(generated_data) -> dict:
    """The answer key written by scripts/generate_data.py."""
    return json.loads(INJECTED_ISSUES_PATH.read_text())["issues"]


@pytest.fixture
def row_limit(monkeypatch):
    """Set SQL_ROW_LIMIT for one test, then restore the cached settings."""

    def _set(value: int) -> None:
        monkeypatch.setenv("SQL_ROW_LIMIT", str(value))
        get_settings.cache_clear()

    yield _set
    get_settings.cache_clear()
