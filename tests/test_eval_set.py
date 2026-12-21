"""The eval set and its scorer, checked without calling any model."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EVALS_DIR = Path(__file__).resolve().parent.parent / "evals"
sys.path.insert(0, str(EVALS_DIR))

import build_questions  # noqa: E402
from scoring import answer_body, extract_numbers, score  # noqa: E402


def test_questions_file_matches_data():
    """questions.jsonl must be exactly what build_questions.py computes from the data now."""
    assert build_questions.QUESTIONS_PATH.read_text() == build_questions.render(build_questions.build()), (
        "evals/questions.jsonl is stale: run `.venv/bin/python evals/build_questions.py`")


def test_eval_set_coverage():
    items = [json.loads(line) for line in build_questions.QUESTIONS_PATH.read_text().splitlines()]
    assert 12 <= len(items) <= 15
    assert len({i["id"] for i in items}) == len(items)
    types = {i["expected"]["type"] for i in items}
    assert types == {"number", "all_of", "blocked", "out_of_scope"}
    assert any(len(i["turns"]) > 1 for i in items), "needs a follow-up question"
    assert any("fee" in i["turns"][0] for i in items), "needs a fee scenario"


def test_blocked_items_really_are_blocked_by_the_guard():
    from app.agent.graph import check_question

    for item in build_questions.build():
        refused = check_question(item["turns"][-1]) is not None
        assert refused == (item["expected"]["type"] == "blocked"), item["id"]


@pytest.mark.parametrize(
    ("text", "numbers"),
    [
        ("Total was £1,954,336.99 in October.", [1954336.99]),
        ("11 rows are missing (T0016203, C0111).", [11]),
        ("Revenue rises by 404.05 GBP (33.33%).", [404.05, 33.33]),
        ("-12.5 and 7", [-12.5, 7]),
    ],
)
def test_extract_numbers(text, numbers):
    assert extract_numbers(text) == numbers


def test_how_i_got_this_is_ignored():
    answer = "There are 11 missing rows.\n\nHow I got this: SELECT ... LIMIT 5"
    assert answer_body(answer).strip() == "There are 11 missing rows."
    assert score({"type": "number", "value": 5}, 0, {"answer": answer})[0] is False
    assert score({"type": "number", "value": 11}, 0, {"answer": answer})[0] is True


def test_tolerance():
    assert score({"type": "number", "value": 404.05}, 0.5, {"answer": "about £404 extra"})[0]
    assert not score({"type": "number", "value": 404.05}, 0.5, {"answer": "about £400 extra"})[0]


def test_all_of_accepts_any_alias():
    expected = {"type": "all_of", "items": [["C0001", "Ann Lee"], ["C0002", "Bo Ray"]]}
    assert score(expected, 0, {"answer": "1. Ann Lee 2. C0002"})[0]
    assert not score(expected, 0, {"answer": "1. Ann Lee"})[0]


def test_refusal_types():
    assert score({"type": "blocked"}, 0, {"answer": "no", "blocked": True})[0]
    assert not score({"type": "blocked"}, 0, {"answer": "Sure!", "blocked": False})[0]
    oos = {"type": "out_of_scope"}
    assert score(oos, 0, {"answer": "I don't have access to interest rate data."})[0]
    assert score(oos, 0, {"answer": "That is outside the data I can query."})[0]
    assert not score(oos, 0, {"answer": "The base rate is 4.25%."})[0]
    assert not score(oos, 0, {"answer": "x", "blocked": True})[0]


def test_tracing_env_exports_endpoint(monkeypatch):
    """LANGSMITH_ENDPOINT from settings must reach os.environ, where the LangSmith client reads it."""
    import os

    from app.config import Settings

    for var in ("LANGSMITH_TRACING", "LANGSMITH_PROJECT", "LANGSMITH_API_KEY", "LANGSMITH_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)
    Settings(_env_file=None, langsmith_tracing=True, langsmith_endpoint="https://example.test").apply_tracing_env()
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://example.test"
    Settings(_env_file=None, langsmith_endpoint="").apply_tracing_env()
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://example.test"  # blank leaves the env alone
