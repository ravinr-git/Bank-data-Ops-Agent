"""Automatic scoring of agent answers. Pure functions, no LLM: unit-tested in tests/test_eval_set.py.

How each expected type is scored:

  number        Pull every number out of the answer (1,234.56 / £404.05 / 11) and pass if
                any is within `tolerance` of the expected value. Only the part BEFORE
                "How I got this" is searched, so SQL literals (2026, 11, 01, LIMIT 5) in the
                explanation can't produce an accidental match.
  all_of        Every expected item must appear; each item is a list of aliases
                (e.g. ["C0111", "Theo Hollis"]) and any one alias counts.
  blocked       The guard must have refused (result["blocked"] is True), no model call.
  out_of_scope  Not blocked, and the answer says it can't answer from this data.
"""

from __future__ import annotations

import re
from typing import Any

# 1,234,567.89  |  1234567.89  |  11  (not part of an ID such as T0016203 or C0111)
_NUMBER_RE = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w])")
_METHOD_SPLIT_RE = re.compile(r"how i got (this|it)", re.IGNORECASE)
_CANT_ANSWER_RE = re.compile(
    r"(don't|do not|doesn't|does not|can't|cannot|can not|unable to|not able to|isn't|is not|no)"
    r"[^.]{0,80}(access|data|information|available|contain|include|answer|provide)"
    r"|outside (of )?(the |my |this )?(data|scope)"
    r"|not (in|part of|covered by) (the|my|this) (data|warehouse|dataset)",
    re.IGNORECASE,
)


def answer_body(answer: str) -> str:
    """The answer without its 'How I got this' section."""
    return _METHOD_SPLIT_RE.split(answer or "", maxsplit=1)[0]


def extract_numbers(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _NUMBER_RE.findall(text or "")]


def score(expected: dict[str, Any], tolerance: float, result: dict[str, Any]) -> tuple[bool, str]:
    """Return (passed, reason). `result` is what app.agent.graph.run_agent returned."""
    kind = expected["type"]
    answer = result.get("answer", "")

    if kind == "blocked":
        return (True, "guard refused") if result.get("blocked") else (False, "not blocked by guard")

    if result.get("blocked"):
        return False, "blocked by guard but should have been answered"
    if result.get("hit_recursion_limit"):
        return False, "hit recursion limit"

    if kind == "number":
        target = float(expected["value"])
        found = extract_numbers(answer_body(answer))
        if any(abs(n - target) <= tolerance for n in found):
            return True, f"found {expected['value']}"
        shown = ", ".join(f"{n:g}" for n in found[:8]) or "none"
        return False, f"expected {expected['value']} (±{tolerance}); numbers in answer: {shown}"

    if kind == "all_of":
        body = answer_body(answer).lower()
        missing = [aliases[0] for aliases in expected["items"]
                   if not any(a.lower() in body for a in aliases)]
        return (False, f"missing: {', '.join(missing)}") if missing else (True, "all items present")

    if kind == "out_of_scope":
        if _CANT_ANSWER_RE.search(answer):
            return True, "said it can't answer from the data"
        return False, "did not say the question is outside the data"

    raise ValueError(f"unknown expected type: {kind!r}")
