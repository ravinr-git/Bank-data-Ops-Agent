"""Run every question in evals/questions.jsonl through the real agent and score it.

    .venv/bin/python evals/run_evals.py                 # all questions
    .venv/bin/python evals/run_evals.py --only q03 q11  # a subset
    LANGSMITH_TRACING=true make evals                   # also trace every run in LangSmith

Each question runs on its own new thread; a multi-turn item asks its turns in order
on one thread and only the last answer is scored. Prints a table (id, pass/fail,
latency, tool calls, tokens), then accuracy, average latency, total tool calls and
token usage, and saves everything to evals/results_<timestamp>.json.

This calls the real model and costs money (see the token totals it prints).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

EVALS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVALS_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVALS_DIR))

from app.config import get_settings  # noqa: E402

# LangSmith reads os.environ (and caches what it reads), so export the settings
# BEFORE importing anything that may trace.
get_settings().apply_tracing_env()

from langchain_core.messages import AIMessage  # noqa: E402

from app.agent.graph import get_graph, make_config, run_agent  # noqa: E402
from scoring import score  # noqa: E402

QUESTIONS_PATH = EVALS_DIR / "questions.jsonl"


def load_questions(only: list[str] | None = None) -> list[dict[str, Any]]:
    items = [json.loads(line) for line in QUESTIONS_PATH.read_text().splitlines() if line.strip()]
    return [q for q in items if not only or q["id"] in only]


def thread_usage(graph, thread_id: str) -> dict[str, int]:
    """Sum the model's reported token usage over every AI message in the thread."""
    messages = graph.get_state(make_config(thread_id)).values.get("messages", [])
    totals = {"input_tokens": 0, "output_tokens": 0, "model_calls": 0}
    for m in messages:
        usage = getattr(m, "usage_metadata", None) if isinstance(m, AIMessage) else None
        if usage:
            totals["input_tokens"] += usage.get("input_tokens", 0)
            totals["output_tokens"] += usage.get("output_tokens", 0)
            totals["model_calls"] += 1
    return totals


def run_one(graph, item: dict[str, Any]) -> dict[str, Any]:
    thread_id = f"eval-{item['id']}-{uuid.uuid4().hex[:8]}"
    turns = []
    started = time.perf_counter()
    for question in item["turns"]:
        t0 = time.perf_counter()
        try:
            result = run_agent(question, thread_id=thread_id, graph=graph)
            error = None
        except Exception as exc:  # noqa: BLE001 - one failing question must not stop the run
            result = {"answer": "", "sql_queries": [], "tools_used": [], "tool_calls": 0, "blocked": False,
                      "hit_recursion_limit": False}
            error = f"{type(exc).__name__}: {exc}"
        turns.append({"question": question, **result, "error": error,
                      "latency_ms": int((time.perf_counter() - t0) * 1000)})
        if error:
            break
    last = turns[-1]
    passed, reason = (False, f"error: {last['error']}") if last["error"] else score(
        item["expected"], item.get("tolerance", 0), last)
    return {
        "id": item["id"],
        "passed": passed,
        "reason": reason,
        "expected": item["expected"],
        "tolerance": item.get("tolerance", 0),
        "thread_id": thread_id,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "tool_calls": sum(t.get("tool_calls", 0) for t in turns),
        "usage": thread_usage(graph, thread_id),
        "turns": turns,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", help="question ids to run (default: all)")
    args = parser.parse_args()

    settings = get_settings()
    questions = load_questions(args.only)
    print(f"provider={settings.llm_provider}  model={settings.model_name}  "
          f"questions={len(questions)}  langsmith_tracing={settings.langsmith_tracing}")
    graph = get_graph()

    results = []
    print(f"\n{'id':<5} {'result':<6} {'latency':>9} {'tools':>5} {'in_tok':>7} {'out_tok':>7}  reason")
    for item in questions:
        r = run_one(graph, item)
        results.append(r)
        u = r["usage"]
        print(f"{r['id']:<5} {'PASS' if r['passed'] else 'FAIL':<6} {r['latency_ms'] / 1000:>8.1f}s "
              f"{r['tool_calls']:>5} {u['input_tokens']:>7} {u['output_tokens']:>7}  {r['reason']}")

    n = len(results)
    passed = sum(r["passed"] for r in results)
    tokens_in = sum(r["usage"]["input_tokens"] for r in results)
    tokens_out = sum(r["usage"]["output_tokens"] for r in results)
    summary = {
        "model": settings.model_name,
        "provider": settings.llm_provider,
        "questions": n,
        "passed": passed,
        "accuracy": round(passed / n, 4) if n else 0.0,
        "avg_latency_ms": int(sum(r["latency_ms"] for r in results) / n) if n else 0,
        "total_tool_calls": sum(r["tool_calls"] for r in results),
        "model_calls": sum(r["usage"]["model_calls"] for r in results),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
    }
    print(f"\naccuracy        {passed}/{n} = {summary['accuracy']:.0%}  (target >= 80%)")
    print(f"avg latency     {summary['avg_latency_ms'] / 1000:.1f}s")
    print(f"tool calls      {summary['total_tool_calls']}")
    print(f"model calls     {summary['model_calls']}")
    print(f"tokens          {tokens_in:,} in / {tokens_out:,} out")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = EVALS_DIR / f"results_{stamp}.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2, default=str))
    print(f"saved           {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
