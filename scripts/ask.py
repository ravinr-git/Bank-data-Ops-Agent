"""Ask the agent one or more questions and print every step of the graph.

    .venv/bin/python scripts/ask.py "How many transactions are missing in November 2026?"
    .venv/bin/python scripts/ask.py "question 1" "follow-up question 2"   # same thread

All questions given in one run share one thread_id, so later questions can refer
to earlier ones. The MemorySaver lives in this process's memory: a second run of
the script starts a fresh conversation.

Output, per graph step:
  [guard]  passed, or BLOCKED with the refusal
  [agent]  the tool calls the model asked for (name + arguments), or its final answer
  [tools]  what each tool returned (long results are shortened for the screen)
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langgraph.errors import GraphRecursionError  # noqa: E402

from app.agent.graph import close_after_recursion_limit, get_graph, make_config  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.llm import LLMConfigError  # noqa: E402

RULE = "=" * 78


def indent(text: str, prefix: str = "      ") -> str:
    return textwrap.indent(text, prefix)


def show_tool_result(msg: ToolMessage, max_chars: int) -> str:
    try:
        text = json.dumps(json.loads(msg.content), indent=1)
    except (TypeError, ValueError):
        text = str(msg.content)
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... ({len(text) - max_chars} more characters not shown)"
    return text


def print_step(step: int, node: str, update: dict, max_chars: int) -> None:
    messages = update.get("messages", [])
    if node == "guard":
        if messages:
            print(f"[{step}] guard  -> BLOCKED, no model call. Reply:\n{indent(messages[0].text)}")
        else:
            print(f"[{step}] guard  -> passed (counters reset)  -> agent")
    elif node == "agent":
        msg: AIMessage = messages[-1]
        usage = msg.usage_metadata or {}
        tokens = f"(tokens in/out: {usage.get('input_tokens')}/{usage.get('output_tokens')})"
        if msg.tool_calls:
            print(f"[{step}] agent  -> asks for {len(msg.tool_calls)} tool call(s) {tokens}")
            if msg.text.strip():
                print(indent(f"thinking aloud: {msg.text.strip()}"))
            for tc in msg.tool_calls:
                print(indent(f"{tc['name']}({json.dumps(tc['args'])})"))
        else:
            print(f"[{step}] agent  -> final answer, no tool calls -> END {tokens}")
    elif node == "tools":
        print(f"[{step}] tools  -> ran {len(messages)} tool(s); "
              f"tool_calls_count={update.get('tool_calls_count')}  -> agent")
        for m in messages:
            print(indent(f"{m.name} returned:"))
            print(indent(show_tool_result(m, max_chars), "        "))


def ask(graph, question: str, thread_id: str, max_chars: int) -> None:
    config = make_config(thread_id)
    print(f"\n{RULE}\nQUESTION: {question}\nthread_id: {thread_id}   "
          f"recursion_limit: {config['recursion_limit']}\n{RULE}")
    started = time.perf_counter()
    step = 0
    try:
        for chunk in graph.stream({"messages": [HumanMessage(question)]}, config, stream_mode="updates"):
            for node, update in chunk.items():
                step += 1
                print_step(step, node, update or {}, max_chars)
    except GraphRecursionError:
        print(f"[!] recursion limit reached after {step} steps")
        close_after_recursion_limit(graph, config)

    state = graph.get_state(config).values
    latency_ms = int((time.perf_counter() - started) * 1000)
    print(f"\n--- ANSWER ---\n{state['messages'][-1].text}\n")
    print(f"--- this question: tool_calls={state.get('tool_calls_count', 0)}, "
          f"latency={latency_ms} ms, messages in thread={len(state['messages'])}")
    for i, sql in enumerate(state.get("sql_queries", []), 1):
        print(f"    sql[{i}]: {' '.join(sql.split())}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", nargs="+", help="one or more questions, asked in order on one thread")
    parser.add_argument("--thread-id", default=None, help="thread id (default: a new UUID)")
    parser.add_argument("--max-chars", type=int, default=1500, help="shorten each tool result to this many chars")
    args = parser.parse_args()

    settings = get_settings()
    settings.apply_tracing_env()
    print(f"provider={settings.llm_provider}  model={settings.model_name}  max_tokens={settings.max_tokens}")
    try:
        graph = get_graph()
    except LLMConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    thread_id = args.thread_id or str(uuid.uuid4())
    for question in args.questions:
        ask(graph, question, thread_id, args.max_chars)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
