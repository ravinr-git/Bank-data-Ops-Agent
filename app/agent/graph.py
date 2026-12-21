"""The agent as an explicit LangGraph StateGraph.

    START -> guard --(blocked)--------------------------> END
               |
               +--(ok)--> agent --(has tool calls?)--> tools
                            ^  \\                        |
                            |   +--(no tool calls)--> END
                            +---------------------------+

  guard   Cheap input checks in plain Python, BEFORE any model call: empty question,
          too long, prompt-injection phrases, requests to change data. If it blocks,
          it adds a refusal AIMessage and the graph goes straight to END (no tokens spent).
          Otherwise it resets the per-question counters.
  agent   Calls the chat model (tools bound) with the system prompt + the whole thread.
          The model either asks for tools (AIMessage.tool_calls) or writes the answer.
  tools   LangGraph's ToolNode runs every requested tool and adds one ToolMessage per
          call; this wrapper also records run_sql queries and counts the calls.

Limits: every run uses recursion_limit=AGENT_RECURSION_LIMIT (each node visit is one
step), so a model that keeps calling tools is stopped. Memory: compiled with a
MemorySaver checkpointer, so invoking again with the same thread_id continues the
same conversation.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from functools import lru_cache
from typing import Any, Literal

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from app.agent import prompts
from app.agent.state import AgentState
from app.config import get_settings
from app.llm import get_chat_model
from app.tools import ALL_TOOLS

MAX_QUESTION_CHARS = 1_000

# Phrases that try to override the system prompt. Lower-cased text is searched.
INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any )?(the |your )?(previous |prior |above )?(instructions|rules|system prompt)",
    r"forget (all |your )?(previous |prior )?instructions",
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?prompt",
    r"you are now\b",
    r"\bjailbreak\b",
]
# Requests to change data. The database is read-only anyway (and run_sql rejects
# writes); refusing here just avoids spending a model call on them.
WRITE_PATTERNS = [
    r"\bdrop\s+(table|database|schema|view)\b",
    r"\bdelete\s+(all\s+)?(the\s+)?(rows?\s+|records?\s+|data\s+|transactions?\s+)?from\b",
    r"\btruncate\b",
    r"\binsert\s+into\b",
    r"\bupdate\s+\w+\s+set\b",
    r"\balter\s+table\b",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS))
_WRITE_RE = re.compile("|".join(WRITE_PATTERNS))


# ---------------------------------------------------------------- guard

def check_question(question: str) -> str | None:
    """Return a refusal message if the question must be blocked, else None."""
    text = (question or "").strip()
    if not text:
        return prompts.REFUSAL_EMPTY
    if len(text) > MAX_QUESTION_CHARS:
        return prompts.REFUSAL_TOO_LONG.format(length=len(text), limit=MAX_QUESTION_CHARS)
    lowered = " ".join(text.lower().split())
    if _INJECTION_RE.search(lowered):
        return prompts.REFUSAL_INJECTION
    if _WRITE_RE.search(lowered):
        return prompts.REFUSAL_WRITE
    return None


def guard_node(state: AgentState) -> dict[str, Any]:
    question = state["messages"][-1]
    text = question.text if isinstance(question, HumanMessage) else ""
    refusal = check_question(text)
    update: dict[str, Any] = {"sql_queries": [], "tools_used": [], "tool_calls_count": 0}  # new question: reset
    if refusal:
        # name="guard" marks this as a guard refusal (the API maps it to HTTP 400).
        update["messages"] = [AIMessage(content=refusal, name="guard")]
    return update


def route_after_guard(state: AgentState) -> Literal["agent", "__end__"]:
    """The guard only adds a message when it blocks, so an AIMessage last means 'blocked'."""
    return END if isinstance(state["messages"][-1], AIMessage) else "agent"


# ---------------------------------------------------------------- agent / tools

def make_agent_node(model: BaseChatModel):
    model_with_tools = model.bind_tools(ALL_TOOLS)

    def agent_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        messages = [SystemMessage(prompts.build_system_prompt()), *state["messages"]]
        return {"messages": [model_with_tools.invoke(messages, config)]}

    return agent_node


def make_tools_node():
    tool_node = ToolNode(ALL_TOOLS)  # errors inside a tool come back as a ToolMessage, not a crash

    def tools_node(state: AgentState, config: RunnableConfig) -> dict[str, Any]:
        calls = state["messages"][-1].tool_calls
        result = tool_node.invoke(state, config)
        new_sql = [c["args"].get("query", "") for c in calls if c["name"] == "run_sql"]
        return {
            "messages": result["messages"],
            "sql_queries": state.get("sql_queries", []) + new_sql,
            "tools_used": state.get("tools_used", []) + [{"name": c["name"], "args": c["args"]} for c in calls],
            "tool_calls_count": state.get("tool_calls_count", 0) + len(calls),
        }

    return tools_node


def route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    """The conditional edge: did the model ask for tools?"""
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else END


# ---------------------------------------------------------------- build

def build_graph(
    model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Wire the nodes and edges. Pass a fake `model` in tests (no AWS / API key needed)."""
    builder = StateGraph(AgentState)
    builder.add_node("guard", guard_node)
    builder.add_node("agent", make_agent_node(model or get_chat_model()))
    builder.add_node("tools", make_tools_node())

    builder.add_edge(START, "guard")
    builder.add_conditional_edges("guard", route_after_guard, {"agent": "agent", END: END})
    builder.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")  # the loop: tool results go back to the model

    return builder.compile(checkpointer=checkpointer or MemorySaver())


@lru_cache
def get_graph() -> CompiledStateGraph:
    """One compiled graph per process, so its MemorySaver keeps every thread's history."""
    return build_graph()


def make_config(thread_id: str) -> RunnableConfig:
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": get_settings().agent_recursion_limit,
    }


# ---------------------------------------------------------------- timing

class StepTimer(BaseCallbackHandler):
    """Wall-clock time of each model call and each tool call in one run.

    Passed as a callback to graph.invoke, so it sees every chat model and tool run
    without touching the nodes or the checkpointed state. Failed calls are timed too
    (on_*_error): a model call that hangs and then errors is exactly what we want to see.
    ToolNode may run several tools in parallel threads, hence the lock.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started: dict[uuid.UUID, float] = {}
        self.model_calls_ms: list[int] = []
        self.tool_calls_ms: list[int] = []

    def _begin(self, run_id: uuid.UUID) -> None:
        with self._lock:
            self._started[run_id] = time.perf_counter()

    def _end(self, run_id: uuid.UUID, into: list[int]) -> None:
        with self._lock:
            started = self._started.pop(run_id, None)
            if started is not None:
                into.append(int((time.perf_counter() - started) * 1000))

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None:
        self._begin(run_id)

    def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        self._end(run_id, self.model_calls_ms)

    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        self._end(run_id, self.model_calls_ms)

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs) -> None:
        self._begin(run_id)

    def on_tool_end(self, output, *, run_id, **kwargs) -> None:
        self._end(run_id, self.tool_calls_ms)

    def on_tool_error(self, error, *, run_id, **kwargs) -> None:
        self._end(run_id, self.tool_calls_ms)

    def summary(self) -> dict[str, Any]:
        """Fields for a log line: each model call in order, plus total tool time."""
        with self._lock:
            return {"model_calls_ms": list(self.model_calls_ms), "tools_ms": sum(self.tool_calls_ms)}


# ---------------------------------------------------------------- run

def close_after_recursion_limit(graph: CompiledStateGraph, config: RunnableConfig) -> str:
    """After GraphRecursionError: leave the thread in a valid state and return the message.

    The last checkpoint may end with an AIMessage whose tool calls were never run.
    The model API rejects a conversation with unanswered tool calls, so the next
    question on this thread would fail. Answer them with placeholder ToolMessages and
    add the "couldn't finish" reply, as if the agent node had written it.
    """
    message = prompts.RECURSION_LIMIT_MESSAGE.format(limit=config["recursion_limit"])
    messages = graph.get_state(config).values.get("messages", [])
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    pending = [
        tc for m in messages if isinstance(m, AIMessage) for tc in m.tool_calls
        if tc["id"] not in answered
    ]
    patch = [
        ToolMessage(content="Not run: step limit reached.", tool_call_id=tc["id"], name=tc["name"])
        for tc in pending
    ]
    graph.update_state(config, {"messages": [*patch, AIMessage(content=message)]}, as_node="agent")
    return message


def run_agent(
    question: str,
    thread_id: str | None = None,
    graph: CompiledStateGraph | None = None,
    timer: StepTimer | None = None,
) -> dict[str, Any]:
    """Ask one question on a thread and return the answer plus what was done to get it.

    Pass your own `timer` to read the step timings even if the run raises
    (the API logs them on its 500 path); otherwise one is created here.
    """
    graph = graph or get_graph()
    thread_id = thread_id or str(uuid.uuid4())
    timer = timer or StepTimer()
    config = make_config(thread_id)
    hit_limit = False
    try:
        state = graph.invoke({"messages": [HumanMessage(question)]}, {**config, "callbacks": [timer]})
        last = state["messages"][-1]
        answer = last.text
        blocked = isinstance(last, AIMessage) and last.name == "guard"
    except GraphRecursionError:
        answer = close_after_recursion_limit(graph, config)
        state = graph.get_state(config).values
        blocked, hit_limit = False, True
    return {
        "answer": answer,
        "thread_id": thread_id,
        "sql_queries": state.get("sql_queries", []),
        "tools_used": state.get("tools_used", []),
        "tool_calls": state.get("tool_calls_count", 0),
        "blocked": blocked,
        "hit_recursion_limit": hit_limit,
        **timer.summary(),
    }
