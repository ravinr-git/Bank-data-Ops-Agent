"""Request and response models for the HTTP API.

Pydantic checks the *shape* of a request (types, required fields, sizes) before
any of our code runs. Whether a question is *acceptable* (empty, too long,
injection, write request) is the graph's guard node's job, so that rule lives in
one place and the CLI script gets exactly the same checks.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

# Hard transport cap, far above the guard's 1,000-character limit: it only stops
# absurd payloads before they reach the graph. Normal over-long questions get the
# guard's polite "please shorten it" reply instead.
MAX_QUESTION_PAYLOAD_CHARS = 20_000
MAX_THREAD_ID_CHARS = 128


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not silently ignored

    question: str = Field(
        max_length=MAX_QUESTION_PAYLOAD_CHARS,
        description="A plain-English question about the bank transaction data.",
        examples=["How many transactions were loaded into the target table in November 2026?"],
    )
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_THREAD_ID_CHARS,
        description="Send the thread_id from an earlier response to ask a follow-up. "
        "Omit it (or send null) to start a new conversation.",
    )


class ToolUse(BaseModel):
    name: str = Field(description="Tool name, e.g. reconcile_source_target or run_sql.")
    args: dict[str, Any] = Field(description="The arguments the model called it with.")


class AskResponse(BaseModel):
    answer: str
    thread_id: str
    sql_queries: list[str] = Field(description="Every run_sql query the agent ran for this question.")
    tools_used: list[ToolUse] = Field(
        default_factory=list,
        description="Every tool call for this question, in order (run_sql calls included).",
    )
    tool_calls: int = Field(description="Number of tool calls made for this question.")
    latency_ms: int


class HealthResponse(BaseModel):
    status: str
    model: str


class ErrorCode(str, Enum):
    """Stable, machine-readable error codes. Clients branch on these, not on message text."""

    INVALID_REQUEST = "INVALID_REQUEST"          # 400: body is not valid JSON / wrong fields or types
    QUESTION_BLOCKED = "QUESTION_BLOCKED"        # 400: the guard refused the question
    AGENT_STEP_LIMIT = "AGENT_STEP_LIMIT"        # 504: the agent hit AGENT_RECURSION_LIMIT
    LLM_NOT_CONFIGURED = "LLM_NOT_CONFIGURED"    # 500: provider settings missing (e.g. no API key)
    INTERNAL_ERROR = "INTERNAL_ERROR"            # 500: anything unexpected


class ErrorDetail(BaseModel):
    field: str
    problem: str


class ErrorResponse(BaseModel):
    error_code: ErrorCode
    message: str = Field(description="Safe to show to the user; never contains internals.")
    thread_id: str | None = None
    details: list[ErrorDetail] = Field(default_factory=list)
