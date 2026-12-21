"""FastAPI app: the HTTP front door to the LangGraph agent.

    GET  /        -> the static front end (app/static/index.html)
    GET  /health  -> {"status": "ok", "model": <model id>}
    POST /ask     -> run one question through the graph on a thread

A request to /ask flows like this:

  1. Pydantic validates the JSON body (AskRequest). Bad shape -> 400 INVALID_REQUEST.
  2. The `get_agent_graph` dependency hands over the compiled graph (built once per
     process; tests swap in a graph around a fake model).
  3. A thread_id is chosen (the client's, or a new UUID) and `run_agent` invokes
     the graph: guard -> agent <-> tools -> END.
  4. The result is mapped to HTTP:
        guard refused             -> 400 QUESTION_BLOCKED (message = the refusal)
        recursion limit reached   -> 504 AGENT_STEP_LIMIT
        any exception             -> 500 INTERNAL_ERROR (safe message; details only in the log)
        otherwise                 -> 200 AskResponse
  5. Exactly one JSON log line is written per request, with the latency split into
     model_calls_ms (each model call, in order) and tools_ms. The question's TEXT is
     never logged at INFO level, only its length: questions can contain customer details.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import sys
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from langgraph.graph.state import CompiledStateGraph

from app.agent.graph import StepTimer, get_graph, run_agent
from app.api.schemas import (
    AskRequest,
    AskResponse,
    ErrorCode,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
)
from app.config import get_settings
from app.llm import LLMConfigError

logger = logging.getLogger("app.api")

SAFE_INTERNAL_MESSAGE = (
    "Something went wrong while answering. The error has been logged; please try again."
)
SAFE_CONFIG_MESSAGE = "The language model is not configured on the server."

INDEX_HTML = Path(__file__).resolve().parent.parent / "static" / "index.html"


# ---------------------------------------------------------------- logging

class JsonLineFormatter(logging.Formatter):
    """One JSON object per line: easy to grep locally, and CloudWatch / Datadog parse it as-is.

    Structured values are passed as `extra={"fields": {...}}` and merged into the object.
    """

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, Any] = {
            "ts": dt.datetime.fromtimestamp(record.created, tz=dt.UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info and record.exc_info[0] is not None:
            entry["exc_type"] = record.exc_info[0].__name__
            entry["traceback"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup_logging(level: str) -> None:
    """Send the `app.*` loggers to stdout as JSON lines. Safe to call more than once."""
    app_logger = logging.getLogger("app")
    if not any(getattr(h, "_json_lines", False) for h in app_logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonLineFormatter())
        handler._json_lines = True  # type: ignore[attr-defined]  # marker for idempotence
        app_logger.addHandler(handler)
    app_logger.setLevel(level)


def log_event(level: int, event: str, fields: dict[str, Any], exc_info: bool = False) -> None:
    logger.log(level, event, extra={"fields": fields}, exc_info=exc_info)


def elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


# ---------------------------------------------------------------- errors

class ApiError(Exception):
    """An error we expected and chose a status code and ErrorCode for."""

    def __init__(self, status_code: int, code: ErrorCode, message: str, thread_id: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.thread_id = thread_id


def error_response(
    status_code: int,
    code: ErrorCode,
    message: str,
    thread_id: str | None = None,
    details: list[ErrorDetail] | None = None,
) -> JSONResponse:
    body = ErrorResponse(error_code=code, message=message, thread_id=thread_id, details=details or [])
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


# ---------------------------------------------------------------- app

@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    settings.apply_tracing_env()  # LangSmith reads os.environ, not our Settings
    log_event(logging.INFO, "startup", {
        "provider": settings.llm_provider,
        "model": settings.model_name,
        "recursion_limit": settings.agent_recursion_limit,
        "langsmith_tracing": settings.langsmith_tracing,
    })
    yield


setup_logging(get_settings().log_level)

app = FastAPI(
    title="Bank Data Ops Agent",
    version="0.5.0",
    description="Ask plain-English questions about bank transaction data; "
    "the agent writes SQL, reconciles source vs target and explains the result.",
    lifespan=lifespan,
)


@app.exception_handler(ApiError)
async def handle_api_error(_: Request, exc: ApiError) -> JSONResponse:
    return error_response(exc.status_code, exc.code, exc.message, exc.thread_id)


@app.exception_handler(RequestValidationError)
async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # The spec wants 400 (not FastAPI's default 422) for invalid input. Only the field
    # path and the problem go back: Pydantic's error also carries the rejected *input*,
    # which could be the question text, so it is left out of the response and the log.
    details = [
        ErrorDetail(
            field=".".join(str(p) for p in err.get("loc", ()) if p != "body") or "body",
            problem=err.get("msg", "invalid"),
        )
        for err in exc.errors()
    ]
    log_event(logging.WARNING, "request_rejected", {
        "path": request.url.path,
        "status": 400,
        "error_code": ErrorCode.INVALID_REQUEST.value,
        "fields_with_errors": [d.field for d in details],
    })
    return error_response(400, ErrorCode.INVALID_REQUEST, "The request body is not valid.", details=details)


@app.exception_handler(LLMConfigError)
async def handle_llm_config_error(request: Request, exc: LLMConfigError) -> JSONResponse:
    # Raised while building the graph (first /ask): e.g. ANTHROPIC_API_KEY is empty.
    # The log gets our own explanatory text; the client gets a generic message.
    log_event(logging.ERROR, "llm_not_configured", {
        "path": request.url.path,
        "status": 500,
        "error_code": ErrorCode.LLM_NOT_CONFIGURED.value,
        "reason": str(exc),
    })
    return error_response(500, ErrorCode.LLM_NOT_CONFIGURED, SAFE_CONFIG_MESSAGE)


@app.exception_handler(Exception)
async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    # Last resort for failures outside /ask's own try/except (it handles its own).
    log_event(logging.ERROR, "unhandled_error", {
        "path": request.url.path, "status": 500, "error_code": ErrorCode.INTERNAL_ERROR.value,
    }, exc_info=True)
    return error_response(500, ErrorCode.INTERNAL_ERROR, SAFE_INTERNAL_MESSAGE)


def get_agent_graph() -> CompiledStateGraph:
    """Dependency: the process-wide compiled graph, built on first use.

    One graph per process matters: its MemorySaver holds every thread's history, so
    a follow-up with the same thread_id sees the earlier messages. Tests replace this
    dependency (app.dependency_overrides) with a graph around a fake model.
    """
    return get_graph()


ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse, "description": "Invalid body, or the question was blocked by the guard"},
    500: {"model": ErrorResponse, "description": "LLM not configured, or an unexpected error"},
    504: {"model": ErrorResponse, "description": "The agent hit its step (recursion) limit"},
}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """The one-page front end (app/static/index.html): a question box that calls POST /ask."""
    return FileResponse(INDEX_HTML, media_type="text/html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model=get_settings().model_name)


@app.post("/ask", response_model=AskResponse, responses=ERROR_RESPONSES)
def ask(
    body: AskRequest,
    graph: Annotated[CompiledStateGraph, Depends(get_agent_graph)],
) -> AskResponse:
    # A plain `def` (not `async def`): run_agent blocks on model and DuckDB calls, so
    # FastAPI runs it in its thread pool and the event loop stays free for other requests.
    thread_id = body.thread_id or str(uuid.uuid4())
    started = time.perf_counter()
    fields: dict[str, Any] = {"thread_id": thread_id, "question_chars": len(body.question)}
    timer = StepTimer()  # ours, so a failed run's timings still reach the log

    try:
        result = run_agent(body.question, thread_id=thread_id, graph=graph, timer=timer)
    except Exception as exc:
        fields.update(status=500, error_code=ErrorCode.INTERNAL_ERROR.value,
                      latency_ms=elapsed_ms(started), **timer.summary())
        log_event(logging.ERROR, "ask_failed", fields, exc_info=True)
        raise ApiError(500, ErrorCode.INTERNAL_ERROR, SAFE_INTERNAL_MESSAGE, thread_id) from exc

    latency_ms = elapsed_ms(started)
    fields.update(
        tool_calls=result["tool_calls"],
        sql_queries=len(result["sql_queries"]),
        latency_ms=latency_ms,
        # Where the time went: one entry per model call, in order, plus all tool time.
        # A slow first entry with fast tools points upstream (network / API), not at us.
        **timer.summary(),
    )

    if result["blocked"]:
        fields.update(status=400, error_code=ErrorCode.QUESTION_BLOCKED.value)
        log_event(logging.WARNING, "ask_blocked", fields)
        raise ApiError(400, ErrorCode.QUESTION_BLOCKED, result["answer"], thread_id)

    if result["hit_recursion_limit"]:
        fields.update(status=504, error_code=ErrorCode.AGENT_STEP_LIMIT.value)
        log_event(logging.WARNING, "ask_step_limit", fields)
        raise ApiError(504, ErrorCode.AGENT_STEP_LIMIT, result["answer"], thread_id)

    fields.update(status=200)
    log_event(logging.INFO, "ask_ok", fields)
    return AskResponse(
        answer=result["answer"],
        thread_id=thread_id,
        sql_queries=result["sql_queries"],
        tools_used=result["tools_used"],
        tool_calls=result["tool_calls"],
        latency_ms=latency_ms,
    )
