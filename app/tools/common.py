"""Helpers shared by every tool: JSON-safe values and the standard error shape.

Tools return plain dicts. LangGraph's ToolNode turns a dict into the text of a
ToolMessage, so every value must be JSON-serialisable: DuckDB gives back
Decimal, date and datetime objects, which `jsonable()` converts.

Errors are never raised to the graph. A tool returns `tool_error(...)` instead,
so the model sees *what* went wrong and a *hint* for fixing its next call.
"""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import duckdb

from app.db import DatabaseNotFoundError, list_table_names


def jsonable(value: Any) -> Any:
    """Convert one DuckDB value to something json.dumps accepts."""
    if isinstance(value, Decimal):
        # Money columns are DECIMAL(12,2); float keeps them numeric for the model
        # and prints exactly as stored (222.85 -> 222.85) at this precision.
        return float(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    return value


def jsonable_rows(rows: list[tuple]) -> list[list[Any]]:
    return [[jsonable(v) for v in row] for row in rows]


def tool_error(error: str, hint: str, **extra: Any) -> dict[str, Any]:
    """The one error shape every tool uses: {"error": ..., "hint": ..., **extra}."""
    return {"error": error, "hint": hint, **extra}


def database_error(exc: Exception) -> dict[str, Any]:
    """Map a database exception to an error + hint the model can act on."""
    if isinstance(exc, DatabaseNotFoundError):
        return tool_error(str(exc), "The database has not been generated. Tell the user to run `make data`.")
    if isinstance(exc, duckdb.CatalogException):
        return tool_error(
            f"Unknown table or function: {exc}",
            "Call list_tables to see the real table names, then describe_table for their columns.",
        )
    if isinstance(exc, duckdb.BinderException):
        return tool_error(
            f"Column or type problem: {exc}",
            "Call describe_table on the tables you used to check the exact column names and types.",
        )
    if isinstance(exc, duckdb.ParserException):
        return tool_error(
            f"SQL syntax error: {exc}",
            "Fix the SQL syntax (DuckDB dialect). Check commas, brackets and quotes.",
        )
    if isinstance(exc, duckdb.PermissionException):
        return tool_error(
            f"Not permitted: {exc}",
            "The database is read-only and cannot read files or the network. Query only the existing tables.",
        )
    if isinstance(exc, duckdb.ConversionException):
        return tool_error(
            f"Type conversion failed: {exc}",
            "Check literal formats: dates as DATE '2026-11-01', numbers without quotes.",
        )
    return tool_error(f"{type(exc).__name__}: {exc}", "Simplify the request and try again.")


def check_table_name(table_name: str) -> tuple[str | None, dict[str, Any] | None]:
    """Return (canonical_table_name, None) if the table exists, else (None, error dict).

    Only names that appear in the database's own catalogue are accepted, so a
    validated name is safe to put into SQL (inside double quotes).
    """
    try:
        tables = list_table_names()
    except Exception as exc:  # noqa: BLE001 - tools must not raise
        return None, database_error(exc)
    wanted = (table_name or "").strip().strip('"').lower()
    for name in tables:
        if name.lower() == wanted:
            return name, None
    return None, tool_error(
        f"Unknown table: {table_name!r}.",
        f"Use one of these exact table names: {', '.join(tables)}.",
        available_tables=tables,
    )
