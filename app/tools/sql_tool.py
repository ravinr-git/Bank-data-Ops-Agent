"""run_sql: the model's general-purpose query tool, behind a SQL guard.

Three independent layers stop a write or a file read, so one mistake in any
single layer is not enough:

  1. Text guard (`check_sql`): one statement only, it must start with SELECT
     or WITH, and no blocked keyword may appear outside string literals and
     comments.
  2. Parser guard: DuckDB's own parser must see exactly one SELECT statement
     (catches anything the text guard's simple rules miss).
  3. Database: the connection is read-only with external access disabled
     (app/db.py), so even a query that slipped through cannot write or read files.

Then the query is wrapped as `SELECT * FROM (<query>) LIMIT <cap + 1>` so the
result never exceeds SQL_ROW_LIMIT rows; fetching one extra row tells us
whether the result was truncated.
"""

from __future__ import annotations

import re
from typing import Any

import duckdb
from langchain_core.tools import tool

from app.config import get_settings
from app.db import get_connection
from app.tools.common import database_error, jsonable_rows, tool_error

BLOCKED_KEYWORDS = (
    # writes and DDL
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE", "TRUNCATE", "MERGE", "UPSERT",
    # file / database / session commands
    "COPY", "ATTACH", "DETACH", "PRAGMA", "INSTALL", "LOAD", "SET", "RESET", "EXPORT",
    "IMPORT", "CALL", "USE", "VACUUM", "CHECKPOINT", "GRANT", "REVOKE",
    # table functions that read files (also blocked at DB level by enable_external_access=false)
    "READ_CSV", "READ_CSV_AUTO", "READ_PARQUET", "PARQUET_SCAN", "READ_JSON",
    "READ_JSON_AUTO", "READ_TEXT", "READ_BLOB", "GLOB",
)
_BLOCKED_RE = re.compile(r"\b(" + "|".join(BLOCKED_KEYWORDS) + r")\b", re.IGNORECASE)
_FIRST_WORD_RE = re.compile(r"^\s*\(*\s*([A-Za-z]+)")


def _scan(sql: str) -> tuple[str, str]:
    """Walk the SQL once and return two versions of it:

    - masked:      string literals, quoted identifiers and comments blanked out, so
                   keyword and semicolon checks don't trip on e.g. WHERE note = 'drop';
    - no_comments: the real query with only comments removed (what we execute).
    """
    masked: list[str] = []
    clean: list[str] = []
    i, n = 0, len(sql)
    while i < n:
        ch, nxt = sql[i], sql[i + 1] if i + 1 < n else ""
        if ch == "-" and nxt == "-":  # line comment
            end = sql.find("\n", i)
            end = n if end == -1 else end
            masked.append(" ")
            clean.append(" ")
            i = end
        elif ch == "/" and nxt == "*":  # block comment
            end = sql.find("*/", i + 2)
            end = n if end == -1 else end + 2
            masked.append(" ")
            clean.append(" ")
            i = end
        elif ch in ("'", '"'):  # 'string' or "identifier"; a doubled quote is an escape
            j = i + 1
            while j < n:
                if sql[j] == ch:
                    if j + 1 < n and sql[j + 1] == ch:
                        j += 2
                        continue
                    break
                j += 1
            j = min(j + 1, n)
            masked.append(ch + ch)
            clean.append(sql[i:j])
            i = j
        elif ch == "$" and nxt == "$":  # $$dollar-quoted string$$
            end = sql.find("$$", i + 2)
            end = n if end == -1 else end + 2
            masked.append("''")
            clean.append(sql[i:end])
            i = end
        else:
            masked.append(ch)
            clean.append(ch)
            i += 1
    return "".join(masked), "".join(clean)


def check_sql(query: str) -> tuple[str | None, dict[str, Any] | None]:
    """Validate a query. Returns (query_to_run, None) if allowed, else (None, error dict)."""
    if not query or not query.strip():
        return None, tool_error("Empty query.", "Send one SELECT (or WITH ... SELECT) statement.")

    masked, clean = _scan(query)
    masked = masked.strip().rstrip(";").strip()
    clean = clean.strip().rstrip(";").strip()

    if not masked:
        return None, tool_error("The query contains only comments.", "Send one SELECT statement.")

    if ";" in masked:
        return None, tool_error(
            "Multiple statements are not allowed.",
            "Send exactly one SELECT statement per run_sql call, without ';' between statements.",
        )

    first = _FIRST_WORD_RE.match(masked)
    if not first or first.group(1).upper() not in ("SELECT", "WITH"):
        return None, tool_error(
            "Only read queries are allowed: the query must start with SELECT or WITH.",
            "Rewrite it as a SELECT. This tool can never change data.",
        )

    blocked = _BLOCKED_RE.search(masked)
    if blocked:
        word = blocked.group(1).upper()
        return None, tool_error(
            f"Blocked keyword: {word}. The database is read-only and run_sql only runs SELECT queries.",
            "Remove the write/command part and send a plain SELECT. If you only need a count or "
            "a check, a SELECT can answer it.",
        )

    # Layer 2: DuckDB's own parser must agree it is a single SELECT.
    try:
        statements = duckdb.connect(":memory:").extract_statements(clean)
    except duckdb.Error as exc:
        return None, database_error(exc)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        return None, tool_error(
            "Only a single SELECT statement is allowed.",
            "Send exactly one SELECT (or WITH ... SELECT) statement.",
        )
    return clean, None


def execute_select(query: str, row_limit: int | None = None) -> dict[str, Any]:
    """Guard, cap and run a query. Plain function so tests can call it directly."""
    limit = row_limit or get_settings().sql_row_limit
    sql, error = check_sql(query)
    if error:
        return error
    # Newlines matter: they keep a trailing `-- comment` from swallowing the ')'.
    capped = f"SELECT * FROM (\n{sql}\n) AS _capped LIMIT {limit + 1}"
    try:
        with get_connection() as con:
            cursor = con.execute(capped)
            columns = [d[0] for d in cursor.description]
            rows = cursor.fetchall()
    except Exception as exc:  # noqa: BLE001 - tools return errors, never raise
        return database_error(exc)

    truncated = len(rows) > limit
    rows = rows[:limit]
    result: dict[str, Any] = {
        "columns": columns,
        "rows": jsonable_rows(rows),
        "row_count": len(rows),
        "truncated": truncated,
    }
    if truncated:
        result["note"] = (
            f"Only the first {limit} rows are shown. Use GROUP BY / aggregates (count, sum) "
            "or a tighter WHERE clause instead of reading raw rows."
        )
    return result


@tool(parse_docstring=True)
def run_sql(query: str) -> dict[str, Any]:
    """Run one read-only SQL query (DuckDB dialect) against the bank data warehouse and return the rows.

    Use for counts, totals, top-N lists, filters and joins that the dedicated
    tools do not cover. Only a single SELECT or WITH ... SELECT is allowed:
    INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, COPY, ATTACH, PRAGMA and multiple
    statements are rejected. Results are capped at a few hundred rows, so
    aggregate in SQL (count, sum, GROUP BY) rather than fetching raw rows.
    For source-vs-target comparisons prefer reconcile_source_target; for nulls
    and duplicates in one table prefer data_quality_check.

    Args:
        query: One SELECT statement, e.g. "SELECT count(*) FROM target_transactions WHERE txn_date BETWEEN DATE '2026-11-01' AND DATE '2026-11-30'".
    """
    return execute_select(query)
