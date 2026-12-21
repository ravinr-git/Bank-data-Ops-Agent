"""Schema tools: let the model see what data exists before it writes SQL."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from app.db import get_connection, list_table_names
from app.tools.common import check_table_name, database_error, jsonable_rows

SAMPLE_ROWS = 3


@tool
def list_tables() -> dict[str, Any]:
    """List every table in the bank data warehouse with its row count.

    Call this first when you do not know which tables exist or what they are
    called. The warehouse holds customers, accounts, and transactions as loaded
    from the source system (source_transactions) and into the warehouse
    (target_transactions). Then call describe_table for column details.
    """
    try:
        names = list_table_names()
        with get_connection() as con:
            tables = [
                {"table_name": n, "row_count": con.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0]}
                for n in names
            ]
    except Exception as exc:  # noqa: BLE001 - tools return errors, never raise
        return database_error(exc)
    return {"tables": tables}


@tool(parse_docstring=True)
def describe_table(table_name: str) -> dict[str, Any]:
    """Show one table's columns, data types, row count and 3 sample rows.

    Call this before writing SQL against a table whose exact column names or
    types you have not seen yet in this conversation.

    Args:
        table_name: Exact table name as returned by list_tables, e.g. "target_transactions".
    """
    name, error = check_table_name(table_name)
    if error:
        return error
    try:
        with get_connection() as con:
            columns = [
                {"name": r[0], "type": r[1], "nullable": r[2] == "YES", "primary_key": r[3] == "PRI"}
                for r in con.execute(f'DESCRIBE "{name}"').fetchall()
            ]
            row_count = con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
            sample = con.execute(f'SELECT * FROM "{name}" LIMIT {SAMPLE_ROWS}').fetchall()
    except Exception as exc:  # noqa: BLE001
        return database_error(exc)
    return {
        "table_name": name,
        "row_count": row_count,
        "columns": columns,
        "sample_rows": jsonable_rows(sample),
    }
