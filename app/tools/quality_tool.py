"""data_quality_check: profile one table for the usual load problems.

For the chosen table it reports:
  - row count
  - NULL count per column
  - duplicate business keys (e.g. txn_id appearing more than once)
  - min / max of every DATE / TIMESTAMP column
  - negative values in every numeric column (amounts should be >= 0 here)
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from app.db import get_connection
from app.tools.common import check_table_name, database_error, jsonable

# Business key per table. target_transactions has no PRIMARY KEY constraint
# (it is a raw load), so the key can't always be read from the schema.
KEY_COLUMNS = {
    "customers": "customer_id",
    "accounts": "account_id",
    "source_transactions": "txn_id",
    "target_transactions": "txn_id",
}
DATE_TYPES = ("DATE", "TIMESTAMP")
NUMERIC_PREFIXES = ("DECIMAL", "DOUBLE", "FLOAT", "REAL", "INTEGER", "BIGINT", "SMALLINT", "TINYINT", "HUGEINT")
SAMPLE_SIZE = 10


def profile_table(table_name: str) -> dict[str, Any]:
    """Plain function behind the tool (tests call it directly)."""
    name, error = check_table_name(table_name)
    if error:
        return error
    try:
        with get_connection() as con:
            described = con.execute(f'DESCRIBE "{name}"').fetchall()
            columns = [(r[0], r[1].upper()) for r in described]
            primary = [r[0] for r in described if r[3] == "PRI"]
            key = KEY_COLUMNS.get(name) or (primary[0] if primary else columns[0][0])

            null_exprs = ", ".join(f'count(*) FILTER (WHERE "{c}" IS NULL)' for c, _ in columns)
            row_count, *nulls = con.execute(f'SELECT count(*), {null_exprs} FROM "{name}"').fetchone()
            null_counts = dict(zip((c for c, _ in columns), nulls))

            dup_sql = f'FROM "{name}" GROUP BY "{key}" HAVING count(*) > 1'
            dup_keys, dup_extra = con.execute(
                f'SELECT count(*), coalesce(sum(n - 1), 0) FROM (SELECT count(*) AS n {dup_sql})'
            ).fetchone()
            dup_sample = [
                {key: jsonable(k), "copies": n}
                for k, n in con.execute(
                    f'SELECT "{key}", count(*) {dup_sql} ORDER BY 1 LIMIT {SAMPLE_SIZE}'
                ).fetchall()
            ]

            date_ranges = {}
            for c, t in columns:
                if t.startswith(DATE_TYPES):
                    lo, hi = con.execute(f'SELECT min("{c}"), max("{c}") FROM "{name}"').fetchone()
                    date_ranges[c] = {"min": jsonable(lo), "max": jsonable(hi)}

            negatives = {}
            for c, t in columns:
                if t.startswith(NUMERIC_PREFIXES):
                    (neg,) = con.execute(f'SELECT count(*) FROM "{name}" WHERE "{c}" < 0').fetchone()
                    negatives[c] = neg
    except Exception as exc:  # noqa: BLE001 - tools return errors, never raise
        return database_error(exc)

    return {
        "table_name": name,
        "row_count": row_count,
        "null_counts": null_counts,
        "columns_with_nulls": [c for c, n in null_counts.items() if n],
        "key_column": key,
        "duplicate_keys": {"count": dup_keys, "extra_rows": dup_extra, "sample": dup_sample},
        "date_ranges": date_ranges,
        "negative_values": negatives,
    }


@tool(parse_docstring=True)
def data_quality_check(table_name: str) -> dict[str, Any]:
    """Profile one table for data quality problems.

    Use this for questions about NULL values, duplicate IDs/keys, the date range a
    table covers, or negative amounts in a single table. Returns the row count,
    NULL count per column, duplicate key count (with extra rows and samples),
    min/max of every date column, and negative-value counts per numeric column.
    To compare source with target use reconcile_source_target instead.

    Args:
        table_name: Exact table name as returned by list_tables, e.g. "target_transactions".
    """
    return profile_table(table_name)
