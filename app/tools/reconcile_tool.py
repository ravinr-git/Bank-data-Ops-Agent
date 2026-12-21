"""reconcile_source_target: compare what the source system sent with what the
warehouse loaded, for a date range. This is the core bank data-ops check.

All matching is on txn_id. A transaction is "in the range" by its txn_date
(source date for missing/mismatch checks, target date for orphans/duplicates).

Checks, each with a count and a few sample rows:
  missing_in_target   source txn_ids with no row in target (any date)
  orphans_in_target   target txn_ids that never existed in source
  amount_mismatches   txn_id in both, but a target amount differs from source
  duplicate_txn_ids   txn_ids that appear more than once in target
  null_currency       target rows whose currency is NULL
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from langchain_core.tools import tool

from app.db import get_connection
from app.tools.common import database_error, jsonable, tool_error

SAMPLE_SIZE = 10
SRC, TGT = "source_transactions", "target_transactions"


def _parse_date(value: str, label: str) -> tuple[dt.date | None, dict | None]:
    try:
        return dt.date.fromisoformat(str(value).strip()), None
    except ValueError:
        return None, tool_error(
            f"{label} {value!r} is not a valid date.",
            "Use ISO format YYYY-MM-DD, e.g. start_date='2026-11-01', end_date='2026-11-30'.",
        )


def reconcile(start_date: str, end_date: str) -> dict[str, Any]:
    """Plain function behind the tool (tests call it directly)."""
    start, error = _parse_date(start_date, "start_date")
    if error:
        return error
    end, error = _parse_date(end_date, "end_date")
    if error:
        return error
    if start > end:
        return tool_error(
            f"start_date {start} is after end_date {end}.",
            "Swap the dates: start_date must be on or before end_date.",
        )

    p = [start, end]  # bound parameters, never string-formatted into SQL
    try:
        with get_connection() as con:
            def one(sql: str) -> tuple:
                return con.execute(sql, p).fetchone()

            def many(sql: str) -> list[dict[str, Any]]:
                cur = con.execute(sql + f" LIMIT {SAMPLE_SIZE}", p)
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, map(jsonable, r))) for r in cur.fetchall()]

            data_min, data_max = con.execute(f"SELECT min(txn_date), max(txn_date) FROM {SRC}").fetchone()

            src_count, src_total = one(
                f"SELECT count(*), coalesce(sum(amount), 0) FROM {SRC} WHERE txn_date BETWEEN ? AND ?")
            tgt_count, tgt_total, tgt_distinct = one(
                f"SELECT count(*), coalesce(sum(amount), 0), count(DISTINCT txn_id) "
                f"FROM {TGT} WHERE txn_date BETWEEN ? AND ?")

            missing_sql = (
                f"FROM {SRC} s WHERE s.txn_date BETWEEN ? AND ? "
                f"AND NOT EXISTS (SELECT 1 FROM {TGT} t WHERE t.txn_id = s.txn_id)")
            missing_count, missing_amount = one(f"SELECT count(*), coalesce(sum(s.amount), 0) {missing_sql}")
            missing_sample = many(
                f"SELECT s.txn_id, s.txn_date, s.account_id, s.amount {missing_sql} ORDER BY s.txn_id")

            orphan_sql = (
                f"FROM {TGT} t WHERE t.txn_date BETWEEN ? AND ? "
                f"AND NOT EXISTS (SELECT 1 FROM {SRC} s WHERE s.txn_id = t.txn_id)")
            orphan_count, orphan_amount = one(f"SELECT count(*), coalesce(sum(t.amount), 0) {orphan_sql}")
            orphan_sample = many(
                f"SELECT t.txn_id, t.txn_date, t.account_id, t.amount, t.load_batch_id {orphan_sql} ORDER BY t.txn_id")

            # One row per txn_id: a duplicated txn_id with a wrong amount still counts once.
            mismatch_sql = (
                f"FROM {SRC} s JOIN {TGT} t USING (txn_id) "
                f"WHERE s.txn_date BETWEEN ? AND ? AND t.amount IS DISTINCT FROM s.amount")
            mismatch_count, mismatch_diff = one(
                f"SELECT count(DISTINCT txn_id), coalesce(sum(t.amount - s.amount), 0) {mismatch_sql}")
            mismatch_sample = many(
                f"SELECT DISTINCT txn_id, s.txn_date, s.amount AS source_amount, t.amount AS target_amount, "
                f"t.amount - s.amount AS difference {mismatch_sql} ORDER BY txn_id")

            dup_sql = (
                f"FROM {TGT} WHERE txn_date BETWEEN ? AND ? "
                f"GROUP BY txn_id HAVING count(*) > 1")
            dup_count, dup_extra = one(
                f"SELECT count(*), coalesce(sum(n - 1), 0) FROM (SELECT txn_id, count(*) AS n {dup_sql})")
            dup_sample = many(
                f"SELECT txn_id, count(*) AS copies, list(DISTINCT load_batch_id ORDER BY load_batch_id) "
                f"AS load_batch_ids {dup_sql} ORDER BY txn_id")

            null_sql = f"FROM {TGT} WHERE txn_date BETWEEN ? AND ? AND currency IS NULL"
            (null_count,) = one(f"SELECT count(*) {null_sql}")
            null_sample = many(f"SELECT txn_id, txn_date, load_batch_id {null_sql} ORDER BY txn_id")
    except Exception as exc:  # noqa: BLE001 - tools return errors, never raise
        return database_error(exc)

    result: dict[str, Any] = {
        "date_range": {"start_date": start.isoformat(), "end_date": end.isoformat()},
        "source": {"row_count": src_count, "total_amount": jsonable(src_total)},
        "target": {
            "row_count": tgt_count,
            "distinct_txn_ids": tgt_distinct,
            "total_amount": jsonable(tgt_total),
        },
        "difference_target_minus_source": {
            "row_count": tgt_count - src_count,
            "total_amount": jsonable(tgt_total - src_total),
        },
        "missing_in_target": {
            "count": missing_count, "amount": jsonable(missing_amount), "sample": missing_sample},
        "orphans_in_target": {
            "count": orphan_count, "amount": jsonable(orphan_amount), "sample": orphan_sample},
        "amount_mismatches": {
            "count": mismatch_count,
            "total_difference_target_minus_source": jsonable(mismatch_diff),
            "sample": mismatch_sample,
        },
        "duplicate_txn_ids": {
            "count": dup_count, "extra_rows_in_target": dup_extra, "sample": dup_sample},
        "null_currency_in_target": {"count": null_count, "sample": null_sample},
        "is_reconciled": not any(
            (missing_count, orphan_count, mismatch_count, dup_count, null_count)),
        "sample_size_limit": SAMPLE_SIZE,
    }
    if src_count == 0 and tgt_count == 0:
        result["note"] = (
            f"No transactions in this range. Data covers {jsonable(data_min)} to {jsonable(data_max)}."
        )
    return result


@tool(parse_docstring=True)
def reconcile_source_target(start_date: str, end_date: str) -> dict[str, Any]:
    """Reconcile source_transactions against target_transactions for a date range (inclusive).

    Use this for any question about whether the warehouse load matches the source:
    missing transactions, orphan/extra rows, amount mismatches, duplicate txn_ids,
    NULL currencies, or count and total differences between source and target.
    Returns source and target row counts and totals, and for each problem type a
    count plus up to 10 sample rows. For a calendar month pass its first and last
    day, e.g. November 2026 is start_date="2026-11-01", end_date="2026-11-30".

    Args:
        start_date: First day of the range, format YYYY-MM-DD (inclusive).
        end_date: Last day of the range, format YYYY-MM-DD (inclusive).
    """
    return reconcile(start_date, end_date)
