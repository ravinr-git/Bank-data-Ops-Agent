"""simulate_fee_change: a pricing what-if computed from real transactions.

"If the card fee went from 1.5% to 2%, how much more would November have earned?"

Pure SQL + Decimal arithmetic, no LLM inside: the model only chooses the
arguments, so the figure it reports is exactly what the data gives.

Assumptions (also returned to the model so it can state them):
  - The fee is a flat percentage of each transaction's amount.
  - Revenue is computed on source_transactions, the system of record. The target
    table has duplicates, orphans and missing rows, so it would over/under-count.
  - Customer behaviour does not change with the fee (same transactions, same amounts).
  - Fees are computed on the month's total volume and rounded to 2 decimals.
"""

from __future__ import annotations

import datetime as dt
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from langchain_core.tools import tool

from app.db import get_connection
from app.tools.common import database_error, jsonable, tool_error

TABLE = "source_transactions"
_MONTH_RE = re.compile(r"^\s*(\d{4})-(\d{1,2})\s*$")
CENT = Decimal("0.01")


def _money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _parse_pct(value: Any, label: str) -> tuple[Decimal | None, dict | None]:
    try:
        pct = Decimal(str(value).strip().rstrip("%"))
    except Exception:  # noqa: BLE001 - any parse failure becomes a tool error
        pct = None
    if pct is None or not pct.is_finite() or pct < 0 or pct > 100:
        return None, tool_error(
            f"{label} {value!r} is not a percentage between 0 and 100.",
            "Pass the fee as a percent number: 1.5 means 1.5% (not 0.015).",
        )
    return pct, None


def _parse_month(value: str) -> tuple[tuple[dt.date, dt.date] | None, dict | None]:
    match = _MONTH_RE.match(str(value or ""))
    if match:
        year, month = int(match.group(1)), int(match.group(2))
        if 1 <= month <= 12:
            start = dt.date(year, month, 1)
            next_month = dt.date(year + (month == 12), month % 12 + 1, 1)
            return (start, next_month - dt.timedelta(days=1)), None
    return None, tool_error(
        f"month {value!r} is not a valid month.",
        "Use format YYYY-MM, e.g. month='2026-11' for November 2026.",
    )


def simulate(channel: str, current_fee_pct: Any, new_fee_pct: Any, month: str) -> dict[str, Any]:
    """Plain function behind the tool (tests call it directly)."""
    current, error = _parse_pct(current_fee_pct, "current_fee_pct")
    if error:
        return error
    new, error = _parse_pct(new_fee_pct, "new_fee_pct")
    if error:
        return error
    bounds, error = _parse_month(month)
    if error:
        return error
    start, end = bounds

    try:
        with get_connection() as con:
            channels = [r[0] for r in con.execute(
                f"SELECT DISTINCT channel FROM {TABLE} ORDER BY 1").fetchall()]
            wanted = str(channel or "").strip().lower()
            match = next((c for c in channels if c.lower() == wanted), None)
            if match is None:
                return tool_error(
                    f"Unknown channel: {channel!r}.",
                    f"Use one of: {', '.join(channels)}.",
                    available_channels=channels,
                )
            data_min, data_max = con.execute(f"SELECT min(txn_date), max(txn_date) FROM {TABLE}").fetchone()
            count, volume = con.execute(
                f"SELECT count(*), coalesce(sum(amount), 0) FROM {TABLE} "
                f"WHERE channel = ? AND txn_date BETWEEN ? AND ?",
                [match, start, end],
            ).fetchone()
    except Exception as exc:  # noqa: BLE001 - tools return errors, never raise
        return database_error(exc)

    if count == 0:
        return tool_error(
            f"No {match} transactions in {start:%Y-%m}.",
            f"The data covers {data_min} to {data_max}. Pick a month in that range.",
        )

    volume = Decimal(volume)
    current_revenue = _money(volume * current / 100)
    new_revenue = _money(volume * new / 100)
    difference = new_revenue - current_revenue
    pct_change = None if current_revenue == 0 else _money(difference / current_revenue * 100)
    return {
        "channel": match,
        "month": f"{start:%Y-%m}",
        "date_range": {"start_date": start.isoformat(), "end_date": end.isoformat()},
        "transaction_count": count,
        "transaction_volume": jsonable(_money(volume)),
        "current_fee_pct": jsonable(current),
        "new_fee_pct": jsonable(new),
        "current_fee_revenue": jsonable(current_revenue),
        "new_fee_revenue": jsonable(new_revenue),
        "revenue_difference": jsonable(difference),
        "revenue_change_pct": jsonable(pct_change),
        "currency": "GBP",
        "assumptions": [
            "Fee is a flat percentage of each transaction amount.",
            "Computed on source_transactions (system of record), not the target load.",
            "Same transactions and amounts under the new fee (no behaviour change).",
        ],
    }


@tool(parse_docstring=True)
def simulate_fee_change(channel: str, current_fee_pct: float, new_fee_pct: float, month: str) -> dict[str, Any]:
    """Pricing scenario: fee revenue for one channel and month at the current fee vs a new fee.

    Use this for what-if questions about changing a transaction fee, e.g. "if the
    card fee went from 1.5% to 2%, how much extra revenue would November have made?".
    Computed from the real source transactions of that month (percentage of each
    amount). Returns the transaction count and volume, revenue at both fees, and
    the difference (new minus current). Do not compute this yourself with run_sql.

    Args:
        channel: Transaction channel: Card, Transfer, ATM or Online.
        current_fee_pct: Current fee as a percent, e.g. 1.5 for 1.5%.
        new_fee_pct: Proposed fee as a percent, e.g. 2 for 2%.
        month: Calendar month, format YYYY-MM, e.g. "2026-11".
    """
    return simulate(channel, current_fee_pct, new_fee_pct, month)
