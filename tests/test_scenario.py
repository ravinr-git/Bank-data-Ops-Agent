"""simulate_fee_change: figures must match an independent DuckDB calculation."""

from __future__ import annotations

from decimal import Decimal

import duckdb
import pytest

from app.config import DB_PATH
from app.tools import simulate_fee_change

NOV_CARD = {"channel": "Card", "current_fee_pct": 1.5, "new_fee_pct": 2.0, "month": "2026-11"}


def card_volume(month_start: str, month_end: str, channel: str = "Card") -> tuple[int, Decimal]:
    """Independent check: query DuckDB directly, not through the tool."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        return con.execute(
            "SELECT count(*), sum(amount) FROM source_transactions "
            "WHERE channel = ? AND txn_date BETWEEN ? AND ?",
            [channel, month_start, month_end],
        ).fetchone()
    finally:
        con.close()


@pytest.fixture(scope="module")
def nov():
    return simulate_fee_change.invoke(NOV_CARD)


def test_figures_match_independent_sql(nov):
    count, volume = card_volume("2026-11-01", "2026-11-30")
    assert nov["transaction_count"] == count
    assert Decimal(str(nov["transaction_volume"])) == volume
    assert Decimal(str(nov["current_fee_revenue"])) == (volume * Decimal("0.015")).quantize(Decimal("0.01"))
    assert Decimal(str(nov["new_fee_revenue"])) == (volume * Decimal("0.02")).quantize(Decimal("0.01"))


def test_difference_is_new_minus_current(nov):
    diff = Decimal(str(nov["new_fee_revenue"])) - Decimal(str(nov["current_fee_revenue"]))
    assert Decimal(str(nov["revenue_difference"])) == diff
    assert diff > 0
    # 1.5% -> 2% is a one-third rise.
    assert nov["revenue_change_pct"] == pytest.approx(33.33, abs=0.01)


def test_shape(nov):
    assert nov["channel"] == "Card"
    assert nov["month"] == "2026-11"
    assert nov["date_range"] == {"start_date": "2026-11-01", "end_date": "2026-11-30"}
    assert nov["assumptions"]


def test_channel_is_case_insensitive():
    result = simulate_fee_change.invoke({**NOV_CARD, "channel": " card "})
    assert result["channel"] == "Card"


def test_same_fee_means_no_difference():
    result = simulate_fee_change.invoke({**NOV_CARD, "new_fee_pct": 1.5})
    assert result["revenue_difference"] == 0
    assert result["revenue_change_pct"] == 0


def test_fee_cut_is_negative():
    result = simulate_fee_change.invoke({**NOV_CARD, "new_fee_pct": 1.0})
    assert result["revenue_difference"] < 0


def test_other_channel_and_month():
    count, volume = card_volume("2026-09-01", "2026-09-30", "ATM")
    result = simulate_fee_change.invoke({"channel": "ATM", "current_fee_pct": 0, "new_fee_pct": 1, "month": "2026-9"})
    assert result["transaction_count"] == count
    assert Decimal(str(result["new_fee_revenue"])) == (volume / 100).quantize(Decimal("0.01"))
    assert result["revenue_change_pct"] is None  # change from zero revenue is undefined


@pytest.mark.parametrize(
    ("override", "fragment"),
    [
        ({"channel": "Crypto"}, "Unknown channel"),
        ({"month": "November"}, "not a valid month"),
        ({"month": "2026-13"}, "not a valid month"),
        ({"month": "2025-01"}, "No Card transactions"),
        ({"current_fee_pct": -1}, "current_fee_pct"),
        ({"new_fee_pct": 150}, "new_fee_pct"),
    ],
)
def test_bad_input_returns_error_with_hint(override, fragment):
    result = simulate_fee_change.invoke({**NOV_CARD, **override})
    assert fragment in result["error"]
    assert result["hint"]


def test_tool_is_bound_to_the_agent():
    from app.tools import ALL_TOOLS

    assert simulate_fee_change in ALL_TOOLS
