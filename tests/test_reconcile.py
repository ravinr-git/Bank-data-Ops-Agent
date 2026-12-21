"""reconcile_source_target must find exactly what generate_data.py injected."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.tools import reconcile_source_target

FULL_RANGE = {"start_date": "2026-09-01", "end_date": "2026-11-30"}
MONTHS = {
    "2026-09": ("2026-09-01", "2026-09-30"),
    "2026-10": ("2026-10-01", "2026-10-31"),
    "2026-11": ("2026-11-01", "2026-11-30"),
}


@pytest.fixture(scope="module")
def full():
    return reconcile_source_target.invoke(FULL_RANGE)


def test_counts_match_answer_key(full, issues):
    assert full["missing_in_target"]["count"] == issues["missing_in_target"]["count"]
    assert full["amount_mismatches"]["count"] == issues["amount_mismatch"]["count"]
    assert full["duplicate_txn_ids"]["count"] == issues["duplicate_txn_ids"]["count"]
    assert full["duplicate_txn_ids"]["extra_rows_in_target"] == issues["duplicate_txn_ids"]["extra_rows_in_target"]
    assert full["orphans_in_target"]["count"] == issues["orphans_in_target"]["count"]
    assert full["null_currency_in_target"]["count"] == issues["null_currency"]["count"]
    assert full["is_reconciled"] is False


def test_row_counts_add_up(full, issues):
    src, tgt = full["source"]["row_count"], full["target"]["row_count"]
    expected_target = (src - full["missing_in_target"]["count"]
                       + full["duplicate_txn_ids"]["extra_rows_in_target"]
                       + full["orphans_in_target"]["count"])
    assert tgt == expected_target
    assert src == 20000 and tgt == 19980


def test_sample_ids_come_from_answer_key(full, issues):
    pairs = [
        ("missing_in_target", "missing_in_target"),
        ("orphans_in_target", "orphans_in_target"),
        ("amount_mismatches", "amount_mismatch"),
        ("duplicate_txn_ids", "duplicate_txn_ids"),
        ("null_currency_in_target", "null_currency"),
    ]
    for result_key, issue_key in pairs:
        expected_ids = {r["txn_id"] for r in issues[issue_key]["rows"]}
        sample_ids = {r["txn_id"] for r in full[result_key]["sample"]}
        assert sample_ids, result_key
        assert sample_ids <= expected_ids, result_key


def test_mismatch_amounts_match_answer_key(full, issues):
    key = {r["txn_id"]: r for r in issues["amount_mismatch"]["rows"]}
    for row in full["amount_mismatches"]["sample"]:
        expected = key[row["txn_id"]]
        assert Decimal(str(row["source_amount"])) == Decimal(expected["source_amount"])
        assert Decimal(str(row["target_amount"])) == Decimal(expected["target_amount"])


@pytest.mark.parametrize("month", list(MONTHS))
def test_monthly_counts_match_answer_key(month, issues):
    start, end = MONTHS[month]
    r = reconcile_source_target.invoke({"start_date": start, "end_date": end})
    assert r["missing_in_target"]["count"] == issues["missing_in_target"]["by_month"].get(month, 0)
    assert r["amount_mismatches"]["count"] == issues["amount_mismatch"]["by_month"].get(month, 0)
    assert r["duplicate_txn_ids"]["count"] == issues["duplicate_txn_ids"]["by_month"].get(month, 0)
    assert r["orphans_in_target"]["count"] == issues["orphans_in_target"]["by_month"].get(month, 0)
    assert r["null_currency_in_target"]["count"] == issues["null_currency"]["by_month"].get(month, 0)


def test_monthly_results_sum_to_full_range(full):
    months = [reconcile_source_target.invoke({"start_date": s, "end_date": e}) for s, e in MONTHS.values()]
    assert sum(m["source"]["row_count"] for m in months) == full["source"]["row_count"]
    assert sum(m["target"]["row_count"] for m in months) == full["target"]["row_count"]


def test_range_outside_data_is_empty_with_note():
    r = reconcile_source_target.invoke({"start_date": "2025-01-01", "end_date": "2025-01-31"})
    assert r["source"]["row_count"] == 0 and r["target"]["row_count"] == 0
    assert "2026-09-01" in r["note"]


@pytest.mark.parametrize("args, fragment", [
    ({"start_date": "Nov 2026", "end_date": "2026-11-30"}, "YYYY-MM-DD"),
    ({"start_date": "2026-11-01", "end_date": "2026-11-31"}, "YYYY-MM-DD"),
    ({"start_date": "2026-11-30", "end_date": "2026-11-01"}, "Swap"),
])
def test_bad_dates_return_error_with_hint(args, fragment):
    r = reconcile_source_target.invoke(args)
    assert "error" in r
    assert fragment in r["hint"]
