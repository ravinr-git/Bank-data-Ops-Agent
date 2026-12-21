"""data_quality_check: null and duplicate counts must be correct."""

from __future__ import annotations

import pytest

from app.tools import data_quality_check, describe_table, list_tables


def check(table: str) -> dict:
    return data_quality_check.invoke({"table_name": table})


def test_target_nulls_match_answer_key(issues):
    r = check("target_transactions")
    assert r["null_counts"]["currency"] == issues["null_currency"]["count"]
    assert r["columns_with_nulls"] == ["currency"]
    assert all(n == 0 for c, n in r["null_counts"].items() if c != "currency")


def test_target_duplicates_match_answer_key(issues):
    r = check("target_transactions")
    assert r["key_column"] == "txn_id"
    assert r["duplicate_keys"]["count"] == issues["duplicate_txn_ids"]["count"]
    assert r["duplicate_keys"]["extra_rows"] == issues["duplicate_txn_ids"]["extra_rows_in_target"]
    expected_ids = {row["txn_id"] for row in issues["duplicate_txn_ids"]["rows"]}
    assert {s["txn_id"] for s in r["duplicate_keys"]["sample"]} <= expected_ids


@pytest.mark.parametrize("table", ["customers", "accounts", "source_transactions"])
def test_clean_tables_have_no_nulls_or_duplicates(table):
    r = check(table)
    assert r["columns_with_nulls"] == []
    assert r["duplicate_keys"]["count"] == 0


def test_dates_and_negatives():
    r = check("source_transactions")
    assert r["row_count"] == 20000
    assert r["date_ranges"]["txn_date"] == {"min": "2026-09-01", "max": "2026-11-30"}
    assert r["negative_values"] == {"amount": 0}
    assert "loaded_at" in check("target_transactions")["date_ranges"]


def test_table_name_is_case_insensitive():
    assert check("TARGET_TRANSACTIONS")["table_name"] == "target_transactions"


@pytest.mark.parametrize("bad", ["transactions", "customers; DROP TABLE customers", ""])
def test_unknown_table_returns_error_with_hint(bad):
    r = check(bad)
    assert "error" in r
    assert "target_transactions" in r["hint"]
    assert "target_transactions" in r["available_tables"]


# --- schema tools (same validation path) ---------------------------------------

def test_list_tables():
    names = {t["table_name"]: t["row_count"] for t in list_tables.invoke({})["tables"]}
    assert names == {"accounts": 300, "customers": 200,
                     "source_transactions": 20000, "target_transactions": 19980}


def test_describe_table():
    r = describe_table.invoke({"table_name": "target_transactions"})
    assert [c["name"] for c in r["columns"]][:2] == ["txn_id", "account_id"]
    assert len(r["sample_rows"]) == 3
    assert "error" in describe_table.invoke({"table_name": "nope"})
