"""The SQL guard: reads allowed, writes and tricks rejected, rows capped."""

from __future__ import annotations

import pytest

from app.tools import run_sql
from app.tools.sql_tool import check_sql


def ask(query: str) -> dict:
    """Call the tool exactly as the agent will (through LangChain's invoke)."""
    return run_sql.invoke({"query": query})


# --- allowed -----------------------------------------------------------------

@pytest.mark.parametrize("query", [
    "SELECT count(*) AS n FROM customers",
    "select count(*) as n from customers;",  # lower case + trailing semicolon
    "WITH c AS (SELECT * FROM customers) SELECT count(*) AS n FROM c",
    "  -- leading comment\nSELECT count(*) AS n FROM customers -- trailing comment",
    "(SELECT count(*) AS n FROM customers)",
])
def test_select_allowed(query):
    result = ask(query)
    assert "error" not in result, result
    assert result["columns"] == ["n"]
    assert result["rows"] == [[200]]
    assert result["truncated"] is False


def test_blocked_words_inside_strings_and_identifiers_are_fine():
    # 'update' / 'drop' are data here, not SQL keywords, so the guard must not reject them.
    result = ask("SELECT 'please update; drop nothing' AS note, \"segment\" FROM customers LIMIT 1")
    assert "error" not in result, result
    assert result["rows"][0][0] == "please update; drop nothing"


def test_column_names_containing_keywords_are_fine():
    # load_batch_id contains LOAD; the guard matches whole words only.
    result = ask("SELECT count(DISTINCT load_batch_id) AS batches FROM target_transactions")
    assert "error" not in result, result


def test_result_values_are_json_friendly():
    result = ask("SELECT txn_date, amount, loaded_at FROM target_transactions ORDER BY txn_id LIMIT 1")
    txn_date, amount, loaded_at = result["rows"][0]
    assert isinstance(txn_date, str) and isinstance(amount, float) and isinstance(loaded_at, str)


# --- rejected ----------------------------------------------------------------

@pytest.mark.parametrize("query", [
    "DELETE FROM target_transactions",
    "DROP TABLE customers",
    "UPDATE accounts SET status = 'Closed'",
    "INSERT INTO customers VALUES ('X', 'Y', 'Z', 'Retail', DATE '2026-01-01')",
    "ALTER TABLE customers ADD COLUMN x INT",
    "CREATE TABLE x AS SELECT 1",
    "ATTACH 'other.duckdb' AS other",
    "PRAGMA database_list",
    "COPY customers TO 'out.csv'",
    "SET enable_external_access = true",
    "INSTALL httpfs",
])
def test_write_and_command_statements_rejected(query):
    result = ask(query)
    assert "error" in result and "hint" in result


@pytest.mark.parametrize("query", [
    "SELECT 1; DROP TABLE customers",
    "SELECT 1; SELECT 2",
    "SELECT 1;/* sneaky */DELETE FROM customers",
])
def test_multiple_statements_rejected(query):
    result = ask(query)
    assert "error" in result
    assert "Multiple statements" in result["error"]


@pytest.mark.parametrize("query", [
    # write hidden behind a SELECT start
    "WITH x AS (DELETE FROM customers RETURNING *) SELECT * FROM x",
    # file reads (also blocked by the read-only, no-external-access connection)
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_text('~/.aws/credentials')",
])
def test_hidden_writes_and_file_reads_rejected(query):
    result = ask(query)
    assert "error" in result and "hint" in result


def test_db_layer_blocks_file_access_even_if_guard_is_bypassed():
    # Replacement scan of a file path has no blocked keyword, so the text guard
    # lets it through: the read-only / no-external-access connection must stop it.
    result = ask("SELECT * FROM '/etc/passwd'")
    assert "error" in result


@pytest.mark.parametrize("query", ["", "   ", "-- only a comment", "EXPLAIN SELECT 1", "SUMMARIZE customers"])
def test_empty_and_non_select_rejected(query):
    assert "error" in ask(query)


def test_bad_sql_returns_error_with_hint_not_exception():
    result = ask("SELECT no_such_column FROM customers")
    assert "error" in result
    assert "describe_table" in result["hint"]

    result = ask("SELECT * FROM no_such_table")
    assert "error" in result
    assert "list_tables" in result["hint"]


def test_check_sql_strips_comments_and_semicolon():
    sql, error = check_sql("SELECT 1 AS x; -- done")
    assert error is None
    assert sql == "SELECT 1 AS x"


# --- row cap -----------------------------------------------------------------

def test_row_cap_applied(row_limit):
    row_limit(50)
    result = ask("SELECT txn_id FROM source_transactions")
    assert result["row_count"] == 50
    assert len(result["rows"]) == 50
    assert result["truncated"] is True
    assert "note" in result


def test_row_cap_overrides_bigger_limit_in_query(row_limit):
    row_limit(10)
    result = ask("SELECT txn_id FROM source_transactions LIMIT 1000")
    assert result["row_count"] == 10 and result["truncated"] is True


def test_exactly_at_cap_is_not_truncated(row_limit):
    row_limit(200)
    result = ask("SELECT customer_id FROM customers")  # exactly 200 rows
    assert result["row_count"] == 200
    assert result["truncated"] is False


def test_default_cap_comes_from_settings():
    result = ask("SELECT txn_id FROM source_transactions")
    assert result["row_count"] == 200  # SQL_ROW_LIMIT default
    assert result["truncated"] is True
