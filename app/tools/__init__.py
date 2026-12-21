"""The agent's tools. `ALL_TOOLS` is what the graph binds to the model."""

from app.tools.quality_tool import data_quality_check
from app.tools.reconcile_tool import reconcile_source_target
from app.tools.scenario_tool import simulate_fee_change
from app.tools.schema_tools import describe_table, list_tables
from app.tools.sql_tool import run_sql

ALL_TOOLS = [
    list_tables,
    describe_table,
    run_sql,
    reconcile_source_target,
    data_quality_check,
    simulate_fee_change,
]

__all__ = [
    "ALL_TOOLS",
    "data_quality_check",
    "describe_table",
    "list_tables",
    "reconcile_source_target",
    "run_sql",
    "simulate_fee_change",
]
