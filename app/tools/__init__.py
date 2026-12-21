"""The agent's tools. `ALL_TOOLS` is what Phase 4 binds to the model.

simulate_fee_change (scenario_tool.py) is added in Phase 6.
"""

from app.tools.quality_tool import data_quality_check
from app.tools.reconcile_tool import reconcile_source_target
from app.tools.schema_tools import describe_table, list_tables
from app.tools.sql_tool import run_sql

ALL_TOOLS = [list_tables, describe_table, run_sql, reconcile_source_target, data_quality_check]

__all__ = [
    "ALL_TOOLS",
    "data_quality_check",
    "describe_table",
    "list_tables",
    "reconcile_source_target",
    "run_sql",
]
