"""DuckDB access for the agent: read-only, and unable to touch the file system.

Every tool opens a short-lived connection with `get_connection()` and closes it
when done. DuckDB connections are cheap to open, and one connection per call
avoids sharing a connection across FastAPI worker threads.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

from app.config import DB_PATH

# Safety settings applied to every agent connection:
#   read_only               -> INSERT / UPDATE / DELETE / CREATE / DROP fail at the database level.
#   enable_external_access  -> False blocks read_csv('/any/file'), COPY, httpfs, installing
#                              extensions, ATTACH of other files. Read-only alone does NOT stop
#                              a SELECT from reading local files such as ~/.aws/credentials.
#   lock_configuration      -> a query can't run `SET enable_external_access = true` to undo the above.
_SAFE_CONFIG = {
    "enable_external_access": False,
    "lock_configuration": True,
}


class DatabaseNotFoundError(FileNotFoundError):
    """Raised when data/bank.duckdb hasn't been generated yet."""


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Open a locked-down, read-only connection; always closed on exit.

    Usage:
        with get_connection() as con:
            rows = con.execute("SELECT count(*) FROM customers").fetchall()
    """
    path = Path(db_path) if db_path else DB_PATH
    if not path.exists():
        raise DatabaseNotFoundError(f"{path} not found. Run `make data` to generate it.")
    con = duckdb.connect(str(path), read_only=True, config=_SAFE_CONFIG)
    try:
        yield con
    finally:
        con.close()


def list_table_names(db_path: Path | None = None) -> list[str]:
    """Names of the user tables in the database (used to validate table names in tools)."""
    with get_connection(db_path) as con:
        rows = con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' ORDER BY table_name"
        ).fetchall()
    return [r[0] for r in rows]
