"""Run one SQL query against the machine data, and nothing that could change it.

The agent will write this SQL, and a language model can be talked into writing anything. So
"read-only" is not one check but four, each enough on its own to stop a write:

1. the file is opened read-only (`mode=ro`): SQLite itself refuses to write to it;
2. `PRAGMA query_only`: the connection refuses any statement that would write;
3. an authorizer allows only reading tables and calling functions: no ATTACH, no PRAGMA,
   no writes, refused while the statement is compiled, before it runs;
4. one statement per call: "SELECT 1; DROP TABLE readings" is rejected.

On top of that, a row limit and a time limit keep one query from exhausting the machine.
"""

import sqlite3
import time
from pathlib import Path

from ieka.contracts import SqlResult

MAX_ROWS = 200
TIMEOUT_SECONDS = 2.0
CHECK_EVERY = 1000
"""SQLite virtual machine steps between two looks at the clock."""

ALLOWED = frozenset(
    {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
)


class SqlError(Exception):
    """The query was refused, failed or took too long. The message says which."""


def authorize(action: int, *_: object) -> int:
    return sqlite3.SQLITE_OK if action in ALLOWED else sqlite3.SQLITE_DENY


def open_readonly(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise SqlError(f"no database at {db_path}: run `ieka load-machines` first")
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only = ON")
    connection.set_authorizer(authorize)
    return connection


def run_query(
    db_path: Path,
    sql: str,
    max_rows: int = MAX_ROWS,
    timeout_seconds: float = TIMEOUT_SECONDS,
) -> SqlResult:
    if not sql.strip():
        raise SqlError("empty query")
    if max_rows < 1:
        raise SqlError(f"max_rows must be at least 1, got {max_rows}")
    connection = open_readonly(db_path)
    deadline = time.monotonic() + timeout_seconds
    # A non-zero return interrupts the query: the only way to stop one that is running.
    connection.set_progress_handler(lambda: int(time.monotonic() > deadline), CHECK_EVERY)
    try:
        cursor = connection.execute(sql)
        if cursor.description is None:
            raise SqlError("not a query: only SELECT statements are allowed")
        rows = cursor.fetchmany(max_rows + 1)
    except sqlite3.OperationalError as error:
        if str(error) == "interrupted":
            raise SqlError(f"query stopped after {timeout_seconds:g} s") from error
        raise SqlError(str(error)) from error
    except (sqlite3.DatabaseError, sqlite3.ProgrammingError, sqlite3.Warning) as error:
        raise SqlError(str(error)) from error
    finally:
        connection.close()
    return SqlResult(
        sql=sql,
        columns=tuple(column[0] for column in cursor.description),
        rows=tuple(rows[:max_rows]),
        truncated=len(rows) > max_rows,
    )
