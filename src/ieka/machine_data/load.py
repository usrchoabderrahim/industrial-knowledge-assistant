"""Load the AI4I 2020 dataset into SQLite, typed and checked, straight from its zip."""

import csv
import io
import sqlite3
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path

CSV_NAME = "ai4i2020.csv"

# CSV header -> (column, SQLite type, parser). Units move from the header into the name.
COLUMNS: dict[str, tuple[str, str, Callable[[str], object]]] = {
    "UDI": ("udi", "INTEGER", int),
    "Product ID": ("product_id", "TEXT", str),
    "Type": ("type", "TEXT", str),
    "Air temperature [K]": ("air_temperature_k", "REAL", float),
    "Process temperature [K]": ("process_temperature_k", "REAL", float),
    "Rotational speed [rpm]": ("rotational_speed_rpm", "INTEGER", int),
    "Torque [Nm]": ("torque_nm", "REAL", float),
    "Tool wear [min]": ("tool_wear_min", "INTEGER", int),
    "Machine failure": ("machine_failure", "INTEGER", int),
    "TWF": ("tool_wear_failure", "INTEGER", int),
    "HDF": ("heat_dissipation_failure", "INTEGER", int),
    "PWF": ("power_failure", "INTEGER", int),
    "OSF": ("overstrain_failure", "INTEGER", int),
    "RNF": ("random_failure", "INTEGER", int),
}
FLAGS = [
    column for column, kind, _ in COLUMNS.values() if kind == "INTEGER" and "failure" in column
]

SCHEMA = f"""
CREATE TABLE readings (
    udi INTEGER PRIMARY KEY,
    product_id TEXT NOT NULL UNIQUE,
    type TEXT NOT NULL CHECK (type IN ('L', 'M', 'H')),
    air_temperature_k REAL NOT NULL CHECK (air_temperature_k > 0),
    process_temperature_k REAL NOT NULL CHECK (process_temperature_k > 0),
    rotational_speed_rpm INTEGER NOT NULL CHECK (rotational_speed_rpm >= 0),
    torque_nm REAL NOT NULL CHECK (torque_nm >= 0),
    tool_wear_min INTEGER NOT NULL CHECK (tool_wear_min >= 0),
    {", ".join(f"{flag} INTEGER NOT NULL CHECK ({flag} IN (0, 1))" for flag in FLAGS)}
) STRICT;
"""


def read_rows(zip_path: Path) -> list[tuple[object, ...]]:
    """The rows of the CSV, typed. ValueError naming the line of the first bad value."""
    try:
        with zipfile.ZipFile(zip_path) as archive:
            raw = archive.read(CSV_NAME)
    except KeyError as error:
        raise ValueError(f"{zip_path}: no {CSV_NAME} inside") from error
    except zipfile.BadZipFile as error:
        raise ValueError(f"{zip_path}: not a zip file") from error
    # The file starts with a byte order mark; "utf-8-sig" drops it, or "UDI" would not match.
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    header = next(reader, [])
    if header != list(COLUMNS):
        raise ValueError(f"{zip_path}: unexpected header {header}")
    parsers = [parse for _, _, parse in COLUMNS.values()]
    rows = []
    for line, values in enumerate(reader, start=2):
        if len(values) != len(parsers):
            raise ValueError(
                f"{CSV_NAME} line {line}: {len(values)} values, expected {len(parsers)}"
            )
        try:
            rows.append(tuple(parse(value) for parse, value in zip(parsers, values, strict=True)))
        except ValueError as error:
            raise ValueError(f"{CSV_NAME} line {line}: {error}") from error
    return rows


def load_ai4i(zip_path: Path, db_path: Path) -> int:
    """Build the database from scratch and return its row count.

    It is written to a temporary file and renamed at the end, so `db_path` never holds a
    half-built database, and the tool never reads one.
    """
    rows = read_rows(zip_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=db_path.parent, prefix=f".{db_path.name}.", suffix=".part", delete=False
    ) as handle:
        partial = Path(handle.name)
    try:
        connection = sqlite3.connect(partial)
        try:
            with connection:
                connection.executescript(SCHEMA)
                marks = ", ".join("?" * len(COLUMNS))
                connection.executemany(f"INSERT INTO readings VALUES ({marks})", rows)
        except sqlite3.IntegrityError as error:
            raise ValueError(f"{CSV_NAME}: a row breaks the schema ({error})") from error
        finally:
            connection.close()
        partial.replace(db_path)
    finally:
        partial.unlink(missing_ok=True)
    return len(rows)
